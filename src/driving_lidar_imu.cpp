#include "driving_lidar_imu.hpp"

#include "perception/lidar_session.hpp"

#include <Eigen/Geometry>
#include <imgui.h>
#include <algorithm>
#include <chrono>
#include <cmath>

namespace perception {
namespace {
constexpr std::int64_t MaxImuAge = 50000000;
}

lidar_viewer::FrameImuData ReadPrecedingImu(const lidar_viewer::ImuTimeline& timeline, std::int64_t stamp,
                                            const std::string& lidar_frame)
{
  lidar_viewer::FrameImuData result;
  result.topic = timeline.topic;
  result.imu_frame = timeline.frame_id;
  result.lidar_frame = lidar_frame.empty() ? timeline.recording_lidar_frame : lidar_frame;
  result.imu_to_lidar = lidar_viewer::FindImuStaticRotation(timeline.static_rotations, result.imu_frame, result.lidar_frame);
  const auto next = std::upper_bound(timeline.samples.begin(), timeline.samples.end(), stamp,
    [](std::int64_t timestamp, const auto& sample) { return timestamp < sample.timestamp_ns; });
  if (next == timeline.samples.begin() || stamp - std::prev(next)->timestamp_ns > MaxImuAge) {
    result.status = "No preceding IMU estimate within 50 ms";
    return result;
  }
  const auto& sample = *std::prev(next);
  result.up = sample.up;
  result.source = sample.source;
  result.skew_ms = double(stamp - sample.timestamp_ns) * 1.e-6;
  result.status = sample.source == lidar_viewer::ImuGravitySource::Orientation
    ? "IMU orientation" : "Accel/gyro gravity estimate";
  return result;
}

void DrivingLidarImu::Reset()
{
  ++revision_;
  manifest_.clear();
  requested_ = enabled_ = false;
  measurement_.reset();
  source_ = {};
  mount_ = {};
  result_ = {};
  alignment_ = {};
}

void DrivingLidarImu::UseRecording(const std::filesystem::path& manifest)
{
  if (manifest_ == manifest) return;
  Reset();
  manifest_ = manifest;
}

void DrivingLidarImu::UpdateRecording(const SessionFrame& frame)
{
  if (load_.valid() && load_.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
    auto loaded = load_.get();
    if (loaded.revision == revision_) source_ = std::move(loaded);
  }
  if (!requested_ || manifest_.empty()) return;
  if (source_.manifest != manifest_ && !load_.valid()) {
    load_ = std::async(std::launch::async, [manifest = manifest_, frame, revision = revision_] {
      Source loaded{manifest, {}, {}, revision};
      try {
        if (!std::filesystem::is_regular_file(manifest.parent_path() / "session-imu.json")) return loaded;
        std::vector<FrameHandle> handles{MakeLidarFrame(frame)};
        if (AttachPreparedMotion({manifest, {}}, frame, handles)) loaded.timeline = handles.front().imu_timeline;
      } catch (const std::exception& error) { loaded.error = error.what(); }
      return loaded;
    });
  }
  if (source_.timeline && frame.timestamp_ns) measurement_ = ReadPrecedingImu(*source_.timeline, *frame.timestamp_ns, {});
  else measurement_.reset();
  UpdateMeasurement();
}

void DrivingLidarImu::UseFrame(const std::optional<lidar_viewer::FrameImuData>& imu)
{
  measurement_ = imu;
  UpdateMeasurement();
}

void DrivingLidarImu::UpdateMeasurement()
{
  result_ = lidar_viewer::ComputeImuLeveling(measurement_, mount_);
}

bool DrivingLidarImu::DrawControls()
{
  requested_ = true;
  const bool changed = ImGui::Checkbox("IMU auto level", &enabled_);
  ImGui::SetItemTooltip("Level the 3D point cloud and panorama. ROI and original sensor data keep their own coordinates.");
  if (load_.valid()) ImGui::TextDisabled("Reading recording IMU…");
  else if (!source_.error.empty()) ImGui::TextWrapped("%s", source_.error.c_str());
  else if (!measurement_) ImGui::TextWrapped("No synchronized IMU for this input.");
  else {
    if (result_.applied) {
      ImGui::TextDisabled("Roll %.1f° · Pitch %.1f°", result_.roll_deg, result_.pitch_deg);
      ImGui::TextDisabled("IMU age %.1f ms", measurement_->skew_ms);
    }
    ImGui::TextWrapped("%s", result_.status.c_str());
    if (!measurement_->imu_to_lidar && !measurement_->imu_frame.empty() && !measurement_->lidar_frame.empty() &&
        ImGui::TreeNode("IMU mount")) {
      ImGui::TextWrapped("%s → %s", measurement_->imu_frame.c_str(), measurement_->lidar_frame.c_str());
      float angles[]{mount_.roll_deg, mount_.pitch_deg, mount_.yaw_deg};
      ImGui::TextDisabled("Roll / pitch / yaw (°)");
      ImGui::SetNextItemWidth(-1.f);
      if (ImGui::InputFloat3("##ImuMount", angles, "%.1f") &&
          std::all_of(std::begin(angles), std::end(angles), [](float a) { return std::isfinite(a); })) {
        mount_.roll_deg = std::remainder(angles[0], 360.f);
        mount_.pitch_deg = std::remainder(angles[1], 360.f);
        mount_.yaw_deg = std::remainder(angles[2], 360.f);
        mount_.confirmed = false;
      }
      if (ImGui::SmallButton("Apply mount rotation")) {
        mount_.imu_frame = measurement_->imu_frame;
        mount_.lidar_frame = measurement_->lidar_frame;
        mount_.confirmed = true;
      }
      UpdateMeasurement();
      ImGui::TreePop();
    }
  }
  bool update_view = changed && enabled_;
  if (ImGui::TreeNode("Manual alignment")) {
    ImGui::TextDisabled("Roll / pitch / yaw (°)");
    ImGui::SetNextItemWidth(-1.f);
    float angles[]{alignment_.roll_deg, alignment_.pitch_deg, alignment_.yaw_deg};
    if (ImGui::InputFloat3("##DisplayAngles", angles, "%.1f") &&
        std::all_of(std::begin(angles), std::end(angles), [](float angle) { return std::isfinite(angle); })) {
      alignment_.roll_deg = std::remainder(angles[0], 360.f);
      alignment_.pitch_deg = std::remainder(angles[1], 360.f);
      alignment_.yaw_deg = std::remainder(angles[2], 360.f);
      update_view = true;
    }
    ImGui::TextDisabled("Vertical offset (m)");
    ImGui::SetNextItemWidth(-1.f);
    float height = alignment_.z_m;
    if (ImGui::InputFloat("##DisplayHeight", &height, .1f, 1.f, "%.2f") && std::isfinite(height)) {
      alignment_.z_m = height;
      update_view = true;
    }
    if (Active()) ImGui::TextWrapped("IMU controls roll and pitch while auto leveling is active.");
    if (ImGui::SmallButton("Reset alignment")) alignment_ = {};
    ImGui::TreePop();
  }
  return update_view;
}

Eigen::Matrix4d DrivingLidarImu::Level(const Eigen::Matrix4d& ego) const
{
  constexpr double Degrees = 0.017453292519943295;
  const auto resolved = lidar_viewer::ResolveDisplayAlignment(alignment_, enabled_, result_);
  const auto& display = resolved.effective;
  const auto yaw = Eigen::AngleAxisd(display.yaw_deg * Degrees, Eigen::Vector3d::UnitZ());
  const auto roll = Eigen::AngleAxisd(display.roll_deg * Degrees, Eigen::Vector3d::UnitX());
  const auto pitch = Eigen::AngleAxisd(display.pitch_deg * Degrees, Eigen::Vector3d::UnitY());
  Eigen::Matrix4d leveled = ego;
  if (resolved.imu_active) {
    const auto heading = Eigen::AngleAxisd(std::atan2(ego(1, 0), ego(0, 0)), Eigen::Vector3d::UnitZ());
    leveled.topLeftCorner<3, 3>() = (heading * yaw * pitch * roll).toRotationMatrix();
  } else {
    leveled.topLeftCorner<3, 3>() = (yaw * pitch * roll).toRotationMatrix() * ego.topLeftCorner<3, 3>();
  }
  leveled(2, 3) += display.z_m;
  return leveled;
}
}
