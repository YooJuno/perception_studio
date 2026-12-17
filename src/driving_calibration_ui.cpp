#include "driving_calibration_ui.hpp"

#include "perception/workspace.hpp"

#include <imgui.h>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>

namespace perception {
namespace {
using Matrix = std::array<double,16>;

void ShowTransform(const char* label, const Matrix& pose)
{
  if (!ImGui::TreeNode(label)) return;
  for (int row = 0; row < 4; ++row) {
    ImGui::Text("% .6f   % .6f   % .6f   % .6f", pose[row * 4], pose[row * 4 + 1], pose[row * 4 + 2], pose[row * 4 + 3]);
  }
  ImGui::TreePop();
}

nlohmann::json Rows(const Matrix& value)
{
  auto rows = nlohmann::json::array();
  for (int i = 0; i < 4; ++i) rows.push_back(std::array{value[i * 4], value[i * 4 + 1], value[i * 4 + 2], value[i * 4 + 3]});
  return rows;
}

std::string CameraTitle(const SessionCamera& camera)
{
  return camera.channel + "##" + camera.calibration_id;
}

double Percentile(const std::vector<double>& values, double fraction)
{
  const double position = double(values.size() - 1) * fraction;
  const auto left = static_cast<std::size_t>(position);
  const double a = values.at(left), b = values.at(std::min(left + 1, values.size() - 1));
  return a + (b - a) * (position - double(left));
}
}

void DrivingCalibrationEditor::Reset(const std::optional<DrivingCalibrationProfile>& default_profile)
{
  loaded_ = false;
  profiles_.clear();
  timing_.clear();
  channel_.clear();
  default_id_ = default_profile ? default_profile->id : std::string{};
  Select(default_profile);
}

void DrivingCalibrationEditor::Select(std::optional<DrivingCalibrationProfile> profile)
{
  active_ = std::move(profile);
  draft_ = active_ ? active_->cameras : std::vector<CameraCalibrationChange>{};
  name_.fill(0);
  if (active_) std::snprintf(name_.data(), name_.size(), "%s", active_->name.c_str());
  input_camera_.clear();
  timing_loaded_ = false;
  dirty_ = false;
  save_error_.clear();
}

void DrivingCalibrationEditor::CollectTiming(const DrivingSceneData& base)
{
  std::map<std::string, std::vector<double>> offsets;
  timing_.clear();
  for (const auto index : base.frames) {
    const auto& frame = base.recording->frames.at(index);
    for (const auto& camera : frame.cameras) {
      auto& summary = timing_[camera.channel];
      ++summary.captures;
      if (!camera.geometry) continue;
      summary.mount_transforms += camera.geometry->camera_from_lidar_same_time.has_value();
      const auto offset = DrivingCameraOffsetMs(frame, camera);
      if (!offset) continue;
      ++summary.comparisons;
      summary.within_gate += std::abs(*offset) <= DrivingCameraSyncLimitMs;
      offsets[camera.channel].push_back(*offset);
    }
  }
  for (auto& [channel, values] : offsets) {
    auto& summary = timing_.at(channel);
    std::sort(values.begin(), values.end());
    summary.median_ms = Percentile(values, .5);
    for (auto& value : values) value = std::abs(value);
    std::sort(values.begin(), values.end());
    summary.absolute_p95_ms = Percentile(values, .95);
  }
}

void DrivingCalibrationEditor::DrawTiming() const
{
  if (timing_.empty() || !ImGui::TreeNode("Camera synchronization across this scene")) return;
  ImGui::TextDisabled("Camera minus LiDAR time · fusion accepts captures within ±%.0f ms", DrivingCameraSyncLimitMs);
  if (ImGui::BeginTable("##CameraTiming", 6, ImGuiTableFlags_RowBg | ImGuiTableFlags_BordersInnerH)) {
    for (const auto* label : {"Camera", "Shared clock", "Within fusion gate", "Median offset", "Abs. p95", "Mount TF"})
      ImGui::TableSetupColumn(label);
    ImGui::TableHeadersRow();
    for (const auto& [channel, summary] : timing_) {
      ImGui::TableNextRow();
      ImGui::TableNextColumn(); ImGui::TextUnformatted(channel.c_str());
      ImGui::TableNextColumn(); ImGui::Text("%zu / %zu", summary.comparisons, summary.captures);
      ImGui::TableNextColumn(); ImGui::Text("%zu / %zu", summary.within_gate, summary.comparisons);
      ImGui::TableNextColumn();
      if (summary.comparisons) ImGui::Text("%+.1f ms", summary.median_ms);
      else ImGui::TextDisabled("—");
      ImGui::TableNextColumn();
      if (summary.comparisons) ImGui::Text("%.1f ms", summary.absolute_p95_ms);
      else ImGui::TextDisabled("—");
      ImGui::TableNextColumn(); ImGui::Text("%zu / %zu", summary.mount_transforms, summary.captures);
    }
    ImGui::EndTable();
  }
  ImGui::TreePop();
}

std::optional<DrivingCalibrationChoice> DrivingCalibrationEditor::Draw(const std::filesystem::path& root,
    const DrivingSceneData& base, const DrivingSceneData& effective_scene, const SessionFrame& original,
    const SessionFrame& effective, bool busy)
{
  if (!busy && saving_.valid() && saving_.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
    const bool selected_recording = saving_recording_ == base.recording->manifest && saving_scene_ == base.scene;
    try {
      auto profile = saving_.get();
      if (selected_recording) {
        profiles_ = FindDrivingCalibrations(root, base);
        return DrivingCalibrationChoice{std::move(profile)};
      }
    } catch (const std::exception& problem) { save_error_ = problem.what(); }
  }
  busy = busy || saving_.valid();
  if (!loaded_) {
    profiles_ = FindDrivingCalibrations(root, base);
    loaded_ = true;
  }
  if (!timing_loaded_) {
    CollectTiming(effective_scene);
    timing_loaded_ = true;
  }
  ImGui::Text("%s", base.title.c_str());
  SameLineIfFits(base.dataset.c_str()); ImGui::TextDisabled("%s · %s", base.dataset.c_str(), base.split.c_str());
  std::optional<DrivingCalibrationChoice> choice;
  ImGui::BeginDisabled(busy);
  ImGui::SetNextItemWidth(235.f);
  if (ImGui::BeginCombo("##CalibrationProfiles", active_ ? active_->name.c_str() : "Source calibration")) {
    if (ImGui::Selectable("Source calibration", !active_) && active_) choice = DrivingCalibrationChoice{};
    for (const auto& profile : profiles_) {
      const auto label = profile.name + "##" + profile.id;
      if (ImGui::Selectable(label.c_str(), active_ && profile.id == active_->id) && (!active_ || profile.id != active_->id))
        choice = DrivingCalibrationChoice{profile};
    }
    ImGui::EndCombo();
  }
  ImGui::EndDisabled();
  if (choice) return choice;
  const bool current_default = active_ ? active_->id == default_id_ : default_id_.empty();
  SameLineIfFits("Set as default for this recording");
  if (current_default) ImGui::TextDisabled("Default for this recording");
  else {
    ImGui::BeginDisabled(busy);
    if (ImGui::SmallButton("Set as default for this recording")) {
      SetDefaultDrivingCalibration(root, base, active_);
      default_id_ = active_ ? active_->id : std::string{};
    }
    ImGui::SetItemTooltip("Use this calibration automatically when reopening this scene.");
    ImGui::EndDisabled();
  }
  const auto find = [&](const auto& cameras) {
    return std::find_if(cameras.begin(), cameras.end(), [&](const auto& item) { return item.channel == channel_ && item.geometry; });
  };
  auto camera = find(original.cameras);
  if (camera == original.cameras.end()) {
    camera = std::find_if(original.cameras.begin(), original.cameras.end(), [](const auto& item) { return item.geometry.has_value(); });
    if (camera != original.cameras.end()) channel_ = camera->channel;
  }
  if (camera == original.cameras.end()) { ImGui::TextDisabled("No calibrated camera for this frame."); return {}; }
  SameLineIfFits("Camera calibration");
  ImGui::SetNextItemWidth(190.f);
  if (ImGui::BeginCombo("##CalibrationCamera", camera->channel.c_str())) {
    for (const auto& item : original.cameras) if (item.geometry && ImGui::Selectable(CameraTitle(item).c_str(), item.channel == channel_))
      channel_ = item.channel;
    ImGui::EndCombo();
  }
  camera = find(original.cameras);
  const auto current = std::find_if(effective.cameras.begin(), effective.cameras.end(), [&](const auto& item) {
    return item.channel == channel_;
  });
  if (camera == original.cameras.end() || current == effective.cameras.end()) return {};
  if (const auto offset = DrivingCameraOffsetMs(effective, *current)) {
    SameLineIfFits("Camera vs LiDAR time");
    ImGui::TextDisabled("Camera vs LiDAR  %+.1f ms", *offset);
    if (const auto source = DrivingCameraOffsetMs(original, *camera); source && std::abs(*source - *offset) > .001) {
      SameLineIfFits("Source time");
      ImGui::TextDisabled("Source %+.1f ms", *source);
    }
  }
  ImGui::TextDisabled("Calibration ID %s", camera->calibration_id.empty() ? "unavailable" : camera->calibration_id.c_str());
  if (effective.world_from_ego && effective.world_from_lidar) ShowTransform("T_ego_lidar", DrivingEgoFromLidar(effective));
  if (current->geometry) ShowTransform("T_camera_lidar · capture aligned", current->geometry->camera_from_lidar);
  else ImGui::TextDisabled("This capture is outside the available ego poses for the adjusted timestamp.");
  if (current->geometry && current->geometry->camera_from_lidar_same_time)
    ShowTransform("T_camera_lidar · mount transform", *current->geometry->camera_from_lidar_same_time);
  if (active_) ShowTransform("T_camera_lidar · source calibration", camera->geometry->camera_from_lidar);
  ImGui::BeginDisabled(!current->geometry);
  if (ImGui::SmallButton("Copy camera calibration") && current->geometry) {
    const auto& k = current->geometry->intrinsics;
    nlohmann::json record{{"dataset", original.dataset}, {"scene", original.scene}, {"frame", original.token},
                         {"camera", camera->channel}, {"calibration_id", camera->calibration_id},
                         {"units", "meters"}, {"point_mapping", "p_camera = T_camera_lidar * p_lidar"},
                         {"T_camera_lidar", Rows(current->geometry->camera_from_lidar)},
                         {"K", {std::array{k[0], k[1], k[2]}, std::array{k[3], k[4], k[5]}, std::array{k[6], k[7], k[8]}}},
                         {"image_size", current->geometry->image_size},
                         {"profile", active_ ? active_->name : "Source calibration"}};
    if (current->geometry->camera_from_lidar_same_time)
      record["T_camera_lidar_same_time"] = Rows(*current->geometry->camera_from_lidar_same_time);
    if (effective.world_from_ego && effective.world_from_lidar) record["T_ego_lidar"] = Rows(DrivingEgoFromLidar(effective));
    if (original.timestamp_ns) record["lidar_timestamp_ns"] = *original.timestamp_ns;
    if (current->timestamp_ns) record["camera_timestamp_ns"] = *current->timestamp_ns;
    record["timestamp_domain"] = original.timestamp_domain;
    ImGui::SetClipboardText(record.dump(2).c_str());
  }
  ImGui::EndDisabled();
  DrawTiming();
  if (active_ && active_->time_unavailable)
    ImGui::TextDisabled("%zu camera captures excluded from fusion because ego poses do not cover the adjusted time.", active_->time_unavailable);

  ImGui::Separator();
  ImGui::TextUnformatted("Camera adjustment");
  ImGui::TextDisabled("Translation and rotation use the camera optical axes.");
  if (camera->calibration_id.empty()) return {};
  const auto same = [&](const auto& item) { return item.channel == camera->channel && item.calibration_id == camera->calibration_id; };
  auto saved = std::find_if(draft_.begin(), draft_.end(), same);
  const auto identity = camera->channel + "\n" + camera->calibration_id;
  if (input_camera_ != identity) {
    input_camera_ = identity;
    for (int i = 0; i < 3; ++i) {
      translation_[i] = saved == draft_.end() ? 0.f : float(saved->translation_m[i]);
      rotation_[i] = saved == draft_.end() ? 0.f : float(saved->rotation_deg[i]);
    }
    const auto& k = camera->geometry->intrinsics;
    const auto edit = saved == draft_.end() ? std::nullopt : saved->intrinsics;
    const std::array<double, 4> source{k[0], k[4], k[2], k[5]};
    const auto values = edit.value_or(source);
    std::copy(values.begin(), values.end(), intrinsics_.begin());
    const auto raw = saved == draft_.end() ? source : saved->raw_intrinsics.value_or(source);
    std::copy(raw.begin(), raw.end(), raw_intrinsics_.begin());
    set_intrinsics_ = edit.has_value();
    lens_ = saved == draft_.end() ? 0 : static_cast<int>(saved->lens);
    distortion_.fill(0.f);
    if (saved != draft_.end()) {
      if (saved->lens == DrivingLensModel::Fisheye) std::copy(saved->distortion.begin(), saved->distortion.end(), distortion_.begin());
      else {
        const auto& [k1, k2, p1, p2, k3] = saved->distortion;
        distortion_ = {float(k1), float(k2), float(k3), float(p1), float(p2)};
      }
    }
    time_offset_ms_ = saved == draft_.end() ? 0.f : static_cast<float>(double(saved->time_offset_ns) / 1.e6);
  }
  ImGui::BeginDisabled(busy);
  ImGui::SetNextItemWidth(255.f);
  bool changed = ImGui::InputFloat3("XYZ offset (m)", translation_.data(), "%.3f");
  ImGui::SetNextItemWidth(255.f);
  changed |= ImGui::InputFloat3("Roll, pitch, yaw (°)", rotation_.data(), "%.3f");
  ImGui::SetNextItemWidth(120.f);
  changed |= ImGui::InputFloat("Camera clock adjustment (ms)", &time_offset_ms_, 0.f, 0.f, "%+.3f");
  ImGui::SetItemTooltip("Added to the recorded camera time. Capture-aligned projection uses interpolated ego poses.");
  if (ImGui::TreeNode("Intrinsics and lens distortion")) {
    ImGui::SetNextItemWidth(230.f);
    if (ImGui::Combo("Input lens model", &lens_, "Already rectified\0Raw pinhole (Brown–Conrady)\0Raw equidistant fisheye\0")) {
      distortion_.fill(0.f);
      changed = true;
    }
    changed |= ImGui::Checkbox("Override projected intrinsics", &set_intrinsics_);
    ImGui::BeginDisabled(!set_intrinsics_);
    ImGui::SetNextItemWidth(320.f); changed |= ImGui::InputFloat4("fx, fy, cx, cy (px)", intrinsics_.data(), "%.2f");
    ImGui::EndDisabled();
    const auto lens = static_cast<DrivingLensModel>(lens_);
    if (lens != DrivingLensModel::Rectified) {
      ImGui::SetNextItemWidth(320.f); changed |= ImGui::InputFloat4("Raw fx, fy, cx, cy (px)", raw_intrinsics_.data(), "%.2f");
      ImGui::SetNextItemWidth(320.f);
      if (lens == DrivingLensModel::Fisheye) changed |= ImGui::InputFloat4("Fisheye k1, k2, k3, k4", distortion_.data(), "%.6f");
      else {
        changed |= ImGui::InputFloat3("Radial k1, k2, k3", distortion_.data(), "%.6f");
        ImGui::SetNextItemWidth(320.f); changed |= ImGui::InputFloat2("Tangential p1, p2", distortion_.data() + 3, "%.6f");
      }
    }
    ImGui::TreePop();
  }
  const bool valid_time = std::isfinite(time_offset_ms_) && std::abs(time_offset_ms_) <= 1000.f;
  if (changed && valid_time) {
    CameraCalibrationChange adjustment;
    adjustment.channel = camera->channel;
    adjustment.calibration_id = camera->calibration_id;
    std::copy(translation_.begin(), translation_.end(), adjustment.translation_m.begin());
    std::copy(rotation_.begin(), rotation_.end(), adjustment.rotation_deg.begin());
    if (set_intrinsics_) adjustment.intrinsics = std::array<double, 4>{intrinsics_[0], intrinsics_[1], intrinsics_[2], intrinsics_[3]};
    adjustment.lens = static_cast<DrivingLensModel>(lens_);
    if (adjustment.lens != DrivingLensModel::Rectified) {
      adjustment.raw_intrinsics = std::array<double, 4>{raw_intrinsics_[0], raw_intrinsics_[1], raw_intrinsics_[2], raw_intrinsics_[3]};
      if (adjustment.lens == DrivingLensModel::Fisheye) std::copy_n(distortion_.begin(), 4, adjustment.distortion.begin());
      else adjustment.distortion = {distortion_[0], distortion_[1], distortion_[3], distortion_[4], distortion_[2]};
    }
    adjustment.time_offset_ns = std::llround(double(time_offset_ms_) * 1.e6);
    if (saved == draft_.end()) draft_.push_back(adjustment);
    else *saved = adjustment;
    dirty_ = true;
    save_error_.clear();
  }
  ImGui::SetNextItemWidth(255.f);
  ImGui::InputTextWithHint("Profile name", "Optional", name_.data(), name_.size());
  ImGui::BeginDisabled(!dirty_ || (draft_.empty() && !active_) || !valid_time);
  if (PrimaryAction("Apply calibration")) {
    if (draft_.empty()) choice = DrivingCalibrationChoice{};
    else {
      saving_recording_ = base.recording->manifest;
      saving_scene_ = base.scene;
      save_error_.clear();
      auto name = std::string(name_.data());
      if (name.find_first_not_of(" \t\r\n") == std::string::npos)
        name = "Calibration " + std::to_string(profiles_.size() + 1);
      saving_ = std::async(std::launch::async, SaveDrivingCalibration, root, base, std::move(name), draft_);
    }
  }
  ImGui::EndDisabled();
  SameLineIfFits("Reset this camera");
  ImGui::BeginDisabled(!std::any_of(draft_.begin(), draft_.end(), same) && valid_time);
  if (ImGui::Button("Reset this camera")) {
    const auto removed = std::remove_if(draft_.begin(), draft_.end(), same);
    dirty_ |= removed != draft_.end();
    draft_.erase(removed, draft_.end());
    input_camera_.clear();
    save_error_.clear();
  }
  ImGui::EndDisabled();
  if (draft_.size() > 1) ImGui::TextDisabled("%zu cameras in this profile", draft_.size());
  if (!valid_time) ImGui::TextWrapped("Use a camera timestamp correction within ±1000 ms.");
  ImGui::EndDisabled();
  if (saving_.valid()) ImGui::TextDisabled("Preparing calibration profile…");
  if (!save_error_.empty()) ImGui::TextWrapped("%s", save_error_.c_str());
  return choice;
}
}
