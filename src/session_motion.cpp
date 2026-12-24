#include "perception/lidar_session.hpp"
#include "perception/prepared_lio_mount.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <sstream>

namespace perception {
namespace {
using nlohmann::json;
namespace fs = std::filesystem;
namespace lv = lidar_viewer;

std::vector<lv::ImuObservation> ReadImu(const fs::path& path)
{
  std::ifstream input(path);
  if (!input) throw std::runtime_error("Missing prepared IMU: " + path.u8string());
  std::vector<lv::ImuObservation> observations;
  std::string line;
  while (std::getline(input, line)) {
    std::istringstream row(line);
    row.imbue(std::locale::classic());
    lv::ImuObservation sample;
    auto& a = sample.acceleration;
    auto& g = sample.angular_velocity;
    std::string extra;
    if (!(row >> sample.timestamp_ns >> a.x >> a.y >> a.z >> g.x >> g.y >> g.z) ||
        row >> extra || sample.timestamp_ns <= 0 || sample.timestamp_ns >= 4'000'000'000'000'000'000LL ||
        !std::isfinite(a.x) || !std::isfinite(a.y) || !std::isfinite(a.z) ||
        !std::isfinite(g.x) || !std::isfinite(g.y) || !std::isfinite(g.z) ||
        (!observations.empty() && sample.timestamp_ns <= observations.back().timestamp_ns)) {
      throw std::runtime_error("Invalid prepared IMU row " + std::to_string(observations.size() + 1));
    }
    sample.acceleration_valid = sample.gyro_valid = true;
    observations.push_back(sample);
  }
  if (input.bad() || observations.size() < 2) throw std::runtime_error("Incomplete prepared IMU recording");
  return observations;
}
}

bool AttachPreparedMotion(const PreparedSession& session, const SessionFrame& scene, std::vector<FrameHandle>& frames)
{
  const auto metadata_path = session.manifest.parent_path() / "session-imu.json";
  if (frames.empty() || !fs::exists(metadata_path)) return false;
  std::ifstream metadata(metadata_path);
  const auto motion = json::parse(metadata);
  if (motion.value("type", "") != "PreparedLidarImu" || motion.value("schema_version", 0) != 1) {
    throw std::runtime_error("Unsupported prepared LiDAR + IMU metadata");
  }
  if (motion.value("scene", "") != scene.scene) return false;
  if (motion.value("timestamp_domain", "") != scene.timestamp_domain) {
    throw std::runtime_error("Prepared LiDAR and IMU must share a clock");
  }
  const auto directory = frames.front().path.parent_path();
  for (const auto& frame : frames) {
    if (frame.format != InputFormat::Numpy) throw std::runtime_error("Prepared IMU replay requires NumPy LiDAR scans");
    if (!frame.scan_timestamp_ns || frame.path.parent_path() != directory || !HasPreparedTiming(frame.path)) {
      throw std::runtime_error("Prepared LiDAR + IMU scene is missing scan timestamps");
    }
    std::ifstream timing(PreparedTimingPath(frame.path), std::ios::binary);
    if (ReadPreparedTimeHeader(timing)[1] != *frame.scan_timestamp_ns) {
      throw std::runtime_error("Point timestamps do not match the prepared scan: " + frame.label);
    }
  }
  const auto observations = ReadImu(directory / kPreparedImuFile);
  if (observations.front().timestamp_ns > *frames.front().scan_timestamp_ns ||
      observations.back().timestamp_ns < *frames.back().scan_timestamp_ns) {
    throw std::runtime_error("Prepared IMU does not cover the selected LiDAR scans");
  }

  const Eigen::Quaterniond imu_from_lidar(ReadImuFromLidar(directory).linear());
  auto timeline = std::make_shared<lv::ImuTimeline>();
  timeline->topic = motion.at("source").get<std::string>();
  timeline->frame_id = motion.at("imu_frame").get<std::string>();
  timeline->recording_lidar_frame = motion.at("lidar_frame").get<std::string>();
  if (timeline->topic.empty() || timeline->frame_id.empty() || timeline->recording_lidar_frame.empty() ||
      timeline->frame_id == timeline->recording_lidar_frame) {
    throw std::runtime_error("Prepared IMU source and sensor frame names are required");
  }
  timeline->samples = lv::EstimateImuGravity(observations);
  timeline->received_timestamps.reserve(observations.size());
  for (const auto& observation : observations) timeline->received_timestamps.push_back(observation.timestamp_ns);
  timeline->static_rotations.push_back({timeline->frame_id, timeline->recording_lidar_frame,
    {imu_from_lidar.x(), imu_from_lidar.y(), imu_from_lidar.z(), imu_from_lidar.w()}});
  for (auto& frame : frames) {
    frame.imu_timeline = timeline;
    // Apply the existing road-motion limits. The replay reads its own sensor extrinsic.
    frame.motion_profile = MotionProfile::Mid360Road;
  }
  return true;
}

}
