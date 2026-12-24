#include "perception/ego_path.hpp"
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

bool HasCaptureEgoPose(const SessionFrame& frame)
{
  return frame.world_from_ego.has_value() && frame.timestamp_ns && !frame.timestamp_domain.empty() &&
         frame.ego_timestamp_ns == frame.timestamp_ns && frame.ego_timestamp_domain == frame.timestamp_domain;
}

std::vector<EgoPathSample> SampleRecordedEgoPath(const PreparedSession& session, std::size_t frame, RecordedPathWindow window)
{
  const auto& anchor = session.frames.at(frame);
  const bool use_ego = HasCaptureEgoPose(anchor);
  if ((!use_ego && !anchor.world_from_lidar) || !anchor.timestamp_ns || anchor.timestamp_domain.empty()) return {};
  constexpr auto margin = 800'000'000LL;
  const bool history_only = window == RecordedPathWindow::HistoryOnly;
  const auto past = history_only ? 3'000'000'000LL : 1'000'000'000LL;
  const auto future = history_only ? 0LL : 3'000'000'000LL;
  constexpr auto step = 250'000'000LL;
  struct TimedPoint {
    std::int64_t stamp;
    Eigen::Vector3d position;
  };
  std::vector<TimedPoint> poses;
  const auto stamp = *anchor.timestamp_ns;
  const auto last_stamp = history_only ? stamp : stamp + future + margin;
  for (const auto& item : session.frames) {
    if (item.scene != anchor.scene || item.timestamp_domain != anchor.timestamp_domain || !item.timestamp_ns ||
        (use_ego ? !HasCaptureEgoPose(item) : !item.world_from_lidar)) continue;
    if (*item.timestamp_ns < stamp-past-margin || *item.timestamp_ns > last_stamp) continue;
    const auto& pose = use_ego ? *item.world_from_ego : *item.world_from_lidar;
    poses.push_back({*item.timestamp_ns,{pose[3],pose[7],pose[11]}});
  }
  std::sort(poses.begin(),poses.end(),[](const auto& a, const auto& b) { return a.stamp < b.stamp; });
  if (poses.size() < 2) return {};
  std::vector<std::int64_t> intervals;
  intervals.reserve(poses.size()-1);
  for (std::size_t i = 1; i < poses.size(); ++i) {
    if (poses[i].stamp == poses[i-1].stamp) return {};
    intervals.push_back(poses[i].stamp-poses[i-1].stamp);
  }
  const auto middle = intervals.begin()+intervals.size()/2;
  std::nth_element(intervals.begin(),middle,intervals.end());
  const auto max_gap = static_cast<std::int64_t>(std::clamp(*middle*1.7,200'000'000.,800'000'000.));
  std::vector<unsigned> segments(poses.size());
  for (std::size_t i = 1; i < poses.size(); ++i)
    segments[i] = segments[i-1]+(poses[i].stamp-poses[i-1].stamp > max_gap);
  std::optional<unsigned> previous;
  const auto& anchor_pose = use_ego ? *anchor.world_from_ego : *anchor.world_from_lidar;
  const Eigen::Map<const Eigen::Matrix<double,4,4,Eigen::RowMajor>> reference(anchor_pose.data());
  std::vector<EgoPathSample> result;
  for (auto offset = -past; offset <= future; offset += step) {
    EgoPathSample sample{static_cast<float>(offset/1.e9),std::nullopt,false};
    const auto target = stamp+offset;
    const auto match = std::lower_bound(poses.begin(),poses.end(),target,[](const auto& pose, auto time) {
      return pose.stamp < time;
    });
    const auto i = static_cast<std::size_t>(match-poses.begin());
    std::optional<Eigen::Vector3d> world;
    if (match != poses.end() && match->stamp == target) world = match->position;
    else if (i > 0 && i < poses.size() && segments[i] == segments[i-1]) {
      const auto& left = poses[i-1];
      const auto fraction = static_cast<double>(target-left.stamp)/(match->stamp-left.stamp);
      world = left.position+fraction*(match->position-left.position);
    }
    if (world) {
      const Eigen::Vector3d local = reference.topLeftCorner<3,3>().transpose()*(*world-reference.topRightCorner<3,1>());
      sample.xy = std::array<float,2>{static_cast<float>(local.x()),static_cast<float>(local.y())};
      sample.connected = previous && *previous == segments[i];
      previous = segments[i];
    } else previous.reset();
    result.push_back(sample);
  }
  return result;
}
}
