#include "perception/ego_path.hpp"

#include <Eigen/Geometry>
#include <algorithm>

namespace perception {
bool HasCaptureEgoPose(const SessionFrame& frame)
{
  return frame.world_from_ego.has_value() && frame.timestamp_ns && !frame.timestamp_domain.empty() &&
         frame.ego_timestamp_ns == frame.timestamp_ns && frame.ego_timestamp_domain == frame.timestamp_domain;
}

std::vector<EgoPathSample> SampleEgoHistory(const PreparedSession& session, std::size_t frame)
{
  const auto& anchor = session.frames.at(frame);
  const bool use_ego = HasCaptureEgoPose(anchor);
  if ((!use_ego && !anchor.world_from_lidar) || !anchor.timestamp_ns || anchor.timestamp_domain.empty()) return {};
  constexpr auto margin = 800'000'000LL;
  constexpr auto past = 3'000'000'000LL;
  constexpr auto step = 250'000'000LL;
  struct TimedPoint {
    std::int64_t stamp;
    Eigen::Vector3d position;
  };
  std::vector<TimedPoint> poses;
  const auto stamp = *anchor.timestamp_ns;
  for (std::size_t index = 0; index <= frame; ++index) {
    const auto& item = session.frames[index];
    if (item.scene != anchor.scene || item.timestamp_domain != anchor.timestamp_domain || !item.timestamp_ns ||
        (use_ego ? !HasCaptureEgoPose(item) : !item.world_from_lidar)) continue;
    if (*item.timestamp_ns < stamp-past-margin || *item.timestamp_ns > stamp) continue;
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
  for (auto offset = -past; offset <= 0; offset += step) {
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
