#include "track_world_path.hpp"
#include "track_review.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>

namespace perception {
WorldTrackPath BuildWorldTrackPath(const TrackReview& review, const ReviewTrack& track)
{
  WorldTrackPath path;
  const auto interval = review.nominal_intervals_ns.find({track.scene,track.clock});
  const double max_gap = interval == review.nominal_intervals_ns.end() ? 0. : 1.5 * interval->second / 1.e9;
  std::optional<std::int64_t> first_stamp;
  Eigen::Vector2d origin = Eigen::Vector2d::Zero();
  for (std::size_t index = 0; index < track.observations.size(); ++index) {
    const auto& sample = track.observations[index];
    const auto& frame = review.session->frames.at(sample.frame);
    const auto& pose = review.scan_poses.at(sample.frame);
    if (sample.evidence != TrackEvidence::Observed || sample.box.state == ReviewBox::State::Rejected ||
        !frame.timestamp_ns || frame.timestamp_domain != track.clock || !pose || !ValidReviewBox(sample.box)) continue;
    const Eigen::Vector3d world = *pose * Eigen::Map<const Eigen::Vector3d>(sample.box.center.data());
    if (!world.allFinite()) continue;
    if (!first_stamp) {
      first_stamp = frame.timestamp_ns;
      origin = world.head<2>();
      path.origin_xy = {origin.x(),origin.y()};
    }
    const double seconds = static_cast<double>(static_cast<long double>(*frame.timestamp_ns) - *first_stamp) / 1.e9;
    const Eigen::Vector2d xy = world.head<2>() - origin;
    WorldTrackPoint current{index,{xy.x(),xy.y()},seconds,0.,false};
    if (!path.points.empty()) {
      const auto& previous = path.points.back();
      const double delta = current.seconds - previous.seconds;
      if (previous.observation + 1 == index && delta > 0. && delta <= max_gap) {
        current.connected = true;
        current.distance_from_previous = std::hypot(current.xy[0] - previous.xy[0],current.xy[1] - previous.xy[1]);
        path.connected_seconds += delta;
        path.traveled_m += current.distance_from_previous;
      }
    }
    path.points.push_back(current);
  }
  return path;
}

std::optional<double> WorldTrackSpeedAt(const WorldTrackPath& path, std::size_t observation)
{
  const auto current = std::lower_bound(path.points.begin(),path.points.end(),observation,
    [](const auto& point, auto value) { return point.observation < value; });
  if (current == path.points.end() || current->observation != observation) return {};
  double distance = 0., seconds = 0.;
  if (current->connected && current != path.points.begin()) {
    distance += current->distance_from_previous;
    seconds += current->seconds - (current - 1)->seconds;
  }
  const auto next = current + 1;
  if (next != path.points.end() && next->connected) {
    distance += next->distance_from_previous;
    seconds += next->seconds - current->seconds;
  }
  if (seconds > 0.) return distance / seconds;
  return {};
}

std::string WorldTrackCsv(const TrackReview& review, const ReviewTrack& track, const WorldTrackPath& path)
{
  std::ostringstream csv;
  csv.imbue(std::locale::classic());
  csv << std::setprecision(std::numeric_limits<double>::max_digits10)
      << "scene,track_id,source_id,class,review_state,frame,frame_token,timestamp_ns,timestamp_domain,"
         "segment,world_x_m,world_y_m,elapsed_s,local_speed_m_s\n";
  const auto text = [&](std::string_view field) {
    csv << '"';
    for (const auto character : field) {
      if (character == '"') csv << '"';
      csv << character;
    }
    csv << '"' << ',';
  };
  std::size_t segment = 0;
  for (const auto& point : path.points) {
    const auto& sample = track.observations.at(point.observation);
    const auto& frame = review.session->frames.at(sample.frame);
    if (!point.connected) ++segment;
    text(track.scene);
    text(track.id);
    text(sample.source_id);
    text(sample.box.label);
    text(sample.box.state == ReviewBox::State::Accepted ? "accepted" : "unreviewed");
    csv << sample.frame + 1 << ',';
    text(frame.token);
    csv << frame.timestamp_ns.value() << ',';
    text(frame.timestamp_domain);
    csv << segment << ',' << path.origin_xy[0] + point.xy[0] << ',' << path.origin_xy[1] + point.xy[1]
        << ',' << point.seconds << ',';
    if (const auto speed = WorldTrackSpeedAt(path,point.observation)) csv << *speed;
    csv << '\n';
  }
  return csv.str();
}
}
