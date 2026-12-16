#pragma once

#include <array>
#include <cstddef>
#include <optional>
#include <vector>

namespace perception {
struct ReviewTrack;
struct TrackReview;

struct WorldTrackPoint {
  std::size_t observation{};
  std::array<double,2> xy{};
  double seconds{}, distance_from_previous{};
  bool connected{};
};

struct WorldTrackPath {
  std::vector<WorldTrackPoint> points;
  double traveled_m{}, connected_seconds{};
};

WorldTrackPath BuildWorldTrackPath(const TrackReview& review, const ReviewTrack& track);
std::optional<double> WorldTrackSpeedAt(const WorldTrackPath& path, std::size_t observation);
}
