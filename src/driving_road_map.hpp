#pragma once

#include "road_label_results.hpp"

#include <filesystem>
#include <map>

namespace perception {
struct DrivingMapSegment {
  std::array<double, 2> from, to;
  RoadLayer layer;
  bool crossing_stripe{};
};

struct DrivingRoadMap {
  static constexpr double CellMeters = 20.;
  std::map<std::pair<int, int>, std::vector<DrivingMapSegment>> cells;
};

DrivingRoadMap ReadDrivingRoadMap(const std::filesystem::path& file);
}
