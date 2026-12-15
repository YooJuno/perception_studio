#pragma once

#include "perception/session.hpp"

#include <memory>

namespace perception {
struct RoadLabelReport;
inline constexpr char BundledRoadReport[] = "road-labels/report.json";

enum class RoadLayer { LaneDivider, RoadDivider, Crossing, DrivableBoundary };

struct RoadLabelSegment {
  std::array<int, 4> pixels;
  RoadLayer layer;
  bool depth_occluded;
};

struct RoadBevSegment {
  std::array<float, 4> meters;
  RoadLayer layer;
};

struct RoadLabelFrame {
  std::vector<RoadLabelSegment> segments;
  std::vector<RoadBevSegment> bev_vectors;
  std::filesystem::path bev_mask;
};

bool IsRoadLabelReport(const std::filesystem::path& file);
std::shared_ptr<const RoadLabelReport> ReadRoadLabelReport(const std::filesystem::path& file,
                                                          const PreparedSession& session);
std::optional<RoadLabelFrame> FindRoadLabels(const RoadLabelReport& report, const SessionFrame& frame,
                                            const SessionCamera& camera);
std::string ExportRoadLabelSubset(const RoadLabelReport& report, const PreparedSession& exported,
                                  const std::filesystem::path& destination, const std::filesystem::path& source_manifest);
}
