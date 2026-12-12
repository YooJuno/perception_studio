#pragma once

#include "session_labels.hpp"

#include <memory>

namespace perception {
struct FusionBox {
  ReviewBox box;
  std::optional<double> score;
  bool false_positive{};
};

struct FusionSource {
  std::string name;
  std::vector<FusionBox> boxes;
};

struct FusionDetectionResult : FusionSource {
  std::vector<ReviewBox> missed;
  std::size_t matched{};
};

struct FusionResults {
  FusionSource dataset;
  std::optional<FusionDetectionResult> lidar, fusion;
  double match_distance_m{};
};

struct FusionReport;
std::shared_ptr<const FusionReport> ReadFusionReport(const std::filesystem::path& path);
std::optional<FusionResults> FindFusionResults(const FusionReport& report, const SessionFrame& frame);
}
