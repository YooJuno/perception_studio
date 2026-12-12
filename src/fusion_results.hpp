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

struct FusionSummaryCounts {
  std::size_t matched{}, false_positives{}, missed{};
};

struct FusionSummaryChanges {
  std::size_t recovered{}, newly_missed{};
};

struct FusionSummaryRow {
  std::string label;
  std::size_t reference_boxes{};
  std::optional<FusionSummaryCounts> lidar, fusion;
  std::optional<FusionSummaryChanges> changes;
};

struct FusionSummary {
  std::size_t frames{};
  FusionSummaryRow overall;
  std::vector<FusionSummaryRow> by_scene, by_class;
};

struct FusionReport;
std::shared_ptr<const FusionReport> ReadFusionReport(const std::filesystem::path& path);
std::optional<FusionResults> FindFusionResults(const FusionReport& report, const SessionFrame& frame);
const FusionSummary* GetFusionSummary(const FusionReport& report);
}
