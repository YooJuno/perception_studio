#pragma once

#include "session_labels.hpp"

#include <memory>

namespace perception {
struct FusionCameraEvidence {
  std::string channel;
  std::array<double,4> bounds;
  double overlap{}, confidence{};
};

struct FusionBoxMatch {
  std::string label_id;
  double center_error_m{};
};

struct FusionBox {
  ReviewBox box;
  std::optional<double> score;
  bool false_positive{};
  std::vector<FusionCameraEvidence> camera_evidence;
  std::optional<FusionBoxMatch> match;
  bool camera_recovered{};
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
  std::optional<FusionDetectionResult> camera, candidate;
  bool show_detector_names{};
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
  std::optional<FusionSummaryCounts> camera, candidate;
};

struct FusionOfficialScores {
  double mean_ap{}, nd_score{};
};

struct FusionOfficialEvaluation {
  std::string split;
  std::size_t samples{};
  std::optional<FusionOfficialScores> lidar, fusion;
  std::optional<FusionOfficialScores> camera, candidate;
};

struct FusionSummary {
  std::size_t frames{};
  FusionSummaryRow overall;
  std::vector<FusionSummaryRow> by_scene, by_class;
  std::optional<FusionOfficialEvaluation> official;
  std::string scope;
};

enum class FusionIssueKind { Missed, FalsePositive, Recovered, NewlyMissed };
enum class FusionDetector { Lidar, Fusion, Camera, Candidate };

struct FusionIssueFilter {
  FusionIssueKind kind{};
  FusionDetector detector{};
  std::string scene;
  std::string class_name;
};

struct FusionReport;
bool IsNuScenesSubmission(const std::filesystem::path& path);
bool IsNuScenesOfficialEvaluation(const std::filesystem::path& path);
std::shared_ptr<const FusionReport> ReadFusionReport(const std::filesystem::path& path);
std::optional<FusionResults> FindFusionResults(const FusionReport& report, const SessionFrame& frame);
const FusionSummary* GetFusionSummary(const FusionReport& report);
bool HasCameraRecoveryCandidates(const FusionReport& report);
std::optional<float> Argoverse2RescoreThreshold(const FusionReport& report, const std::filesystem::path& folder);
const FusionDetectionResult* FindFusionDetector(const FusionResults& results, FusionDetector detector);
std::vector<FusionBox> FindFusionIssues(const FusionResults& results, const FusionIssueFilter& filter);
std::vector<std::size_t> FindFusionIssueFrames(const FusionReport& report, const PreparedSession& session,
                                              const FusionIssueFilter& filter);
}
