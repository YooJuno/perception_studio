#pragma once

#include "perception/session.hpp"

#include <memory>
#include <set>
#include <nlohmann/json_fwd.hpp>

namespace perception {
enum class FailureKind { Missed, FalsePositive, IdSwitch, TrackGap };
enum class FailureStatus { Pending, NeedsCorrection, Reviewed };

struct TrackTransition {
  std::string category, previous_id, current_id;
  std::size_t previous_frame;
  bool previous_still_visible;
  std::string previous_other_target{};
};

struct SensorFaultComparison {
  std::string mode, camera;
  std::size_t normal, fault, first, length;
  double yaw_deg;
  std::size_t delay_ms{};
  bool tracked{};
  std::vector<TrackTransition> transitions{};
  std::size_t comparison_index{};
  bool yaw_excluded{};
  std::optional<std::size_t> resolved;
  std::vector<std::string> missed_objects;
  std::vector<std::string> added_false_detections;
  std::vector<std::string> false_detections;
};

struct SensorFaultCounts {
  std::size_t normal, fault, introduced;
  std::optional<std::size_t> resolved;
  std::set<std::string> new_ids;
};

struct FailureCase {
  std::string id;
  std::shared_ptr<const PreparedSession> session;
  std::filesystem::path run;
  std::string model;
  FailureKind kind;
  std::size_t frame, count;
  std::optional<std::size_t> previous;
  std::string category, previous_id, current_id;
  std::optional<SensorFaultComparison> sensor_fault;
};

struct SavedComparison {
  std::filesystem::path report;
  std::string scene, pipeline, tracker, camera;
  std::size_t first{}, length{}, cases{};
  bool latest{}, recovery{}, sparse{}, previous_sweep{};
  bool has_alignment{};
  std::shared_ptr<const PreparedSession> session;
  std::string report_sha256;
};

struct FailureQueue {
  std::vector<FailureCase> cases;
  std::size_t scenes{}, skipped_reports{};
  std::vector<SavedComparison> comparisons;
};

const char* FailureKindLabel(FailureKind kind);
SensorFaultCounts ReadSensorFaultCounts(const nlohmann::json& row, bool match_false_detections = false);
FailureQueue ReadFailureQueue(const std::filesystem::path& cache);
nlohmann::json ReadSavedComparison(const SavedComparison& comparison);
FailureStatus ReadFailureStatus(const std::filesystem::path& directory, const FailureCase& item);
void SaveFailureStatus(const std::filesystem::path& directory, const FailureCase& item, FailureStatus status);

void OpenFailureReview(const std::filesystem::path& fault_report = {});
void DrawFailureDetails(const FailureCase& item);
void DrawFailureReviewStatus(const std::filesystem::path& directory, const FailureCase& item,
                             std::optional<FailureStatus>& status, std::string& error);
void DrawFailureReview(const std::filesystem::path& cache);
}
