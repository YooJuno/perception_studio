#pragma once

#include <lidar_viewer/mapping.hpp>
#include <nlohmann/json.hpp>

#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace perception {
enum class LoopReference {Consistent, Inconsistent, Measured, Unavailable};
enum class LoopDecision {Unreviewed, Approved, Rejected};

struct LoopCandidate {
  FrameHandle anchor;
  FrameHandle query;
  lidar_viewer::mapping::Pose anchor_from_query;
  std::optional<double> score;
  LoopReference reference_status;
  std::optional<double> reference_distance_m, translation_error_m, rotation_error_deg;
  std::optional<std::size_t> inliers;
};

struct LoopOverlay {
  lidar_viewer::mapping::ScanOverlay anchor, query, unaligned;
};

struct MissedRevisits {
  std::size_t not_verified{}, failed{}, below_threshold{}, disagreement{};
};

struct RevisitExample {
  LoopCandidate pair;
  std::size_t anchor{}, query{};
  std::string stage;
  double distance{};
  std::optional<double> heading, overlap, drift, rotation;
};

struct RevisitSearch {
  std::string profile;
  std::vector<RevisitExample> examples;
  std::optional<MissedRevisits> misses, single_misses;
  std::size_t scans{}, accepted{}, queries{}, positives{}, matches{}, negatives{}, alerts{}, gaps{}, nearby{}, missing{};
  double exclusion_s{}, score{}, longest_interval_s{}, radius_m{}, departure_m{};
  std::size_t window{1}, full_windows{}, single_matches{}, single_alerts{}, single_queries{};
  double seconds{}, single_seconds{};
  std::vector<int> best_pairs;  // Zero-based source indices, one per query in recording order.
};

struct KissMatcherStatistics {
  std::string version;
  std::size_t rotation_inliers{}, final_inliers{};
  double elapsed_ms{};
  bool upstream_valid{};
};

struct MapClosuresStatistics {
  std::string version;
  std::size_t scans{}, local_maps{};
};

struct LoopReviewDocument {
  std::filesystem::path source;
  std::filesystem::path revision;
  nlohmann::json original;
  std::vector<LoopCandidate> candidates;
  std::vector<LoopDecision> decisions;
  std::optional<KissMatcherStatistics> kiss_matcher;
  std::optional<MapClosuresStatistics> map_closures;
  std::optional<RevisitSearch> search;
};

std::vector<LoopCandidate> ReadLoopReview(const std::filesystem::path& path);
LoopReviewDocument ReadLoopDecisions(const std::filesystem::path& path);
std::filesystem::path ExportLoopDecisions(const LoopReviewDocument& review);
LoopOverlay BuildLoopOverlay(const LoopCandidate& candidate);
void OpenLoopReview(const std::filesystem::path& path);
void ShowLoopReviewError(std::string message);
void DrawLoopReview();
}
