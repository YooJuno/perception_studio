#pragma once

#include <lidar_viewer/mapping.hpp>
#include <nlohmann/json.hpp>

#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace perception {
enum class LoopReference {Consistent, Inconsistent, Unavailable};
enum class LoopDecision {Unreviewed, Approved, Rejected};

struct LoopCandidate {
  FrameHandle anchor;
  FrameHandle query;
  lidar_viewer::mapping::Pose anchor_from_query;
  double score;
  LoopReference reference_status;
  std::optional<double> reference_distance_m, translation_error_m, rotation_error_deg;
};

struct LoopOverlay {
  lidar_viewer::mapping::ScanOverlay anchor, query;
};

struct LoopReviewDocument {
  std::filesystem::path source;
  std::filesystem::path revision;
  nlohmann::json original;
  std::vector<LoopCandidate> candidates;
  std::vector<LoopDecision> decisions;
};

std::vector<LoopCandidate> ReadLoopReview(const std::filesystem::path& path);
LoopReviewDocument ReadLoopDecisions(const std::filesystem::path& path);
std::filesystem::path ExportLoopDecisions(const LoopReviewDocument& review);
LoopOverlay BuildLoopOverlay(const LoopCandidate& candidate);
void OpenLoopReview(const std::filesystem::path& path);
void ShowLoopReviewError(std::string message);
void DrawLoopReview();
}
