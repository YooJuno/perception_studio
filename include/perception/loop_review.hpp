#pragma once

#include <lidar_viewer/mapping.hpp>

#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace perception {
enum class LoopReference {Consistent, Inconsistent, Unavailable};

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

std::vector<LoopCandidate> ReadLoopReview(const std::filesystem::path& path);
LoopOverlay BuildLoopOverlay(const LoopCandidate& candidate);
void OpenLoopReview(const std::filesystem::path& path);
void ShowLoopReviewError(std::string message);
void DrawLoopReview();
}
