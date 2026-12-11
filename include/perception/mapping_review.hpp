#pragma once

#include "perception/session.hpp"

namespace lidar_viewer {class TrainingJob;}

namespace perception {
struct MappingReviewFrame {
  std::size_t index;
  double position_error_m;
  std::optional<double> overlap;
};

struct MappingReviewMethod {
  std::string name;
  double rmse_m;
  std::optional<std::size_t> accepted;
  std::optional<double> movement_rmse_m;
  std::optional<double> rotation_rmse_deg;
  std::vector<MappingReviewFrame> frames;
};

struct MappingReview {
  std::string scene;
  std::size_t common_frames;
  std::optional<double> rpe_distance_m;
  std::optional<std::size_t> rpe_pairs;
  std::vector<MappingReviewMethod> methods;
};

MappingReview ReadMappingReview(const std::filesystem::path& path, const PreparedSession& session);
std::filesystem::path StartMappingEvaluation(lidar_viewer::TrainingJob& job, const PreparedSession& session,
                                             std::string_view scene, double distance_m,
                                             const std::vector<std::filesystem::path>& trajectories,
                                             const std::filesystem::path& runs);
std::string MappingTrajectoryName(const std::filesystem::path& path);
}
