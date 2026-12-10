#pragma once

#include "perception/session.hpp"

namespace perception {
struct MappingReviewFrame {
  std::size_t index;
  double position_error_m;
  std::optional<double> overlap;
};

struct MappingReviewMethod {
  std::string name;
  double rmse_m;
  std::vector<MappingReviewFrame> frames;
};

struct MappingReview {
  std::string scene;
  std::size_t common_frames;
  std::vector<MappingReviewMethod> methods;
};

MappingReview ReadMappingReview(const std::filesystem::path& path, const PreparedSession& session);
}
