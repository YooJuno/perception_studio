#pragma once

#include "perception/session.hpp"

#include <memory>

namespace perception {
void OpenNavsimReview(const std::filesystem::path& directory);
void OpenTrajectoryAnalysis();
void DrawNavsimReviewMenu(bool busy);
void DrawNavsimReview(const std::shared_ptr<const PreparedSession>& session, const std::filesystem::path& reports_root);
void ReleaseNavsimReviewImages();
}
