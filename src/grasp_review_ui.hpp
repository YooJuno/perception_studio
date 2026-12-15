#pragma once

#include <filesystem>

namespace perception {
bool GraspReviewBusy();
bool PollGraspReview();
void OpenGraspReport(const std::filesystem::path& input);
bool DrawGraspReview(const std::filesystem::path& cache);
void ReleaseGraspReview();
}
