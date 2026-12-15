#pragma once

#include <filesystem>

namespace perception {
void OpenGraspReview();
void OpenGraspReport(const std::filesystem::path& input);
void DrawGraspReview(const std::filesystem::path& cache);
void ReleaseGraspReview();
}
