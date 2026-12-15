#pragma once

#include <filesystem>

namespace perception {
void DrawDriveMaReviewMenu(bool enabled);
void DrawDriveMaReview(const std::filesystem::path& cache);
void OpenDriveMaReview(const std::filesystem::path& report);
void OpenDriveMaExample(const std::filesystem::path& cache);
}
