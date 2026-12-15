#pragma once

#include <filesystem>

namespace perception {
void OpenStrideReview(const std::filesystem::path& report);
void OpenStrideExample(const std::filesystem::path& cache);
void DrawStrideReviewMenu(bool available);
void DrawStrideReview(const std::filesystem::path& cache);
void ReleaseStrideReviewImages();
}
