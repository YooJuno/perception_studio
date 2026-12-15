#pragma once

#include <filesystem>

namespace perception {
void OpenDynamicMapReview(const std::filesystem::path& report);
void DrawDynamicMapReviewMenu(bool available);
void DrawDynamicMapReview(const std::filesystem::path& cache);
}
