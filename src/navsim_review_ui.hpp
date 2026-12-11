#pragma once

#include <filesystem>

namespace perception {
void OpenNavsimReview(const std::filesystem::path& directory);
void DrawNavsimReviewMenu(bool busy);
void DrawNavsimReview();
void ReleaseNavsimReviewImages();
}
