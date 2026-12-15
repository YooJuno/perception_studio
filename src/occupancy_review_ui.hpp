#pragma once
#include <filesystem>

namespace perception {
void OpenOccupancyReview(const std::filesystem::path& path);
void DrawOccupancyReviewMenu(bool busy);
void OpenOccupancySetup();
void DrawOccupancyReview(const std::filesystem::path& datasets);
void ReleaseOccupancyReviewImages();
}
