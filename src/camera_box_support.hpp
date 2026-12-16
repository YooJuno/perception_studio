#pragma once

#include <cstddef>
#include <filesystem>
#include <optional>
#include <string_view>
#include <vector>

struct KittiPoint;

namespace perception {
struct ReviewBox;
struct SessionFrame;
std::size_t CountLidarPointsInReviewBox(const ReviewBox& box, const std::vector<KittiPoint>& points);
std::vector<std::size_t> CameraViewsOfReviewBox(const SessionFrame& frame, const ReviewBox& box);
std::filesystem::path ExportReviewBoxCrop(const std::filesystem::path& output, const SessionFrame& frame,
                                         const ReviewBox& box, const std::vector<KittiPoint>& points,
                                         std::string_view camera, std::string_view annotation,
                                         std::optional<double> confidence);
}
