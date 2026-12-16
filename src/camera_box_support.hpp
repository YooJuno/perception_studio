#pragma once

#include <cstddef>
#include <vector>

struct KittiPoint;

namespace perception {
struct ReviewBox;
std::size_t CountLidarPointsInReviewBox(const ReviewBox& box, const std::vector<KittiPoint>& points);
}
