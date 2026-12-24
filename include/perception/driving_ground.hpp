#pragma once

#include <Eigen/Core>
#include <optional>
#include <vector>

struct KittiPoint;

namespace perception {
std::optional<double> EstimateDrivingGround(const std::vector<KittiPoint>& points, const Eigen::Matrix4d& ego_from_lidar);
}
