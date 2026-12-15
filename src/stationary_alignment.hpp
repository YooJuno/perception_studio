#pragma once

#include <Eigen/Geometry>
#include <nlohmann/json_fwd.hpp>
#include <vector>

namespace perception {
// Each transform maps one measured crop to the stationary consensus box.
// Empty when the earlier measurements do not support a single pose.
std::vector<Eigen::Isometry3d> StationaryCorrections(const std::vector<const nlohmann::json*>& rows);
}
