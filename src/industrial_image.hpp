#pragma once

#include "perception/industrial.hpp"

#include <opencv2/core.hpp>

namespace perception::industrial {
cv::Mat ReadImage(const std::filesystem::path& file, int flags);
Eigen::Matrix3d Intrinsics(const Json& data);
}
