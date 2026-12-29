#pragma once

#include "perception/lidar_input.hpp"
#include <mutex>

namespace perception {
struct LidarCaptureIndex {
  LidarInput input;
  std::once_flag indexed;
  std::vector<FrameHandle> scans;
};
}
