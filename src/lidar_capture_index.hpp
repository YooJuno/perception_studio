#pragma once

#include <lidar_viewer/data_io.hpp>
#include <mutex>

namespace perception {
struct LidarCaptureIndex {
  std::once_flag indexed;
  std::vector<FrameHandle> scans;
};
}
