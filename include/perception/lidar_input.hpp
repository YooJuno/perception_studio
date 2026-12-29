#pragma once

#include <lidar_viewer/data_io.hpp>

namespace perception {
struct LidarInput {
  std::filesystem::path path;
  std::string points_topic;
  std::string imu_topic;
  bool inspect_samples{};
};

std::vector<FrameHandle> ResolveNativeLidarInput(const LidarInput& input);

inline std::int64_t LidarInputStamp(const FrameHandle& frame)
{
  return frame.format == InputFormat::LidarPcap || frame.format == InputFormat::Ros2Bag
    ? frame.bag_timestamp_ns : frame.scan_timestamp_ns.value_or(0);
}
}
