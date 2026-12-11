#pragma once

#include "perception/prepared_lio_mount.hpp"

#include <lidar_viewer/data_io.hpp>
#include <algorithm>

namespace perception {
template<class Scan>
std::int64_t DecodePreparedRkoScan(const std::filesystem::path& path, Scan& scan)
{
  namespace rko = rko_lio::core;
  FrameHandle handle;
  handle.path = path;
  handle.format = InputFormat::Numpy;
  const auto source = LoadFramePoints(handle);
  const auto timing = ReadPreparedScanTime(path, source.points.size());
  scan.points.reserve(source.points.size());
  scan.times.per_point.reserve(source.points.size());
  const auto last = std::max_element(timing.offsets_ns.begin(), timing.offsets_ns.end());
  scan.times.min = rko::Nsec(timing.first_ns);
  scan.times.max = rko::Nsec(timing.first_ns + *last);
  for (std::size_t i = 0; i < source.points.size(); ++i) {
    const auto& point = source.points[i];
    const Eigen::Vector3s xyz(point.x, point.y, point.z);
    if (!xyz.allFinite()) throw std::runtime_error("Nonfinite coordinate in prepared LiDAR scan");
    const auto range_squared = xyz.squaredNorm();
    if (range_squared < .09 || range_squared > 10000) continue;
    scan.points.push_back(xyz);
    scan.times.per_point.emplace_back(timing.first_ns + timing.offsets_ns[i]);
  }
  return timing.center_ns;
}

inline Sophus::SE3s PreparedRkoMount(const std::filesystem::path& imu_file)
{
  const auto transform = ReadImuFromLidar(imu_file.parent_path());
  return {transform.linear().cast<rko_lio::core::Scalar>(), transform.translation().cast<rko_lio::core::Scalar>()};
}
}
