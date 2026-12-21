#pragma once

#include "perception/session.hpp"

#include <lidar_viewer/data_io.hpp>

#include <cstddef>
#include <limits>

namespace perception {
struct ProjectedPoint {
  float x{}, y{};
  double range{};
  double depth = std::numeric_limits<double>::infinity();
  std::size_t scan_index{};
};

struct PointProjectionShift {
  std::size_t common_returns{};
  double p95_px{};
};

const std::array<double,16>* MountCalibration(const SessionFrame& frame, const SessionCamera& camera);
std::vector<ProjectedPoint> ProjectCameraPoints(const std::vector<KittiPoint>& scan, const SessionCameraGeometry& camera,
                                                const std::array<double,16>& transform);
PointProjectionShift MeasurePointProjectionShift(const std::vector<KittiPoint>& scan, const SessionCameraGeometry& camera,
                                                 const std::array<double,16>& mount_calibration);
}
