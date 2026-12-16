#pragma once

#include "session_labels.hpp"

namespace perception {
using VehicleScan = std::vector<std::array<float, 3>>;
struct VehicleReturns {
  using Pixel = std::array<float, 2>;
  std::vector<Pixel> nearer, surface;
};

// Compare measured ranges along camera rays with the oriented box depth interval.
VehicleReturns ProjectVehicleReturns(const VehicleScan& scan, const SessionCameraGeometry& camera,
                                     const ReviewBox& box);
std::optional<double> DistanceToBoxAtCameraPixel(const SessionCameraGeometry& camera, const ReviewBox& box,
                                                double x, double y);
}
