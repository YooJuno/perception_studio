#pragma once

#include "perception/session.hpp"

#include <Eigen/Core>

namespace perception {
struct CameraPixel {
  double x, y, depth, off_axis;
};

class PinholeCamera {
public:
  PinholeCamera(const SessionCameraGeometry& camera, const std::array<double,16>& transform)
    : intrinsics_(camera.intrinsics.data()), transform_(transform.data()), size_(camera.image_size)
  {}

  std::optional<CameraPixel> Project(const Eigen::Vector3d& lidar, double min_depth = 0., double border = 0.) const
  {
    const Eigen::Vector3d optical = transform_.topLeftCorner<3,3>() * lidar + transform_.topRightCorner<3,1>();
    if (!optical.allFinite() || optical.z() <= min_depth) return std::nullopt;
    const Eigen::Vector3d pixel = intrinsics_ * optical;
    const double x = pixel.x() / pixel.z(), y = pixel.y() / pixel.z();
    if (!(x >= border && x < size_[0] - border && y >= border && y < size_[1] - border)) return std::nullopt;
    return CameraPixel{x, y, optical.z(), optical.head<2>().squaredNorm() / (optical.z() * optical.z())};
  }

private:
  Eigen::Map<const Eigen::Matrix<double,3,3,Eigen::RowMajor>> intrinsics_;
  Eigen::Map<const Eigen::Matrix<double,4,4,Eigen::RowMajor>> transform_;
  std::array<int,2> size_;
};
}  // namespace perception
