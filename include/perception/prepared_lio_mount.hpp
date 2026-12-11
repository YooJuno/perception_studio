#pragma once

#include "perception/prepared_scan_time.hpp"

#include <Eigen/Geometry>

#include <cmath>
#include <locale>
#include <string>

namespace perception {
inline Eigen::Isometry3d ReadImuFromLidar(const std::filesystem::path& directory)
{
  std::ifstream stream(directory / kImuFromLidarFile);
  stream.imbue(std::locale::classic());
  Eigen::Isometry3d transform = Eigen::Isometry3d::Identity();
  for (int row = 0; row < 3; ++row) {
    for (int column = 0; column < 4; ++column) {
      if (!(stream >> transform.matrix()(row, column))) throw std::runtime_error("Invalid IMU-to-LiDAR extrinsic file");
    }
  }
  std::string extra;
  const auto orientation = transform.linear();
  if (stream >> extra || !transform.matrix().allFinite() ||
      !(orientation.transpose() * orientation).isApprox(Eigen::Matrix3d::Identity(), 1e-6) ||
      std::abs(orientation.determinant() - 1.) > 1e-6) {
    throw std::runtime_error("Prepared LiDAR must have a rigid IMU extrinsic");
  }
  return transform;
}
}
