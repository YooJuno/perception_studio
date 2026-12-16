#include "camera_box_support.hpp"
#include "session_labels.hpp"

#include <Eigen/Geometry>
#include <algorithm>
#include <lidar_viewer/data_io.hpp>

namespace perception {
std::size_t CountLidarPointsInReviewBox(const ReviewBox& box, const std::vector<KittiPoint>& points)
{
  if (!ValidReviewBox(box)) return 0;
  const Eigen::Map<const Eigen::Vector3d> center(box.center.data());
  const Eigen::Vector3d half_size = .5*Eigen::Map<const Eigen::Vector3d>(box.size.data());
  const auto q = ReviewBoxOrientation(box);
  const auto rotation = Eigen::Quaterniond(q[3],q[0],q[1],q[2]).normalized().toRotationMatrix();
  const Eigen::Vector3d extent = rotation.cwiseAbs()*half_size;
  return static_cast<std::size_t>(std::count_if(points.begin(),points.end(),[&](const auto& point) {
    const Eigen::Vector3d delta = Eigen::Vector3d(point.x,point.y,point.z)-center;
    return (delta.cwiseAbs().array() <= extent.array()).all() &&
           ((rotation.transpose()*delta).cwiseAbs().array() <= half_size.array()).all();
  }));
}
}
