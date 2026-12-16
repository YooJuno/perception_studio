#include "vehicle_returns.hpp"
#include <Eigen/Geometry>
#include <Eigen/LU>
#include <algorithm>
#include <cmath>
#include <limits>

namespace perception {
namespace {
using CameraTransform = Eigen::Matrix<double,4,4,Eigen::RowMajor>;
using Intrinsics = Eigen::Matrix<double,3,3,Eigen::RowMajor>;

struct CameraBoxCoordinates {
  Eigen::Matrix3d direction_to_box;
  Eigen::Vector3d origin, half;
};

CameraBoxCoordinates CameraInBox(const Eigen::Map<const CameraTransform>& extrinsic, const ReviewBox& box)
{
  const auto q = ReviewBoxOrientation(box);
  const Eigen::Matrix3d local = Eigen::Quaterniond(q[3],q[0],q[1],q[2]).toRotationMatrix().transpose();
  const Eigen::Matrix3d direction = local * extrinsic.topLeftCorner<3,3>().transpose();
  return {direction,-direction * extrinsic.topRightCorner<3,1>() -
                    local * Eigen::Map<const Eigen::Vector3d>(box.center.data()),
          .5 * Eigen::Map<const Eigen::Vector3d>(box.size.data())};
}

// Slab intersection in box coordinates. Distances are in metres from the camera.
bool Intersect(const Eigen::Vector3d& origin, const Eigen::Vector3d& direction,
               const Eigen::Vector3d& half, double& entry, double& exit)
{
  entry = 0.;
  exit = std::numeric_limits<double>::infinity();
  for (int i = 0; i < 3; ++i) {
    if (std::abs(direction[i]) < 1e-10) {
      if (std::abs(origin[i]) > half[i]) return false;
      continue;
    }
    const double a = (-half[i]-origin[i])/direction[i], b = (half[i]-origin[i])/direction[i];
    entry = std::max(entry, std::min(a,b));
    exit = std::min(exit, std::max(a,b));
    if (exit < entry) return false;
  }
  return exit > 0.;
}
}

VehicleReturns ProjectVehicleReturns(const VehicleScan& scan, const SessionCameraGeometry& camera,
                                     const ReviewBox& box)
{
  VehicleReturns result;
  if (!ValidReviewBox(box)) return result;
  const Eigen::Map<const CameraTransform> ext(camera.camera_from_lidar.data());
  const Eigen::Map<const Intrinsics> intr(camera.intrinsics.data());
  const auto [camera_to_box,origin,half] = CameraInBox(ext,box);
  if (!origin.allFinite() || (origin.cwiseAbs().array() <= half.array()).all()) return result;
  constexpr double tolerance = .15;
  for (const auto& p : scan) {
    const Eigen::Vector3d xyz = ext.topLeftCorner<3,3>() * Eigen::Vector3d(p[0],p[1],p[2]) + ext.topRightCorner<3,1>();
    if (!xyz.allFinite() || xyz.z() <= .05) continue;
    const Eigen::Vector2d uv = (intr * xyz).hnormalized();
    if (!uv.allFinite() || uv.x() < 0 || uv.y() < 0 || uv.x() >= camera.image_size[0] || uv.y() >= camera.image_size[1]) continue;
    const double range = xyz.norm();
    double entry, exit;
    if (!Intersect(origin, camera_to_box * xyz / range, half, entry, exit) || range > exit + tolerance) continue;
    auto& pixels = range < entry - tolerance ? result.nearer : result.surface;
    pixels.push_back({float(uv.x()),float(uv.y())});
  }
  return result;
}

std::optional<double> DistanceToBoxAtCameraPixel(const SessionCameraGeometry& camera, const ReviewBox& box,
                                                double x, double y)
{
  if (!ValidReviewBox(box)) return std::nullopt;
  const Eigen::Map<const CameraTransform> ext(camera.camera_from_lidar.data());
  const Eigen::Map<const Intrinsics> intr(camera.intrinsics.data());
  const Eigen::Vector3d camera_direction = intr.inverse() * Eigen::Vector3d(x,y,1.);
  const auto [camera_to_box,origin,half] = CameraInBox(ext,box);
  if (!camera_direction.allFinite() || camera_direction.z() <= 0. || !origin.allFinite()) return std::nullopt;
  double entry, exit;
  if (!Intersect(origin,camera_to_box * camera_direction.normalized(),half,entry,exit)) return std::nullopt;
  return entry > 0. ? entry : exit;
}
}
