#include "camera_point_projection.hpp"

#include <Eigen/Core>

#include <algorithm>
#include <cmath>

namespace perception {
namespace {
struct Pixel {
  double x, y, depth;
};

class PinholeCamera {
public:
  PinholeCamera(const SessionCameraGeometry& camera, const std::array<double,16>& transform)
    : intrinsics_(camera.intrinsics.data()), transform_(transform.data()), size_(camera.image_size)
  {}

  std::optional<Pixel> Project(const Eigen::Vector3d& lidar, double min_depth = 0., double border = 0.) const
  {
    const Eigen::Vector3d optical = transform_.topLeftCorner<3,3>() * lidar + transform_.topRightCorner<3,1>();
    if (!optical.allFinite() || optical.z() <= min_depth) return std::nullopt;
    const Eigen::Vector3d pixel = intrinsics_ * optical;
    const double x = pixel.x() / pixel.z(), y = pixel.y() / pixel.z();
    if (!(x >= border && x < size_[0] - border && y >= border && y < size_[1] - border)) return std::nullopt;
    return Pixel{x,y,optical.z()};
  }

private:
  Eigen::Map<const Eigen::Matrix<double,3,3,Eigen::RowMajor>> intrinsics_;
  Eigen::Map<const Eigen::Matrix<double,4,4,Eigen::RowMajor>> transform_;
  std::array<int,2> size_;
};

std::size_t ProjectionStride(std::size_t count)
{
  constexpr std::size_t max_samples = 200'000;
  return std::max<std::size_t>(1,(count + max_samples - 1) / max_samples);
}
}

const std::array<double,16>* MountCalibration(const SessionFrame& frame, const SessionCamera& camera)
{
  if (!frame.timestamp_ns || !camera.timestamp_ns || camera.timestamp_domain.empty() ||
      camera.timestamp_domain != frame.timestamp_domain || !camera.geometry ||
      !camera.geometry->camera_from_lidar_same_time) return nullptr;
  return &*camera.geometry->camera_from_lidar_same_time;
}

std::vector<ProjectedPoint> ProjectCameraPoints(const std::vector<KittiPoint>& scan, const SessionCameraGeometry& camera,
                                                const std::array<double,16>& transform)
{
  const PinholeCamera projection(camera,transform);
  const auto [width,height] = camera.image_size;
  const int columns = std::min(160,width);
  const int rows = std::min(90,height);
  std::vector<ProjectedPoint> points(static_cast<std::size_t>(columns) * rows);
  const auto stride = ProjectionStride(scan.size());
  for (std::size_t i = 0; i < scan.size(); i += stride) {
    const auto& point = scan[i];
    const Eigen::Vector3d lidar(point.x,point.y,point.z);
    const auto pixel = projection.Project(lidar);
    if (!pixel) continue;
    const auto column = std::min(columns - 1,static_cast<int>(pixel->x * columns / width));
    const auto row = std::min(rows - 1,static_cast<int>(pixel->y * rows / height));
    auto& nearest = points[static_cast<std::size_t>(row) * columns + column];
    if (pixel->depth < nearest.depth) {
      nearest = {static_cast<float>(pixel->x),static_cast<float>(pixel->y),lidar.norm(),pixel->depth};
    }
  }
  points.erase(std::remove_if(points.begin(),points.end(),[](const auto& p) { return !std::isfinite(p.depth); }),
               points.end());
  return points;
}

PointProjectionShift MeasurePointProjectionShift(const std::vector<KittiPoint>& scan, const SessionCameraGeometry& camera,
                                                 const std::array<double,16>& mount_calibration)
{
  const PinholeCamera aligned(camera,camera.camera_from_lidar);
  const PinholeCamera mount(camera,mount_calibration);
  const auto stride = ProjectionStride(scan.size());
  std::vector<double> distances;
  distances.reserve(scan.size() / stride);
  for (std::size_t i = 0; i < scan.size(); i += stride) {
    const auto& point = scan[i];
    const Eigen::Vector3d lidar(point.x,point.y,point.z);
    const auto a = aligned.Project(lidar,1.,1.);
    if (!a) continue;
    const auto b = mount.Project(lidar,1.,1.);
    if (b) distances.push_back(std::hypot(a->x - b->x,a->y - b->y));
  }
  if (distances.empty()) return {};
  const double rank = .95 * (distances.size() - 1);
  const auto high = distances.begin() + static_cast<std::ptrdiff_t>(std::ceil(rank));
  std::nth_element(distances.begin(),high,distances.end());
  const double fraction = rank - std::floor(rank);
  if (fraction == 0.) return {distances.size(),*high};
  const double low = *std::max_element(distances.begin(),high);
  return {distances.size(),low + fraction * (*high - low)};
}
}
