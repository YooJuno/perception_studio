#include "perception/driving_ground.hpp"

#include <lidar_viewer/data_io.hpp>

#include <algorithm>
#include <array>
#include <cmath>

namespace perception {
std::optional<double> EstimateDrivingGround(const std::vector<KittiPoint>& points, const Eigen::Matrix4d& ego_from_lidar)
{
  struct Bin { unsigned count{}; double sum{}; };
  std::array<Bin, 40> bins{};
  constexpr double lowest = -4.55, bin_width = .1;
  const double sensor_height = ego_from_lidar(2, 3);
  const auto stride = std::max<std::size_t>(1, points.size() / 16000);
  for (std::size_t i = 0; i < points.size(); i += stride) {
    const auto& raw = points[i];
    const Eigen::Vector3d point = (ego_from_lidar * Eigen::Vector4d(raw.x, raw.y, raw.z, 1.)).head<3>();
    if (!point.allFinite() || point.x() < 2. || point.x() > 12. || std::abs(point.y()) > 3.) continue;
    const double bin = (point.z() - sensor_height - lowest) / bin_width;
    if (bin < 0. || bin >= bins.size()) continue;
    auto& entry = bins[static_cast<std::size_t>(bin)];
    ++entry.count;
    entry.sum += point.z();
  }
  const auto ground = std::max_element(bins.begin(), bins.end(), [](const auto& a, const auto& b) {
    return a.count < b.count;
  });
  if (ground->count < 24) return {};
  return ground->sum / ground->count;
}
}
