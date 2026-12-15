#include "stationary_alignment.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace perception {
namespace {
Eigen::Isometry3d WorldBox(const nlohmann::json& row)
{
  Eigen::Isometry3d world = Eigen::Isometry3d::Identity();
  const auto& matrix = row.at("world_from_lidar");
  for (int r = 0; r < 4; ++r)
    for (int c = 0; c < 4; ++c) world.matrix()(r,c) = matrix.at(r).at(c).get<double>();
  const auto& box = row.at("box_lidar");
  const auto& q = box.at("orientation_xyzw");
  const auto& t = box.at("center_m");
  const Eigen::Quaterniond rotation(q.at(3).get<double>(), q.at(0).get<double>(), q.at(1).get<double>(), q.at(2).get<double>());
  const Eigen::Vector3d center(t.at(0).get<double>(), t.at(1).get<double>(), t.at(2).get<double>());
  if (!world.matrix().allFinite() || !world.matrix().row(3).isApprox(Eigen::RowVector4d(0,0,0,1), 1e-6) ||
      !(world.linear().transpose() * world.linear()).isApprox(Eigen::Matrix3d::Identity(), 1e-5) ||
      world.linear().determinant() < 0. || !center.allFinite() || std::abs(rotation.norm() - 1.) > 1e-4)
    throw std::runtime_error("Invalid scan or vehicle pose");
  world.translate(center);
  world.rotate(rotation.normalized());
  return world;
}
}

std::vector<Eigen::Isometry3d> StationaryCorrections(const std::vector<const nlohmann::json*>& rows)
{
  if (rows.size() < 5) return {};
  std::vector<Eigen::Isometry3d> poses;
  const auto first = rows.front()->at("timestamp_ns").get<std::int64_t>();
  auto last = first;
  for (const auto* row : rows) {
    const auto stamp = row->at("timestamp_ns").get<std::int64_t>();
    if (!row->contains("world_from_lidar") || stamp < last ||
        static_cast<std::uint64_t>(stamp) - static_cast<std::uint64_t>(last) > 1'000'000'000) return {};
    last = stamp;
    poses.push_back(WorldBox(*row));
  }
  if (static_cast<std::uint64_t>(last) - static_cast<std::uint64_t>(first) < 1'000'000'000) return {};

  Eigen::Isometry3d consensus = Eigen::Isometry3d::Identity();
  for (int axis = 0; axis < 3; ++axis) {
    std::vector<double> coordinates;
    for (const auto& p : poses) coordinates.push_back(p.translation()[axis]);
    std::sort(coordinates.begin(), coordinates.end());
    const auto n = coordinates.size();
    consensus.translation()[axis] = .5 * (coordinates[n / 2] + coordinates[(n - 1) / 2]);
  }
  // A long narrow box does not resolve front vs rear. Keep each detection's
  // direction and average only the common orientation of the vehicle axes.
  const Eigen::Matrix3d half_turn = Eigen::Vector3d(-1., -1., 1.).asDiagonal();
  const Eigen::Quaterniond first_rotation(poses.front().linear());
  Eigen::Vector4d sum = Eigen::Vector4d::Zero();
  std::vector<bool> reversed;
  for (const auto& p : poses) {
    if ((p.translation() - consensus.translation()).norm() > .35) return {};
    const bool flip = p.linear().col(0).dot(poses.front().linear().col(0)) < 0.;
    reversed.push_back(flip);
    Eigen::Quaterniond q(p.linear());
    if (flip) q = Eigen::Quaterniond(p.linear() * half_turn);
    if (first_rotation.angularDistance(q) > .21) return {};
    if (q.dot(first_rotation) < 0.) q.coeffs() *= -1.;
    sum += q.coeffs();
  }
  consensus.linear() = Eigen::Quaterniond(sum.normalized()).toRotationMatrix();
  for (std::size_t i = 0; i < poses.size(); ++i) {
    auto target = consensus;
    if (reversed[i]) target.rotate(half_turn);
    poses[i] = target.inverse() * poses[i];
  }
  return poses;
}
}
