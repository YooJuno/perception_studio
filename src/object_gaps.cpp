#include "object_gaps.hpp"
#include <Eigen/Geometry>

#include <algorithm>
#include <cmath>
#include <tuple>

namespace perception {
using Json = nlohmann::json;

std::optional<std::size_t> GapIndex::Find(const Json& track, std::size_t index) const
{
  const auto& row = track.at("observations").at(index);
  const auto it = frames.find({track.at("scene").get<std::string>(), row.at("frame").get<std::string>()});
  if (it == frames.end()) return {};
  const auto& frame = session.frames.at(it->second);
  if (!frame.timestamp_ns || frame.timestamp_domain.empty() || row.at("timestamp_ns") != *frame.timestamp_ns ||
      row.at("timestamp_domain") != frame.timestamp_domain) return {};
  return it->second;
}

namespace {
auto Priority(const Json& row)
{
  const auto& v = row.at("visibility");
  const auto& status = v.at("status");
  const auto kind = status == "foreground" ? 3 : status == "through" ? 2 : status == "inside" ? 1 : 0;
  return std::make_pair(kind, v.at("foreground").get<std::size_t>());
}

bool Neighbors(const GapIndex& index, const Json& track, std::size_t first)
{
  const auto a = index.Find(track, first), b = index.Find(track, first + 1);
  if (!a || !b || *a + 1 != *b) return false;
  const auto& left = index.session.frames[*a];
  const auto& right = index.session.frames[*b];
  return left.timestamp_domain == right.timestamp_domain && left.timestamp_ns < right.timestamp_ns;
}
}

GapIndex IndexObjectGaps(PreparedSession session, const Json& tracks)
{
  GapIndex result;
  result.session = std::move(session);
  for (std::size_t i = 0; i < result.session.frames.size(); ++i) {
    const auto& frame = result.session.frames[i];
    if (!result.frames.emplace(std::make_pair(frame.scene, frame.token), i).second)
      throw std::runtime_error("Ambiguous session frame for gap review");
  }
  for (std::size_t i = 0; i < tracks.size(); ++i) {
    const auto& track = tracks.at(i);
    const auto& rows = track.at("observations");
    for (std::size_t j = 0; j < rows.size(); ++j) {
      if (!rows.at(j).contains("visibility")) continue;
      GapRun gap{i, j, j, j, {}, {}};
      if (j && rows.at(j - 1).at("status") == "measured" && Neighbors(result, track, j - 1))
        gap.before = j - 1;
      while (j + 1 < rows.size() && rows.at(j + 1).contains("visibility") && Neighbors(result, track, j)) {
        gap.last = ++j;
        if (Priority(rows.at(j)) > Priority(rows.at(gap.focus))) gap.focus = j;
      }
      if (j + 1 < rows.size() && rows.at(j + 1).at("status") == "measured" && Neighbors(result, track, j))
        gap.after = j + 1;
      result.runs.push_back(gap);
    }
  }
  const auto key = [&](const GapRun& gap) {
    const auto& track = tracks.at(gap.track);
    return std::make_tuple(gap.Bracketed(), Priority(track.at("observations").at(gap.focus)),
                           gap.last - gap.first, track.at("points").get<std::size_t>());
  };
  std::stable_sort(result.runs.begin(), result.runs.end(), [&](const auto& a, const auto& b) { return key(a) > key(b); });
  return result;
}

std::vector<GapImage> GapIndex::Cameras(const Json& track, std::size_t index) const
{
  const auto frame_index = Find(track, index);
  if (!frame_index) return {};
  const auto& frame = session.frames.at(*frame_index);
  const auto& source = track.at("observations").at(index).at("box_lidar");
  ReviewBox box{};
  box.center = source.at("center_m").get<decltype(box.center)>();
  box.size = source.at("size_m").get<decltype(box.size)>();
  const auto q = box.source_rotation = source.at("orientation_xyzw").get<decltype(box.source_rotation)>();
  const double norm = q[0]*q[0] + q[1]*q[1] + q[2]*q[2] + q[3]*q[3];
  if (!std::isfinite(norm) || std::abs(norm - 1.) > 1e-5) return {};
  box.yaw_deg = std::atan2(2*(q[3]*q[2] + q[0]*q[1]), 1 - 2*(q[1]*q[1] + q[2]*q[2])) * 180. / std::acos(-1.);
  return VehicleViews(frame, box);
}

std::vector<GapImage> VehicleViews(const SessionFrame& frame, const ReviewBox& box, bool prefer_front)
{
  if (!frame.timestamp_ns || frame.timestamp_domain.empty()) return {};
  std::vector<GapImage> options;
  for (const auto& camera : frame.cameras) {
    if (camera.calibration != MetadataState::Available || !camera.geometry || camera.channel.empty() ||
        !camera.timestamp_ns || camera.timestamp_domain != frame.timestamp_domain) continue;
    const long double skew = static_cast<long double>(*camera.timestamp_ns) - *frame.timestamp_ns;
    if (std::abs(skew) > 50'000'000) continue;
    const auto projected = ProjectReviewBox(box, {camera, *camera.geometry, "session_calibration"});
    if (!projected || projected->edges.empty()) continue;
    const auto& b = projected->bounds;
    if (b[2] - b[0] < 2 || b[3] - b[1] < 2) continue;
    options.push_back({camera.image, camera.channel, double(skew / 1e6L), camera.geometry->image_size,
                       *projected, *camera.geometry});
  }
  const auto area = [](const auto& b) { return (b[2] - b[0]) * (b[3] - b[1]); };
  std::stable_sort(options.begin(), options.end(), [&](const auto& a, const auto& b) {
    return area(a.projection.bounds) > area(b.projection.bounds);
  });
  if (prefer_front) {
    std::stable_partition(options.begin(), options.end(), [&](const auto& view) {
      return VehicleFrontPixel(view.geometry, box).has_value();
    });
  }
  return options;
}

std::optional<std::array<double,2>> VehicleFrontPixel(const SessionCameraGeometry& camera, const ReviewBox& box)
{
  if (!ValidReviewBox(box)) return {};
  const auto q = ReviewBoxOrientation(box);
  const Eigen::Quaterniond rotation(q[3], q[0], q[1], q[2]);
  const Eigen::Vector3d front = Eigen::Map<const Eigen::Vector3d>(box.center.data()) +
                                rotation * Eigen::Vector3d(box.size[0]*.5, 0., 0.);
  const Eigen::Map<const Eigen::Matrix<double,4,4,Eigen::RowMajor>> ext(camera.camera_from_lidar.data());
  const Eigen::Map<const Eigen::Matrix<double,3,3,Eigen::RowMajor>> intr(camera.intrinsics.data());
  const Eigen::Vector3d point = ext.topLeftCorner<3,3>() * front + ext.topRightCorner<3,1>();
  if (point.z() <= .05) return {};
  const Eigen::Vector2d pixel = (intr * point).hnormalized();
  if (!pixel.allFinite() || pixel.x() < 0 || pixel.y() < 0 ||
      pixel.x() >= camera.image_size[0] || pixel.y() >= camera.image_size[1]) return {};
  return std::array<double,2>{pixel.x(),pixel.y()};
}

namespace {
auto GapProjector(const Json& row, const GapImage& camera)
{
  const auto& box = row.at("box_lidar");
  const auto center = box.at("center_m").get<std::array<double, 3>>();
  const auto q = box.at("orientation_xyzw").get<std::array<double, 4>>();
  const Eigen::Quaterniond rotation(q[3], q[0], q[1], q[2]);
  if (!std::isfinite(rotation.norm()) || std::abs(rotation.norm() - 1.) > 1e-5)
    throw std::runtime_error("Invalid gap orientation");
  const Eigen::Map<const Eigen::Matrix<double, 4, 4, Eigen::RowMajor>> ext(camera.geometry.camera_from_lidar.data());
  const Eigen::Matrix3d intr =
    Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>(camera.geometry.intrinsics.data());
  const Eigen::Matrix3d camera_from_object = ext.topLeftCorner<3,3>() * rotation.toRotationMatrix();
  const Eigen::Vector3d origin = ext.topLeftCorner<3,3>() * Eigen::Map<const Eigen::Vector3d>(center.data()) +
                                 ext.topRightCorner<3,1>();
  return [camera_from_object, origin, intr, size = camera.dimensions](double x, double y, double z)
      -> std::optional<GapPixel> {
    const Eigen::Vector3d point = camera_from_object * Eigen::Vector3d(x,y,z) + origin;
    if (point.z() <= .05) return {};
    const Eigen::Vector2d pixel = (intr * point).hnormalized();
    if (!pixel.allFinite() || pixel.x() < 0. || pixel.y() < 0. || pixel.x() >= size[0] || pixel.y() >= size[1])
      return {};
    return GapPixel{pixel.x(),pixel.y()};
  };
}
}

std::vector<std::optional<GapPixel>> ProjectGapPoints(const Json& row, const GapImage& camera,
                                                    const std::vector<std::array<float,3>>& local)
{
  const auto project = GapProjector(row, camera);
  std::vector<std::optional<GapPixel>> pixels;
  pixels.reserve(local.size());
  for (const auto& point : local) pixels.push_back(project(point[0],point[1],point[2]));
  return pixels;
}

GapPixels ProjectGapReturns(const Json& row, const GapImage& camera)
{
  const auto project = GapProjector(row, camera);
  const auto& examples = row.at("visibility").at("examples");
  constexpr const char* names[]{"foreground", "inside", "through"};
  GapPixels result;
  for (int k = 0; k < 3; ++k) {
    const auto it = examples.find(names[k]);
    if (it == examples.end()) continue;
    for (const auto& sample : *it)
      if (auto pixel = project(sample.at(0).get<double>(), sample.at(1).get<double>(), sample.at(2).get<double>()))
        result[k].push_back(*pixel);
  }
  return result;
}
}
