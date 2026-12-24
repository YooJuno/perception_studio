#include "perception/alpamayo_plan.hpp"

#include "perception/ego_path.hpp"

#include <Eigen/Geometry>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <map>
#include <stdexcept>

namespace perception {
namespace {
using Json = nlohmann::json;
using Time = std::int64_t;
using Matrix = Eigen::Matrix<double, 4, 4, Eigen::RowMajor>;
constexpr Time Step = 100'000'000;
constexpr int PoseCount = 16;
constexpr int ImagesPerCamera = 4;
constexpr int WaypointCount = 64;
constexpr double Pi = 3.14159265358979323846;
constexpr auto Model = "nvidia/Alpamayo-1.5-10B";

struct Image {
  const SessionCamera* camera;
  const SessionFrame* frame;
  Time time;
};

struct CameraSequence {
  std::string channel;
  std::array<Image, ImagesPerCamera> images{};
  double yaw{};
  double fov{};
};

double Degrees(double radians) { return radians * 180. / Pi; }

void AppendPose(Json& history, const std::map<Time, Matrix>& poses, const Matrix& origin, Time time)
{
  const auto hi = poses.lower_bound(time);
  if (hi == poses.end()) throw std::runtime_error("Alpamayo needs 1.5 s of ego pose history at this frame.");
  Eigen::Vector3d position = hi->second.topRightCorner<3, 1>();
  Eigen::Quaterniond rotation(hi->second.topLeftCorner<3, 3>());
  if (hi->first != time) {
    if (hi == poses.begin() || hi->first - std::prev(hi)->first > 2 * Step)
      throw std::runtime_error("Alpamayo needs 1.5 s of ego pose history without gaps over 200 ms.");
    const auto lo = std::prev(hi);
    const auto t = double(time - lo->first) / double(hi->first - lo->first);
    position = lo->second.topRightCorner<3, 1>() * (1. - t) + position * t;
    rotation = Eigen::Quaterniond(lo->second.topLeftCorner<3, 3>()).slerp(t, rotation);
  }
  const auto ego_from_world = origin.topLeftCorner<3, 3>().transpose();
  const Eigen::Vector3d xyz = ego_from_world * (position - origin.topRightCorner<3, 1>());
  const Eigen::Matrix3d rot = ego_from_world * rotation.toRotationMatrix();
  history.push_back({{"timestamp_ns", time}, {"xyz", {xyz.x(), xyz.y(), xyz.z()}},
                     {"rotation", {{rot(0,0),rot(0,1),rot(0,2)}, {rot(1,0),rot(1,1),rot(1,2)},
                                   {rot(2,0),rot(2,1),rot(2,2)}}}});
}

std::optional<CameraSequence> SampleCamera(const std::string& name, const std::map<Time, Image>& stream, Time cutoff)
{
  CameraSequence result;
  result.channel = name;
  Time latest = cutoff;
  for (int i = ImagesPerCamera - 1; i >= 0; --i) {
    const auto target = cutoff - (ImagesPerCamera - 1 - i) * Step;
    const auto next = stream.upper_bound(std::min(target, latest));
    if (next == stream.begin()) return {};
    const auto image = std::prev(next)->second;
    std::error_code error;
    if (target - image.time > Step ||
        !std::filesystem::is_regular_file(image.camera->image, error) ||
        std::any_of(result.images.begin() + i + 1, result.images.end(), [&](const Image& prior) {
          return prior.camera->image == image.camera->image;
        })) return {};
    result.images[i] = image;
    latest = image.time - 1;
  }
  const auto& last = result.images.back();
  const auto& geometry = *last.camera->geometry;
  const auto& frame = *last.frame;
  const Eigen::Map<const Matrix> ego(frame.world_from_ego->data()), lidar(frame.world_from_lidar->data());
  const auto& mount = geometry.camera_from_lidar_same_time.value_or(geometry.camera_from_lidar);
  const Eigen::Map<const Matrix> camera(mount.data());
  const Eigen::Vector3d axis = ego.topLeftCorner<3, 3>().transpose() * lidar.topLeftCorner<3, 3>() *
                               camera.topLeftCorner<3, 3>().row(2).transpose();
  if (axis.head<2>().norm() < .5) return {};
  result.yaw = Degrees(std::atan2(axis.y(), axis.x()));
  result.fov = Degrees(2. * std::atan(geometry.image_size[0] / (2. * geometry.intrinsics[0])));
  return result;
}

Json SelectCameras(const std::vector<CameraSequence>& cameras)
{
  const auto nearest = [&](double aim, double tolerance, const CameraSequence* except = nullptr) {
    const CameraSequence* best = nullptr;
    for (const auto& camera : cameras) {
      const auto distance = std::abs(camera.yaw - aim);
      if (&camera != except && distance <= tolerance &&
          (!best || distance < std::abs(best->yaw - aim))) best = &camera;
    }
    return best;
  };
  const auto* front = nearest(0., 25.);
  if (!front) throw std::runtime_error("Alpamayo needs four recent images from a calibrated front camera.");
  const CameraSequence* tele = nullptr;
  for (const auto& camera : cameras) {
    if (&camera == front || std::abs(camera.yaw) > 18.) continue;
    if (camera.fov < .70 * front->fov) {
      if (!tele || camera.fov < tele->fov) tele = &camera;
    } else if (front->fov < .70 * camera.fov) {
      tele = front;
      front = &camera;
    }
  }
  const std::array selected{nearest(62., 35.), front, nearest(-62., 35.), tele};
  constexpr std::array roles{0, 1, 2, 6};
  Json output = Json::array();
  for (std::size_t i = 0; i < selected.size(); ++i) {
    if (!selected[i]) continue;
    Json images = Json::array();
    for (const auto& image : selected[i]->images)
      images.push_back({{"path", image.camera->image.u8string()}, {"timestamp_ns", *image.camera->timestamp_ns},
                        {"source_timestamp_ns", *image.camera->source_timestamp_ns}});
    output.push_back({{"channel", selected[i]->channel}, {"index", roles[i]}, {"images", std::move(images)}});
  }
  return output;
}
}

nlohmann::json PrepareAlpamayoInput(const PreparedSession& session, std::size_t index)
{
  const auto& anchor = session.frames.at(index);
  if (!HasCaptureEgoPose(anchor)) throw std::runtime_error("Alpamayo needs a synchronized ego pose at this frame.");
  const auto cutoff = *anchor.timestamp_ns;
  std::map<Time, Matrix> poses;
  std::map<std::string, std::map<Time, Image>> cameras;
  for (std::size_t i = 0; i <= index; ++i) {
    const auto& frame = session.frames[i];
    if (frame.scene != anchor.scene || frame.timestamp_domain != anchor.timestamp_domain ||
        !HasCaptureEgoPose(frame) || *frame.timestamp_ns > cutoff || *frame.timestamp_ns < cutoff - 17 * Step) continue;
    const Eigen::Map<const Matrix> pose(frame.world_from_ego->data());
    if (!poses.emplace(*frame.timestamp_ns, pose).second)
      throw std::runtime_error("Alpamayo needs unique ego pose timestamps in this scene.");
    if (!frame.world_from_lidar) continue;
    for (const auto& camera : frame.cameras) {
      if (!camera.timestamp_ns || !camera.source_timestamp_ns || !camera.geometry ||
          camera.timestamp_domain != anchor.timestamp_domain) continue;
      if (*camera.timestamp_ns != *camera.source_timestamp_ns && !camera.geometry->camera_from_lidar_same_time) continue;
      const auto observed = std::max(*camera.timestamp_ns, *camera.source_timestamp_ns);
      if (observed > cutoff || observed < cutoff - ImagesPerCamera * Step) continue;
      cameras[camera.channel].emplace(observed, Image{&camera, &frame, observed});
    }
  }
  const Eigen::Map<const Matrix> origin(anchor.world_from_ego->data());
  Json history = Json::array();
  for (int i = PoseCount - 1; i >= 0; --i) AppendPose(history, poses, origin, cutoff - i * Step);
  std::vector<CameraSequence> sequences;
  for (const auto& [name, stream] : cameras)
    if (const auto sequence = SampleCamera(name, stream, cutoff)) sequences.push_back(*sequence);
  return {{"type", "AlpamayoInput"}, {"schema_version", 1}, {"scene", anchor.scene}, {"frame", anchor.token},
          {"timestamp_ns", cutoff}, {"coordinate_frame", "ego_flu"}, {"cameras", SelectCameras(sequences)},
          {"ego_history", std::move(history)}};
}

AlpamayoPlan ReadAlpamayoPlan(const std::filesystem::path& file, const SessionFrame& anchor)
{
  if (std::filesystem::file_size(file) > 64 * 1024) throw std::runtime_error("Alpamayo result is too large.");
  std::ifstream input(file, std::ios::binary);
  const auto result = Json::parse(input);
  if (!anchor.timestamp_ns || result.at("type") != "AlpamayoPlan" || result.at("schema_version") != 1 ||
      result.at("model") != Model || result.at("scene") != anchor.scene || result.at("frame") != anchor.token ||
      result.at("timestamp_ns") != *anchor.timestamp_ns || result.at("coordinate_frame") != "ego_flu" ||
      result.at("step_ns") != Step)
    throw std::runtime_error("Alpamayo returned a result for a different frame or model.");
  AlpamayoPlan plan;
  const auto& points = result.at("waypoints");
  if (!points.is_array() || points.size() != WaypointCount)
    throw std::runtime_error("Alpamayo returned an invalid trajectory length.");
  for (const auto& point : points) {
    if (!point.is_array() || point.size() != 3 ||
        !std::all_of(point.begin(), point.end(), [](const auto& value) {
          return value.is_number() && std::abs(value.template get<double>()) < 1.e4;
        })) throw std::runtime_error("Alpamayo returned an invalid waypoint.");
    plan.waypoints.push_back(point.get<std::array<double, 3>>());
  }
  plan.explanation = result.at("explanation").get<std::string>();
  return plan;
}
}
