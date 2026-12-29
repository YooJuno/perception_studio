#include "perception/session.hpp"

#include <Eigen/LU>
#include <nlohmann/json.hpp>
#include "session_labels.hpp"
#include "lidar_capture_index.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <map>
#include <set>
#include <stdexcept>

namespace perception {
namespace {
using Json = nlohmann::json;

std::filesystem::path SensorPath(const Json& value, const std::filesystem::path& directory)
{
  const auto native = std::filesystem::u8path(value.get<std::string>());
  if (native.empty()) throw std::runtime_error("A sensor path is empty");
  return (native.is_absolute() ? native : directory / native).lexically_normal();
}

std::optional<std::int64_t> Timestamp(const Json& object, const char* key, bool strict = true)
{
  if (!object.contains(key)) return std::nullopt;
  const auto& value = object.at(key);
  if (!value.is_number_integer() || value.get<std::int64_t>() < 0) {
    if (strict) throw std::runtime_error(std::string("Invalid timestamp: ") + key);
    return std::nullopt;
  }
  return value.get<std::int64_t>();
}

template <int Size>
bool ReadMatrix(const Json& value, Eigen::Matrix<double, Size, Size>& matrix)
{
  if (!value.is_array() || value.size() != Size) return false;
  for (int row = 0; row < Size; ++row) {
    const auto& values = value[row];
    if (!values.is_array() || values.size() != Size) return false;
    for (int column = 0; column < Size; ++column) {
      if (!values[column].is_number()) return false;
      matrix(row, column) = values[column].get<double>();
    }
  }
  return matrix.allFinite();
}

MetadataState PoseMetadata(const Json& object, const char* key,
                           std::optional<std::array<double, 16>>* contents = nullptr)
{
  const auto pose = object.find(key);
  if (pose == object.end() || pose->is_null()) return MetadataState::Missing;
  Eigen::Matrix4d matrix;
  if (!ReadMatrix(*pose, matrix)) return MetadataState::Invalid;
  const auto rotation = matrix.topLeftCorner<3, 3>();
  constexpr double tolerance = 1e-4;
  if ((matrix.row(3) - Eigen::RowVector4d(0, 0, 0, 1)).cwiseAbs().maxCoeff() > tolerance ||
      (rotation.transpose() * rotation - Eigen::Matrix3d::Identity()).cwiseAbs().maxCoeff() > tolerance ||
      std::abs(rotation.determinant() - 1.) > tolerance) return MetadataState::Invalid;
  if (contents) {
    auto& flat = contents->emplace();
    for (int row = 0; row < 4; ++row) {
      for (int column = 0; column < 4; ++column) flat[row * 4 + column] = matrix(row, column);
    }
  }
  return MetadataState::Available;
}

MetadataState CalibrationMetadata(const Json& camera, std::optional<SessionCameraGeometry>& geometry)
{
  const auto declared = camera.find("calibrated");
  if (declared != camera.end() && *declared != true) return MetadataState::Invalid;
  const auto intrinsic = camera.find("K");
  if (intrinsic == camera.end() || intrinsic->is_null()) return MetadataState::Missing;
  Eigen::Matrix3d matrix;
  if (!ReadMatrix(*intrinsic, matrix) || matrix(0, 0) <= 0 || matrix(1, 1) <= 0 ||
      (matrix.row(2) - Eigen::RowVector3d(0, 0, 1)).cwiseAbs().maxCoeff() > 1e-6) {
    return MetadataState::Invalid;
  }
  SessionCameraGeometry result{};
  std::optional<std::array<double, 16>> extrinsic;
  const auto status = PoseMetadata(camera, "T_camera_source", &extrinsic);
  const auto dimensions = camera.find("image_size");
  if (status != MetadataState::Available || dimensions == camera.end()) return status;
  if (!dimensions->is_array() || dimensions->size() != 2) return MetadataState::Invalid;
  for (int axis = 0; axis < 2; ++axis) {
    const auto& size = dimensions->at(axis);
    if (!size.is_number_integer() || size.get<double>() <= 0 || size.get<double>() > 16384) {
      return MetadataState::Invalid;
    }
    result.image_size[axis] = size.get<int>();
  }
  result.camera_from_lidar = *extrinsic;
  PoseMetadata(camera, "T_camera_lidar_same_time", &result.camera_from_lidar_same_time);
  for (int row = 0; row < 3; ++row) {
    for (int col = 0; col < 3; ++col) result.intrinsics[row * 3 + col] = matrix(row, col);
  }
  geometry = result;
  return status;
}

void NormalizeBoreasVehicleAxes(SessionFrame& frame)
{
  if (frame.dataset != "boreas-objects-v1" || !frame.world_from_ego || !frame.world_from_lidar) return;
  using Matrix = Eigen::Matrix<double, 4, 4, Eigen::RowMajor>;
  Eigen::Map<Matrix> ego(frame.world_from_ego->data());
  const Eigen::Map<const Matrix> lidar(frame.world_from_lidar->data());
  // Older recordings used Applanix's forward +Y axis as vehicle +X.
  const Eigen::Vector3d forward = ego.col(1).head<3>();
  if (lidar.col(0).head<3>().dot(forward) < .95) return;
  ego.col(1).head<3>() = -ego.col(0).head<3>();
  ego.col(0).head<3>() = forward;
}

SessionFrame ReadFrame(const Json& object, const std::filesystem::path& directory)
{
  SessionFrame frame;
  frame.scene = object.at("scene").get<std::string>();
  frame.token = object.at("frame").get<std::string>();
  frame.dataset = object.value("dataset", "");
  if (frame.scene.empty() || frame.token.empty()) throw std::runtime_error("A scene or frame ID is empty");
  const auto scan = object.find(object.contains("lidar") ? "lidar" : "cloud");
  if (scan != object.end() && !scan->is_null()) frame.scan = SensorPath(*scan, directory);
  frame.timestamp_ns = Timestamp(object, "timestamp_ns");
  frame.timestamp_domain = object.value("timestamp_domain", "");
  frame.ego_timestamp_ns = Timestamp(object, "ego_timestamp_ns", false);
  const auto ego_clock = object.find("ego_timestamp_domain");
  frame.ego_timestamp_domain = ego_clock == object.end() ? frame.timestamp_domain :
      ego_clock->is_string() ? ego_clock->get<std::string>() : "";
  frame.ego_pose = PoseMetadata(object, "world_from_ego", &frame.world_from_ego);
  frame.lidar_pose = PoseMetadata(object, "world_from_lidar", &frame.world_from_lidar);
  NormalizeBoreasVehicleAxes(frame);
  PoseMetadata(object, "detector_from_lidar", &frame.detector_from_lidar);
  const auto& cameras = object.at("cameras");
  if (!cameras.is_array()) throw std::runtime_error("Frame cameras must be a list");
  for (const auto& camera : cameras) {
    SessionCamera stream;
    stream.channel = camera.at("camera_id").get<std::string>();
    stream.image = SensorPath(camera.at("image"), directory);
    stream.timestamp_ns = Timestamp(camera, "timestamp_ns");
    stream.source_timestamp_ns = camera.contains("source_timestamp_ns")
        ? Timestamp(camera, "source_timestamp_ns", false) : stream.timestamp_ns;
    stream.timestamp_domain = camera.value("timestamp_domain", "");
    stream.calibration = CalibrationMetadata(camera, stream.geometry);
    if (const auto identity = camera.find("calibration_id"); identity != camera.end() && identity->is_string())
      stream.calibration_id = identity->get<std::string>();
    frame.cameras.push_back(std::move(stream));
  }
  if (frame.scan.empty() && frame.cameras.empty()) throw std::runtime_error("Frame has no camera or LiDAR source");
  return frame;
}

std::filesystem::path ReviewComponent(const std::string& value)
{
  if (value.empty() || value == "." || value == ".." || value.find_first_of("/\\:") != std::string::npos) {
    throw std::runtime_error("A review identifier is not a filename component");
  }
  return std::filesystem::u8path(value);
}

Json ReadReview(const std::filesystem::path& path)
{
  std::ifstream source(path);
  if (!source) throw std::runtime_error("Cannot read candidate label file: " + path.u8string());
  return Json::parse(source);
}

}

std::filesystem::path SessionLabelDirectory(const SessionFrame& frame, const std::filesystem::path& root)
{
  return root / ReviewComponent(frame.scene) / ReviewComponent(frame.token);
}

std::filesystem::path LocalSessionLabels(const PreparedSession& session)
{
  const auto root = session.manifest.parent_path() / "labels";
  std::error_code error;
  return std::filesystem::is_directory(root, error) ? root : std::filesystem::path{};
}

void RequireSameLabelFrame(const Json& review, const SessionFrame& frame)
{
  if (!frame.timestamp_ns || frame.timestamp_domain.empty() || review.value("scene_id", "") != frame.token ||
      Timestamp(review, "timestamp_ns") != frame.timestamp_ns ||
      review.value("timestamp_domain", "") != frame.timestamp_domain) {
    throw std::runtime_error("Candidate labels do not match this session frame and timestamp");
  }
}

Json ReadSessionLabelScene(const std::filesystem::path& scene_path, const SessionFrame& frame)
{
  auto scene = ReadReview(scene_path);
  RequireSameLabelFrame(scene, frame);
  const auto source = scene.value("source", "");
  if (scene.value("schema_version", 0) != 1 || scene.value("type", "") != "SceneSnapshot" ||
      scene.value("frame_id", "") != "lidar_flu" || scene.value("units", "") != "meters" ||
      (source != "prediction" && source != "ground_truth")) {
    throw std::runtime_error("Expected a metric LiDAR SceneSnapshot for this frame");
  }
  return scene;
}

namespace {
void ApplyReview(const SessionFrame& frame, const SessionCamera& camera, const std::filesystem::path& root,
                 std::vector<std::string>& args)
{
  if (root.empty()) return;
  const auto directory = SessionLabelDirectory(frame, root);
  const auto scene_path = directory / "scene.json";
  if (!std::filesystem::is_regular_file(scene_path)) return;

  ReadSessionLabelScene(scene_path, frame);
  args.insert(args.end(), {"--scene", scene_path.u8string()});

  const auto camera_file = ReviewComponent(camera.channel).u8string();
  const auto preview_path = directory / std::filesystem::u8path(camera_file + ".jpg");
  if (!std::filesystem::is_regular_file(preview_path)) return;
  const auto review = ReadReview(directory / std::filesystem::u8path(camera_file + ".json"));
  RequireSameLabelFrame(review, frame);
  if (review.value("type", "") != "PseudoLabelReview" || review.value("camera_id", "") != camera.channel ||
      !camera.timestamp_ns || Timestamp(review, "image_timestamp_ns") != camera.timestamp_ns ||
      camera.timestamp_domain.empty() || review.value("image_timestamp_domain", "") != camera.timestamp_domain) {
    throw std::runtime_error("Candidate preview does not match the selected camera and timestamp");
  }
  args[1] = preview_path.u8string();
}
}

PreparedSession ReadPreparedSession(const std::filesystem::path& source)
{
  const auto manifest = std::filesystem::absolute(
      std::filesystem::is_directory(source) ? source / "frames.jsonl" : source).lexically_normal();
  std::ifstream file(manifest);
  if (!file) throw std::runtime_error("Cannot open session manifest: " + manifest.u8string());

  PreparedSession session{manifest, {}};
  std::map<std::string, std::shared_ptr<LidarCaptureIndex>> captures;
  std::set<std::pair<std::string, std::string>> seen;
  std::size_t line_number = 0;
  std::string line;
  while (std::getline(file, line)) {
    ++line_number;
    if (line.find_first_not_of(" \r\t") == std::string::npos) continue;
    try {
      const auto row = Json::parse(line);
      auto frame = ReadFrame(row, manifest.parent_path());
      if (const auto scan = row.find("lidar_capture_index"); scan != row.end()) {
        if (!scan->is_number_unsigned() || frame.scan.empty())
          throw std::runtime_error("A LiDAR recording frame requires a source and a scan index");
        const auto source = row.find("lidar_input");
        if (source == row.end() && frame.scan.extension() != ".pcap")
          throw std::runtime_error("The LiDAR recording index is missing its source");
        const auto key = source == row.end() ? frame.scan.u8string() : source->dump();
        auto& capture = captures[key];
        if (!capture) {
          capture = std::make_shared<LidarCaptureIndex>();
          capture->input.path = source == row.end() ? frame.scan : SensorPath(source->at("path"), manifest.parent_path());
          if (source != row.end()) {
            capture->input.points_topic = source->value("points_topic", "");
            capture->input.imu_topic = source->value("imu_topic", "");
            capture->input.inspect_samples = source->value("inspect_samples", false);
          }
        }
        frame.capture = capture;
        frame.capture_index = scan->get<std::size_t>();
      }
      if (!seen.emplace(frame.scene, frame.token).second) {
        throw std::runtime_error("Repeated scene and frame ID");
      }
      session.frames.push_back(std::move(frame));
    } catch (const std::exception& error) {
      throw std::runtime_error("Session line " + std::to_string(line_number) + ": " + error.what());
    }
  }
  if (file.bad()) throw std::runtime_error("Could not read the complete session manifest");
  if (session.frames.empty()) throw std::runtime_error("The session contains no frames");
  return session;
}

std::vector<std::string> SessionInput(const SessionFrame& frame, Workspace workspace,
                                      const std::filesystem::path& review_root, std::string_view camera_channel)
{
  if (workspace == Workspace::Lidar) {
    if (!std::filesystem::is_regular_file(frame.scan)) {
      throw std::runtime_error("LiDAR scan is missing: " + frame.scan.u8string());
    }
    return {frame.scan.u8string()};
  }

  const auto usable = [](const SessionCamera& camera) { return std::filesystem::is_regular_file(camera.image); };
  const auto preferred = std::find_if(frame.cameras.begin(), frame.cameras.end(), [&](const auto& camera) {
    if (!camera_channel.empty()) return camera.channel == camera_channel && usable(camera);
    return (camera.channel == "CAM_FRONT" || camera.channel == "image_02") && usable(camera);
  });
  const auto camera = preferred == frame.cameras.end() && camera_channel.empty() ?
      std::find_if(frame.cameras.begin(), frame.cameras.end(), usable) : preferred;
  if (camera == frame.cameras.end() && !camera_channel.empty()) {
    throw std::runtime_error("No " + std::string(camera_channel) + " image is available for frame " + frame.token);
  }
  if (camera == frame.cameras.end()) throw std::runtime_error("No camera image is available for frame " + frame.token);
  std::vector<std::string> args{"--input", camera->image.u8string()};
  ApplyReview(frame, *camera, review_root, args);
  return args;
}
}
