#include "perception/session.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <fstream>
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

std::optional<std::int64_t> Timestamp(const Json& object, const char* key)
{
  if (!object.contains(key)) return std::nullopt;
  const auto& value = object.at(key);
  if (!value.is_number_integer() || value.get<std::int64_t>() < 0) {
    throw std::runtime_error(std::string("Invalid timestamp: ") + key);
  }
  return value.get<std::int64_t>();
}

SessionFrame ReadFrame(const Json& object, const std::filesystem::path& directory)
{
  SessionFrame frame;
  frame.scene = object.at("scene").get<std::string>();
  frame.token = object.at("frame").get<std::string>();
  frame.dataset = object.value("dataset", "");
  if (frame.scene.empty() || frame.token.empty()) throw std::runtime_error("A scene or frame ID is empty");
  frame.scan = SensorPath(object.at(object.contains("lidar") ? "lidar" : "cloud"), directory);
  frame.timestamp_ns = Timestamp(object, "timestamp_ns");
  frame.timestamp_domain = object.value("timestamp_domain", "");
  const auto& cameras = object.at("cameras");
  if (!cameras.is_array()) throw std::runtime_error("Frame cameras must be a list");
  for (const auto& camera : cameras) {
    frame.cameras.push_back({camera.at("camera_id").get<std::string>(), SensorPath(camera.at("image"), directory),
                             Timestamp(camera, "timestamp_ns"), camera.value("timestamp_domain", "")});
  }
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

void RequireSameFrame(const Json& review, const SessionFrame& frame)
{
  if (!frame.timestamp_ns || frame.timestamp_domain.empty() || review.value("scene_id", "") != frame.token ||
      Timestamp(review, "timestamp_ns") != frame.timestamp_ns ||
      review.value("timestamp_domain", "") != frame.timestamp_domain) {
    throw std::runtime_error("Candidate labels do not match this session frame and timestamp");
  }
}

void ApplyReview(const SessionFrame& frame, const SessionCamera& camera, const std::filesystem::path& root,
                 std::vector<std::string>& args)
{
  if (root.empty()) return;
  const auto directory = root / ReviewComponent(frame.scene) / ReviewComponent(frame.token);
  const auto scene_path = directory / "scene.json";
  if (!std::filesystem::is_regular_file(scene_path)) return;

  const auto scene = ReadReview(scene_path);
  RequireSameFrame(scene, frame);
  if (scene.value("type", "") != "SceneSnapshot" || scene.value("frame_id", "") != "lidar_flu" ||
      scene.value("source", "") != "prediction") {
    throw std::runtime_error("Expected a LiDAR teacher prediction for the selected frame");
  }
  args.insert(args.end(), {"--scene", scene_path.u8string()});

  const auto camera_file = ReviewComponent(camera.channel).u8string();
  const auto preview_path = directory / std::filesystem::u8path(camera_file + ".jpg");
  if (!std::filesystem::is_regular_file(preview_path)) return;
  const auto review = ReadReview(directory / std::filesystem::u8path(camera_file + ".json"));
  RequireSameFrame(review, frame);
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
  std::set<std::pair<std::string, std::string>> seen;
  std::size_t line_number = 0;
  std::string line;
  while (std::getline(file, line)) {
    ++line_number;
    if (line.find_first_not_of(" \r\t") == std::string::npos) continue;
    try {
      auto frame = ReadFrame(Json::parse(line), manifest.parent_path());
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

std::vector<std::string> SessionInput(const SessionFrame& frame, Workspace workspace, const std::filesystem::path& review_root)
{
  if (workspace == Workspace::Lidar) {
    if (!std::filesystem::is_regular_file(frame.scan)) {
      throw std::runtime_error("LiDAR scan is missing: " + frame.scan.u8string());
    }
    return {frame.scan.u8string()};
  }

  const auto usable = [](const SessionCamera& camera) { return std::filesystem::is_regular_file(camera.image); };
  const auto front = std::find_if(frame.cameras.begin(), frame.cameras.end(), [&](const auto& camera) {
    return (camera.channel == "CAM_FRONT" || camera.channel == "image_02") && usable(camera);
  });
  const auto camera = front == frame.cameras.end() ? std::find_if(frame.cameras.begin(), frame.cameras.end(), usable) : front;
  if (camera == frame.cameras.end()) throw std::runtime_error("No camera image is available for frame " + frame.token);
  std::vector<std::string> args{"--input", camera->image.u8string()};
  ApplyReview(frame, *camera, review_root, args);
  return args;
}
}
