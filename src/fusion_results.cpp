#include "fusion_results.hpp"

#include <Eigen/Geometry>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <map>
#include <set>
#include <stdexcept>

namespace perception {
namespace {
using Json = nlohmann::json;
constexpr std::uintmax_t max_report_bytes = 64 * 1024 * 1024;

std::vector<FusionBox> ReadBoxes(const Json& rows, bool predictions)
{
  if (!rows.is_array()) throw std::runtime_error("Expected a list of 3D boxes for this frame.");
  std::set<std::string> ids;
  std::vector<FusionBox> boxes;
  boxes.reserve(rows.size());
  for (const auto& row : rows) {
    auto& item = boxes.emplace_back();
    auto& box = item.box;
    box.id = row.at("id").get<std::string>();
    box.label = row.at("class_name").get<std::string>();
    box.center = row.at("center").get<std::array<double, 3>>();
    box.size = row.at("size").get<std::array<double, 3>>();
    const auto q = row.at("orientation_xyzw").get<std::array<double, 4>>();
    Eigen::Quaterniond orientation(q[3], q[0], q[1], q[2]);
    if (!std::isfinite(orientation.norm()) || std::abs(orientation.norm() - 1.) > 1e-5)
      throw std::runtime_error("The comparison contains an invalid box orientation.");
    orientation.normalize();
    box.source_rotation = {orientation.x(), orientation.y(), orientation.z(), orientation.w()};
    const auto direction = orientation * Eigen::Vector3d::UnitX();
    box.yaw_deg = std::atan2(direction.y(), direction.x()) * (180. / std::acos(-1.));
    if (box.id.empty() || box.label.empty() || !ids.insert(box.id).second || !ValidReviewBox(box))
      throw std::runtime_error("The comparison contains an invalid or duplicate 3D box.");
    if (predictions) {
      const auto score = row.at("confidence").get<double>();
      if (!std::isfinite(score) || score < 0. || score > 1.)
        throw std::runtime_error("A prediction confidence is outside 0 to 1.");
      item.score = score;
      item.false_positive = row.at("false_positive").get<bool>();
    }
  }
  return boxes;
}

std::optional<FusionDetectionResult> ReadDetection(const char* key, const Json& sources, const Json& frame,
                                                   const std::map<std::string, const ReviewBox*>& annotations)
{
  const auto result = frame.find(key);
  if (result == frame.end()) return std::nullopt;
  FusionDetectionResult detection;
  detection.name = sources.at(key).get<std::string>();
  if (detection.name.empty()) throw std::runtime_error("The comparison is missing a detector name.");
  detection.boxes = ReadBoxes(result->at("boxes"), true);
  detection.matched = std::count_if(detection.boxes.begin(), detection.boxes.end(), [](const auto& item) {
    return !item.false_positive;
  });
  std::set<std::string> ids;
  for (const auto& id : result->at("missed_ids").get<std::vector<std::string>>()) {
    const auto box = annotations.find(id);
    if (box == annotations.end() || !ids.insert(id).second)
      throw std::runtime_error("A missed object does not identify a unique dataset label.");
    detection.missed.push_back(*box->second);
  }
  if (detection.matched + detection.missed.size() != annotations.size())
    throw std::runtime_error("The comparison has inconsistent matched and missed object counts.");
  return detection;
}
}

FusionResults LoadFusionResults(const std::filesystem::path& path, const SessionFrame& frame)
{
  if (!frame.world_from_lidar || !frame.timestamp_ns || frame.timestamp_domain.empty())
    throw std::runtime_error("This frame needs a recorded LiDAR timestamp and pose for comparison.");
  std::error_code status;
  const auto size = std::filesystem::file_size(path, status);
  if (status || size > max_report_bytes) throw std::runtime_error("Choose a detection comparison JSON smaller than 64 MB.");
  std::ifstream stream(path, std::ios::binary);
  if (!stream) throw std::runtime_error("The detection comparison could not be opened.");
  const auto report = Json::parse(stream);
  if (report.value("type", "") != "CameraLidarDetectionComparison" || report.value("schema_version", 0) != 1 ||
      report.value("dataset", "") != frame.dataset || report.value("coordinates", "") != "lidar_flu" ||
      report.value("units", "") != "meters")
    throw std::runtime_error("This is not a detection comparison for the active dataset.");
  const auto& frames = report.at("frames");
  const auto found = frames.find(frame.token);
  if (found == frames.end()) throw std::runtime_error("The comparison has no results for this LiDAR frame.");
  const auto& row = *found;
  const auto pose = row.at("world_from_lidar").get<std::array<double, 16>>();
  const bool same_pose = std::equal(pose.begin(), pose.end(), frame.world_from_lidar->begin(), [](double a, double b) {
    return std::isfinite(a) && std::abs(a - b) <= 1e-6;
  });
  if (row.value("scene", "") != frame.scene || row.value("timestamp_domain", "") != frame.timestamp_domain ||
      !row.at("timestamp_ns").is_number_integer() || row.at("timestamp_ns").get<std::int64_t>() != *frame.timestamp_ns ||
      !same_pose)
    throw std::runtime_error("The comparison frame does not match the recorded LiDAR time and pose.");

  FusionResults result;
  result.match_distance_m = report.at("match_distance_m").get<double>();
  if (!std::isfinite(result.match_distance_m) || result.match_distance_m <= 0. || result.match_distance_m > 10.)
    throw std::runtime_error("Invalid center distance in the detection comparison.");
  const auto& sources = report.at("sources");
  result.dataset.name = sources.at("dataset").get<std::string>();
  if (result.dataset.name.empty()) throw std::runtime_error("The comparison is missing a dataset label source.");
  result.dataset.boxes = ReadBoxes(row.at("dataset"), false);
  std::map<std::string, const ReviewBox*> annotations;
  for (const auto& box : result.dataset.boxes) annotations.emplace(box.box.id, &box.box);
  result.lidar = ReadDetection("lidar", sources, row, annotations);
  result.fusion = ReadDetection("fusion", sources, row, annotations);
  return result;
}
}
