#include "industrial_consistency.hpp"

#include <algorithm>
#include <cmath>
#include <set>
#include <stdexcept>

namespace perception::industrial {
namespace {
struct CapturePose {
  std::size_t view;
  Pose base_camera;
  Pose camera_object;
  Pose base_object;
  std::string capture_id;
  std::optional<Pose> tcp, object_tcp;
};

std::string CaptureId(const Json& report, const Json& recording)
{
  const auto id = recording.value("capture_id", "");
  if (!id.empty()) return "recording/" + id;
  if (!report.contains("dataset")) return {};
  const auto& dataset = report.at("dataset");
  if (!dataset.contains("name") || !dataset.contains("scene") || !dataset.contains("sensor") ||
      !dataset.contains("image")) return {};
  return "bop/" + Json::array({dataset.at("name"), dataset.at("scene"), dataset.at("sensor"), dataset.at("image")}).dump();
}

bool SameCapture(const CapturePose& a, const CapturePose& b)
{
  if (!a.capture_id.empty() && !b.capture_id.empty()) return a.capture_id == b.capture_id;
  return a.base_camera.matrix().isApprox(b.base_camera.matrix(), 1e-12) &&
         a.camera_object.matrix().isApprox(b.camera_object.matrix(), 1e-12);
}

std::vector<std::size_t> MajorityGroup(const std::vector<std::vector<std::size_t>>& neighbors,
                                       const std::vector<CapturePose>& captures)
{
  std::vector<bool> seen(captures.size());
  for (std::size_t i = 0; i < captures.size(); ++i) {
    if (seen[i]) continue;
    std::vector<std::size_t> component{i};
    seen[i] = true;
    for (std::size_t j = 0; j < component.size(); ++j) {
      for (const auto next : neighbors[component[j]]) {
        if (seen[next]) continue;
        seen[next] = true;
        component.push_back(next);
      }
    }
    if (component.size() <= captures.size() / 2 || component.size() < 2) continue;
    // Every member needs to agree with every other member in the component.
    if (!std::all_of(component.begin(), component.end(), [&](auto index) {
          return neighbors[index].size() + 1 == component.size();
        })) return {};
    for (auto& index : component) index = captures[index].view;
    std::sort(component.begin(), component.end());
    return component;
  }
  return {};
}
}

Json CheckPoseConsistency(const std::vector<std::filesystem::path>& reports, double max_position_m,
                          double max_rotation_deg)
{
  if (reports.size() < 2) throw std::runtime_error("Add at least two saved pose reports");
  if (!std::isfinite(max_position_m) || max_position_m <= 0 || !std::isfinite(max_rotation_deg) ||
      max_rotation_deg <= 0 || max_rotation_deg > 180) {
    throw std::runtime_error("Enter a positive position limit and a rotation limit between 0 and 180 degrees");
  }
  std::vector<CapturePose> captures;
  std::set<std::filesystem::path> visited;
  std::string model, robot_base, object_instance;
  Json views = Json::array();
  for (const auto& file : reports) {
    Json row{{"label", file.filename().u8string()}, {"path", file.u8string()}, {"status", "excluded"}};
    try {
      if (!visited.insert(std::filesystem::canonical(file)).second) {
        throw std::runtime_error("Duplicate report file");
      }
      const auto report = ReadJson(file);
      if (report.value("schema_version", 0) != 1 || report.value("units", "") != "meters" ||
          !report.contains("inference") || !IsFoundationPoseInference(report.at("inference"))) {
        throw std::runtime_error("Expected a saved FoundationPose report in meters");
      }
      const auto recording = report.value("recording", Json::object());
      if (recording.contains("name")) row["label"] = recording.at("name").get<std::string>();
      if (!report.contains("T_base_object") || !report.contains("T_base_camera_at_capture") ||
          !report.contains("calibration") || !report.at("calibration").value("accepted", false)) {
        throw std::runtime_error("Apply a valid robot setup to this capture");
      }
      const auto& object = report.at("object");
      if (!object.value("accepted", false)) throw std::runtime_error("Object pose is outside its fit limits");
      const auto base_camera = ReadPose(report.at("T_base_camera_at_capture"), "T_base_camera_at_capture");
      const auto camera_object = ReadPose(object.at("T_camera_object"), "T_camera_object");
      const Pose base_object = base_camera * camera_object;
      const auto stored = ReadPose(report.at("T_base_object"), "T_base_object");
      if (!stored.matrix().isApprox(base_object.matrix(), 1e-5)) {
        throw std::runtime_error("Stored object pose does not match the camera and robot transforms");
      }
      CapturePose capture{views.size(), base_camera, camera_object, base_object, CaptureId(report, recording), {}, {}};
      if (report.contains("T_base_tcp_goal") && report.contains("guidance") &&
          report.at("guidance").contains("T_object_tcp")) {
        capture.tcp = ReadPose(report.at("T_base_tcp_goal"), "T_base_tcp_goal");
        capture.object_tcp = ReadPose(report.at("guidance").at("T_object_tcp"), "T_object_tcp");
        const Pose expected = base_object * *capture.object_tcp;
        if (!capture.tcp->matrix().isApprox(expected.matrix(), 1e-5)) {
          throw std::runtime_error("Stored TCP does not match the object and task transforms");
        }
      }
      if (std::any_of(captures.begin(), captures.end(), [&](const auto& saved) { return SameCapture(capture, saved); })) {
        throw std::runtime_error("Duplicate capture");
      }
      const auto current_model = object.value("model", "");
      const auto current_base = recording.value("robot_base", "");
      const auto current_instance = recording.value("object_instance", "");
      if (current_model.empty() || (!model.empty() && current_model != model)) {
        throw std::runtime_error("Use the same CAD model for all views");
      }
      if (!robot_base.empty() && !current_base.empty() && current_base != robot_base) {
        throw std::runtime_error("Robot base differs from the other views");
      }
      if (!object_instance.empty() && !current_instance.empty() && current_instance != object_instance) {
        throw std::runtime_error("Object instance differs from the other views");
      }
      const double score = report.at("inference").at("depth_inlier_score").get<double>();
      if (!std::isfinite(score) || score <= 0 || score > 1) throw std::runtime_error("Invalid depth inlier score");
      model = current_model;
      if (!current_base.empty()) robot_base = current_base;
      if (!current_instance.empty()) object_instance = current_instance;
      captures.push_back(capture);
      row["status"] = "ready";
      row["depth_inlier_score"] = score;
      row["T_base_object"] = WritePose(base_object);
      if (capture.tcp) row["T_base_tcp_goal"] = WritePose(*capture.tcp);
      if (report.contains("guidance") && report.at("guidance").contains("capture_timestamp_skew_ms")) {
        row["capture_timestamp_skew_ms"] = report.at("guidance").at("capture_timestamp_skew_ms");
      }
      const auto& inference = report.at("inference");
      if (inference.contains("backend")) row["backend"] = inference.at("backend");
      if (inference.contains("provenance")) row["provenance"] = inference.at("provenance");
    } catch (const std::exception& error) {
      row["reason"] = error.what();
    }
    views.push_back(std::move(row));
  }

  std::vector<std::vector<std::size_t>> neighbors(captures.size());
  Json pairs = Json::array();
  for (std::size_t i = 0; i < captures.size(); ++i) {
    const auto& first = captures[i];
    for (std::size_t j = i + 1; j < captures.size(); ++j) {
      const auto& second = captures[j];
      const double position = (first.base_object.translation() - second.base_object.translation()).norm();
      const double rotation = PoseRotationDifferenceDegrees(first.base_object, second.base_object);
      const bool agrees = position <= max_position_m && rotation <= max_rotation_deg;
      if (agrees) {
        neighbors[i].push_back(j);
        neighbors[j].push_back(i);
      }
      Json pair{{"first_view", first.view}, {"second_view", second.view}, {"agrees", agrees},
                {"position_difference_m", position}, {"rotation_difference_deg", rotation}};
      if (first.tcp && second.tcp && first.object_tcp->matrix().isApprox(second.object_tcp->matrix(), 1e-8)) {
        pair["tcp_position_difference_m"] = (first.tcp->translation() - second.tcp->translation()).norm();
        pair["tcp_rotation_difference_deg"] = PoseRotationDifferenceDegrees(*first.tcp, *second.tcp);
      }
      pairs.push_back(std::move(pair));
    }
  }
  for (std::size_t i = 0; i < captures.size(); ++i) views[captures[i].view]["agreeing_views"] = neighbors[i].size();
  auto group = MajorityGroup(neighbors, captures);
  const char* status = "inconsistent";
  if (captures.size() < 2) status = "insufficient_views";
  else if (group.size() == captures.size()) status = "consistent";
  else if (!group.empty()) status = "majority_agreement";
  return {{"schema_version", 1}, {"units", "meters"},
          {"pose_consistency", {{"status", status}, {"model", model}, {"usable_views", captures.size()},
                                {"max_position_difference_m", max_position_m}, {"max_rotation_difference_deg", max_rotation_deg},
                                {"views", std::move(views)}, {"pairs", std::move(pairs)}, {"agreement_group", std::move(group)}}}};
}
}
