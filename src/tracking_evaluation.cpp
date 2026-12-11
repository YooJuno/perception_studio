#include "tracking_evaluation.hpp"

#include <lidar_viewer/training_job.hpp>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <map>
#include <stdexcept>
#include <unordered_map>

namespace perception {
namespace {
namespace fs = std::filesystem;
using nlohmann::json;

std::size_t Count(const json& value)
{
  if (!value.is_number_integer() || value.get<std::int64_t>() < 0) {
    throw std::runtime_error("Invalid scan or object count in tracking evaluation");
  }
  return value.get<std::size_t>();
}

double UnitMetric(const json& value)
{
  const auto score = value.get<double>();
  if (!std::isfinite(score) || score < 0 || score > 1) throw std::runtime_error("Invalid tracking metric");
  return score;
}

fs::path Python()
{
#ifdef _WIN32
  const auto* configured = _wgetenv(L"VISION_STUDIO_PYTHON");
#else
  const auto* configured = std::getenv("VISION_STUDIO_PYTHON");
#endif
  return configured && *configured ? fs::path(configured) : fs::u8path(PERCEPTION_PYTHON);
}

std::vector<std::string> EvaluationCommand(const PreparedSession& session, std::string_view scene, const fs::path& output)
{
  return {Python().u8string(), "-u", (fs::u8path(PERCEPTION_TOOLS) / "tracking_evaluation.py").u8string(),
          session.manifest.u8string(), "--scene=" + std::string(scene), "--output", output.u8string()};
}
}

bool CanEvaluateTracking(const SessionFrame& frame)
{
  return frame.dataset == "boreas-objects-v1" && frame.timestamp_domain == "boreas_unix";
}

TrackingEvaluation ReadTrackingEvaluation(const fs::path& path, const PreparedSession& session, std::string_view scene)
{
  std::ifstream input(path);
  if (!input) throw std::runtime_error("Cannot open tracking evaluation report");
  const auto report = json::parse(input);
  const auto name = report.value("scene", "");
  if (report.value("type", "") != "BoreasTrackingEvaluation" || report.value("schema_version", 0) != 1 ||
      name != scene || report.value("timestamp_domain", "") != "boreas_unix") {
    throw std::runtime_error("Choose a Boreas tracking report for the active scene");
  }
  std::unordered_map<std::string_view, std::size_t> indices;
  for (std::size_t i = 0; i < session.frames.size(); ++i) {
    const auto& frame = session.frames[i];
    if (frame.scene == name && CanEvaluateTracking(frame)) indices.emplace(frame.token, i);
  }
  TrackingEvaluation result{name, Count(report.at("replay_scans")), Count(report.at("labeled_scans")), {}, {},
    fs::u8path(report.value("source_revision", "")), fs::u8path(report.value("baseline_report", ""))};
  if (result.replay_scans != indices.size() || result.labeled_scans == 0 || result.labeled_scans > indices.size()) {
    throw std::runtime_error("Tracking evaluation does not match this recording");
  }
  const auto& profiles = report.at("profiles");
  const auto& events = report.at("events");
  if (!profiles.is_array() || profiles.empty() || !events.is_array()) {
    throw std::runtime_error("Tracking evaluation is incomplete");
  }
  std::map<std::pair<std::string, std::string>, std::size_t> expected_switches;
  for (const auto& row : profiles) {
    TrackingMetricsRow metric{row.at("name"), row.at("class_name"), UnitMetric(row.at("hota")),
      UnitMetric(row.at("idf1")), Count(row.at("switches")), Count(row.at("missed")), Count(row.at("false_positives"))};
    if (metric.profile.empty() || metric.category.empty() ||
        !expected_switches.emplace(std::make_pair(metric.profile, metric.category), metric.switches).second) {
      throw std::runtime_error("Invalid or repeated tracking profile and class");
    }
    result.metrics.push_back(std::move(metric));
  }
  const auto match = [&](const json& row, const char* id_key, const char* time_key) {
    const auto found = indices.find(row.at(id_key).get_ref<const std::string&>());
    const auto& stamp = row.at(time_key);
    if (found == indices.end() || !stamp.is_number_integer() ||
        session.frames[found->second].timestamp_ns != stamp.get<std::int64_t>()) {
      throw std::runtime_error("A tracking event does not match a scan in this recording");
    }
    return found->second;
  };
  for (const auto& row : events) {
    TrackingSwitch event{match(row, "previous_frame", "previous_timestamp_ns"), match(row, "frame", "timestamp_ns"),
      row.at("profile"), row.at("class_name"), row.at("ground_truth_id"), row.at("previous_track_id"),
      row.at("track_id"), UnitMetric(row.at("iou_3d"))};
    const auto expected = expected_switches.find({event.profile, event.category});
    if (expected == expected_switches.end() || expected->second == 0 || event.previous >= event.current ||
        event.reference_id.empty() || event.previous_id.empty() || event.current_id.empty() ||
        event.previous_id == event.current_id) {
      throw std::runtime_error("Invalid tracking ID change in the evaluation");
    }
    --expected->second;
    result.switches.push_back(std::move(event));
  }
  if (std::any_of(expected_switches.begin(), expected_switches.end(), [](const auto& pair) { return pair.second != 0; })) {
    throw std::runtime_error("Tracking switch totals do not match the recorded scan events");
  }
  return result;
}

fs::path StartTrackingEvaluation(lidar_viewer::TrainingJob& job, const PreparedSession& session,
                                 std::string_view scene, const fs::path& data, const fs::path& executable)
{
  if (job.Running()) throw std::runtime_error("A tracking evaluation is already running");
  if (data.empty() || executable.empty() || std::none_of(session.frames.begin(), session.frames.end(),
      [&](const SessionFrame& frame) { return frame.scene == scene && CanEvaluateTracking(frame); })) {
    throw std::runtime_error("Choose a Boreas Objects session with published tracks");
  }
  fs::create_directories(data);
  std::size_t index = 1;
  auto run = fs::absolute(data) / "run1";
  while (!fs::create_directory(run)) run.replace_filename("run" + std::to_string(++index));
  const auto output = run / "evaluation";
  auto arguments = EvaluationCommand(session, scene, output);
  arguments.insert(arguments.end(), {"--app", executable.u8string(), "--runtime", (data / "trackeval-1.3.0").u8string()});
  job.StartCommand(arguments, run / "worker.log");
  return output / "summary.json";
}

void StartTrackingReviewExport(lidar_viewer::TrainingJob& job, const PreparedSession& session, std::string_view scene,
                               const fs::path& report, const fs::path& tracklets)
{
  auto arguments = EvaluationCommand(session, scene, tracklets);
  arguments.insert(arguments.end(), {"--review-report", report.u8string()});
  job.StartCommand(arguments, tracklets.parent_path() / "review-export.log");
}

fs::path StartTrackingRevisionEvaluation(lidar_viewer::TrainingJob& job, const PreparedSession& session,
    std::string_view scene, const fs::path& baseline, const fs::path& revision, const fs::path& data)
{
  const auto output = revision.parent_path() / "evaluation";
  auto arguments = EvaluationCommand(session, scene, output);
  arguments.insert(arguments.end(), {"--revision", revision.u8string(), "--baseline", baseline.u8string(),
                                      "--runtime", (data / "trackeval-1.3.0").u8string()});
  job.StartCommand(arguments, revision.parent_path() / "evaluation.log");
  return output / "summary.json";
}
}
