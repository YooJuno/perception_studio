#include "fusion_results.hpp"

#include <chrono>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>

namespace {
using namespace perception;

ReviewBox Label(std::string id, std::string name)
{
  return {std::move(id), std::move(name), {3., 0., 0.}, {2., 1., 1.}, {0., 0., 0., 1.}};
}

const FusionBox& OnlyIssue(const std::vector<FusionBox>& issues, const char* id)
{
  if (issues.size() != 1 || issues.front().box.id != id)
    throw std::runtime_error(std::string("Expected exactly this issue: ") + id);
  return issues.front();
}

void CheckReportModes()
{
  using Json = nlohmann::json;
  const auto path = std::filesystem::temp_directory_path() /
      ("perception-detector-report-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".json");
  struct Cleanup {
    std::filesystem::path path;
    ~Cleanup() { std::error_code error; std::filesystem::remove(path, error); }
  } cleanup{path};
  const std::array<double, 16> pose{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
  SessionFrame frame;
  frame.dataset = "nuscenes";
  frame.token = "scan";
  frame.scene = "scene-0103";
  frame.timestamp_ns = 123;
  frame.timestamp_domain = "nuscenes_unix";
  frame.world_from_lidar = pose;
  PreparedSession session;
  session.frames = {frame};
  const Json box{{"id", "matched-label"}, {"class_name", "car"}, {"center", {3., 0., 0.}},
                 {"size", {2., 1., 1.}}, {"orientation_xyzw", {0., 0., 0., 1.}}};
  auto missed = box;
  missed["id"] = "missed-label";
  auto matched = box;
  matched["id"] = "prediction";
  matched["confidence"] = .9;
  matched["false_positive"] = false;
  auto fp = matched;
  fp["id"] = "false-positive";
  fp["false_positive"] = true;
  const Json detection{{"boxes", Json::array({matched, fp})}, {"missed_ids", {"missed-label"}}};
  const std::vector<std::vector<std::string>> combinations{{"lidar"}, {"fusion"}, {"camera"},
      {"lidar", "fusion"}, {"camera", "lidar"}, {"camera", "fusion"},
      {"camera", "candidate"}, {"lidar", "candidate"}, {"fusion", "candidate"}};
  for (const auto& modes : combinations) {
    Json sources{{"dataset", "Official labels"}};
    Json row{{"scene", frame.scene}, {"timestamp_ns", 123}, {"timestamp_domain", frame.timestamp_domain},
             {"world_from_lidar", pose}, {"dataset", Json::array({box, missed})}};
    Json counts = Json::object(), scores = Json::object();
    for (const auto& mode : modes) {
      sources[mode] = mode;
      row[mode] = detection;
      counts[mode] = {{"matched", 1}, {"false_positives", 1}, {"missed", 1}};
      scores[mode] = {{"mean_ap", .25}, {"nd_score", .32}};
    }
    Json total{{"reference_boxes", 2}, {"detection_counts", counts}};
    const bool paired = counts.contains("lidar") && counts.contains("fusion");
    if (paired) total["paired_changes"] = {{"recovered", 0}, {"newly_missed", 0}};
    auto scene = total, category = total, summary = total;
    scene["label"] = frame.scene;
    category["label"] = "car";
    summary["frames"] = 1;
    summary["by_scene"] = Json::array({scene});
    summary["by_class"] = Json::array({category});
    Json report{{"type", "CameraLidarDetectionComparison"}, {"schema_version", 1}, {"dataset", "nuscenes"},
                {"coordinates", "lidar_flu"}, {"units", "meters"}, {"match_distance_m", 2.},
                {"sources", sources}, {"frames", {{"scan", row}}}, {"summary", summary},
                {"provenance", {{"official_evaluation", {{"split", "mini_val"}, {"samples", 1u}, {"detectors", scores}}}}}};
    { std::ofstream stream(path); stream << report; }
    const auto loaded = ReadFusionReport(path);
    const auto result = FindFusionResults(*loaded, frame);
    const auto* totals = GetFusionSummary(*loaded);
    if (!result || !totals || !totals->official || totals->overall.changes.has_value() != paired)
      throw std::runtime_error("The saved report lost its detector summary or official scores.");
    for (const auto& mode : modes) {
      const auto detector = mode == "camera" ? FusionDetector::Camera
                          : mode == "candidate" ? FusionDetector::Candidate
                          : mode == "fusion" ? FusionDetector::Fusion : FusionDetector::Lidar;
      const auto* predictions = FindFusionDetector(*result, detector);
      if (!predictions || predictions->matched != 1 || predictions->boxes.size() != 2)
        throw std::runtime_error("The saved predictions did not load for the selected sensor mode.");
      FusionIssueFilter filter{FusionIssueKind::Missed, detector, frame.scene, "car"};
      OnlyIssue(FindFusionIssues(*result, filter), "missed-label");
      if (FindFusionIssueFrames(*loaded, session, filter) != std::vector<std::size_t>{0})
        throw std::runtime_error("The missed object did not identify its recorded frame.");
      filter.kind = FusionIssueKind::FalsePositive;
      OnlyIssue(FindFusionIssues(*result, filter), "false-positive");
    }
    if (counts.contains("camera") && (!totals->overall.camera || !totals->official->camera ||
                                    totals->official->camera->mean_ap != .25))
      throw std::runtime_error("The camera summary or official mAP was lost.");
    if (counts.contains("candidate") && (!totals->overall.candidate || !totals->official->candidate ||
                                       totals->official->candidate->mean_ap != .25))
      throw std::runtime_error("The second model summary or official mAP was lost.");
    if (counts.contains("camera")) {
      report["frames"]["scan"].erase("camera");
      { std::ofstream stream(path); stream << report; }
      bool rejected = false;
      try { ReadFusionReport(path); } catch (const std::runtime_error&) { rejected = true; }
      if (!rejected) throw std::runtime_error("A camera summary without frame predictions was accepted.");
    }
  }
}
}

int main()
{
  using namespace perception;
  try {
    CheckReportModes();
    FusionResults results;
    results.lidar.emplace();
    results.fusion.emplace();
    const auto pedestrian = Label("pedestrian-label", "pedestrian");
    const auto cyclist = Label("cyclist-label", "bicycle");
    const auto newly_missed = Label("newly-missed-pedestrian", "pedestrian");
    results.lidar->missed = {pedestrian, cyclist};
    results.fusion->missed = {cyclist, newly_missed};
    results.lidar->boxes = {{Label("predicted-pedestrian", "pedestrian"), .7, true},
                            {Label("matched-pedestrian", "pedestrian"), .9, false},
                            {Label("predicted-car", "car"), .8, true}};
    results.fusion->boxes = {{Label("fusion-pedestrian", "pedestrian"), .6, true}};

    FusionIssueFilter filter{FusionIssueKind::Missed, FusionDetector::Lidar, {}, "pedestrian"};
    const auto misses = FindFusionIssues(results, filter);
    if (OnlyIssue(misses, "pedestrian-label").score) throw std::runtime_error("A dataset label gained a detector score.");

    filter.kind = FusionIssueKind::FalsePositive;
    const auto false_positives = FindFusionIssues(results, filter);
    if (OnlyIssue(false_positives, "predicted-pedestrian").score != .7)
      throw std::runtime_error("The detector score was not preserved.");
    filter.detector = FusionDetector::Fusion;
    OnlyIssue(FindFusionIssues(results, filter), "fusion-pedestrian");

    filter.kind = FusionIssueKind::Recovered;
    filter.class_name.clear();
    OnlyIssue(FindFusionIssues(results, filter), "pedestrian-label");
    filter.kind = FusionIssueKind::NewlyMissed;
    OnlyIssue(FindFusionIssues(results, filter), "newly-missed-pedestrian");
    results.fusion.reset();
    if (!FindFusionIssues(results, filter).empty()) throw std::runtime_error("A paired issue needs both detector outputs.");
  } catch (const std::exception& problem) {
    std::cerr << problem.what() << '\n';
    return 1;
  }
}
