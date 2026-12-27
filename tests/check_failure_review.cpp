#include "failure_review.hpp"
#include "camera_yaw_fault.hpp"
#include "session_labels.hpp"
#include "content_digest.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace {
namespace fs = std::filesystem;
using Json = nlohmann::json;
using namespace perception;

void Require(bool condition, const char* message)
{
  if (!condition) throw std::runtime_error(message);
}

void Write(const fs::path& path, const std::string& contents)
{
  fs::create_directories(path.parent_path());
  std::ofstream file(path);
  file << contents;
  file.close();
  if (!file) throw std::runtime_error("Could not write failure review fixture.");
}

Json Frame(const char* scene, const char* token, int timestamp)
{
  return {{"scene", scene}, {"frame", token}, {"dataset", "nuscenes"}, {"lidar", "scan.bin"},
          {"timestamp_ns", timestamp}, {"timestamp_domain", "nuscenes_unix"}, {"cameras", Json::array()}};
}

void WriteRun(const fs::path& run, const fs::path& manifest, const char* scene, int frames,
              Json cases, bool sweeps)
{
  Write(run / "summary.json", Json{{"type", "NuScenesSceneDetection"}, {"version", 1},
    {"manifest", manifest.u8string()}, {"scene", scene}, {"model", "tiny"}, {"labels", {{"frames", frames}}},
    {"cases", std::move(cases)}, {"sweeps", sweeps}}.dump());
}

void CheckQueue(const fs::path& root)
{
  const auto cache = root / "detection-runs";
  const auto reviews = root / "failure-reviews";
  const auto manifest = root / "recording" / "frames.jsonl";
  Write(manifest, Frame("scene-0103", "old", 10).dump() + "\n" + Frame("scene-0103", "new", 20).dump() +
                  "\n" + Frame("scene-0916", "other", 30).dump() + "\n");
  const auto modern = cache / "queues" / "recording" / "artifacts" / "key" / "published" / "result";
  const auto previous = cache / "scene-0103" / "run1" / "result";
  const auto second = cache / "scene-0916" / "run1" / "result";
  WriteRun(previous, manifest, "scene-0103", 2, Json::array({{{"frame", "old"}, {"missed", 10}, {"false_positives", 0}}}), false);
  fs::last_write_time(previous / "summary.json", fs::file_time_type::clock::now() - std::chrono::hours(1));
  WriteRun(modern, manifest, "scene-0103", 2, Json::array({{{"frame", "new"}, {"missed", 4}, {"false_positives", 2}}}), true);
  WriteRun(second, manifest, "scene-0916", 1, Json::array({{{"frame", "other"}, {"missed", 1}, {"false_positives", 0}}}), true);

  const Json event{{"frame", "new"}, {"previous_frame", "old"}, {"class", "car"},
                   {"previous_id", "4"}, {"id", "8"}, {"switch", true}, {"reacquired", false}};
  auto gap = event;
  gap["switch"] = false;
  gap["reacquired"] = true;
  gap["id"] = "4";
  Write(modern / "track-review" / "review.json", Json{{"type", "NuScenesTrackReview"},
    {"scene", "scene-0103"}, {"manifest", manifest.u8string()}, {"cases", Json::array({event, gap, event})}}.dump());
  Write(second / "track-review" / "review.json", "{");
  Write(cache / "queues" / "recording" / "artifacts" / "key" / ".pending-work" / "result" / "summary.json", "{");

  const auto queue = ReadFailureQueue(cache);
  Require(queue.scenes == 2 && queue.cases.size() == 5 && queue.skipped_reports == 1,
          "Expected two scenes, one case per detection kind, two tracking events and one skipped tracking report.");
  Require(queue.cases.front().count == 4 && queue.cases.front().frame == 1 && queue.cases.front().run == modern,
          "Expected largest count first, using the latest result for the scene.");
  const auto find = [&](FailureKind kind) -> const FailureCase& {
    const auto found = std::find_if(queue.cases.begin(), queue.cases.end(),
                                    [&](const auto& item) { return item.kind == kind; });
    if (found == queue.cases.end()) throw std::runtime_error("Expected failure kind in review queue.");
    return *found;
  };
  const auto& changed = find(FailureKind::IdSwitch);
  const auto& missed = find(FailureKind::Missed);
  const auto& extra = find(FailureKind::FalsePositive);
  Require(changed.previous == 0 && changed.frame == 1 && changed.previous_id == "4" && changed.current_id == "8",
          "Expected a track switch linked to its two observations.");
  Require(find(FailureKind::TrackGap).current_id == "4", "Expected a same-ID reacquisition to remain a gap.");
  Require(ReadFailureStatus(reviews, missed) == FailureStatus::Pending, "New cases must be pending.");
  SaveFailureStatus(reviews, missed, FailureStatus::NeedsCorrection);
  SaveFailureStatus(reviews, extra, FailureStatus::Reviewed);
  const auto reloaded = ReadFailureQueue(cache);
  Require(reloaded.cases.front().id == missed.id &&
          ReadFailureStatus(reviews, reloaded.cases.front()) == FailureStatus::NeedsCorrection &&
          ReadFailureStatus(reviews, extra) == FailureStatus::Reviewed,
          "Decisions must persist independently after reopening the queue.");
  SaveFailureStatus(reviews, missed, FailureStatus::Pending);
  Require(ReadFailureStatus(reviews, missed) == FailureStatus::Pending &&
          ReadFailureStatus(reviews, extra) == FailureStatus::Reviewed, "Reset affected a different case.");
  WriteRun(modern, manifest, "scene-0103", 2, Json::array({{{"frame", "new"}, {"missed", 4}, {"false_positives", 3}}}), true);
  const auto rescored = ReadFailureQueue(cache);
  Require(rescored.cases.front().id != missed.id &&
          ReadFailureStatus(reviews, rescored.cases.front()) == FailureStatus::Pending,
          "An updated detector report inherited a decision made against the old report.");
}

void CheckCaseRevision(const fs::path& root)
{
  SessionFrame frame;
  frame.scene = "scene-0103";
  frame.token = "empty-frame";
  frame.dataset = "nuscenes";
  frame.timestamp_ns = 20;
  frame.timestamp_domain = "nuscenes_unix";
  const auto labels = root / "empty-labels";
  const auto directory = SessionLabelDirectory(frame, labels);
  const auto snapshot = Json{{"schema_version", 1}, {"type", "SceneSnapshot"}, {"scene_id", frame.token},
    {"timestamp_ns", 20}, {"timestamp_domain", frame.timestamp_domain}, {"frame_id", "lidar_flu"},
    {"units", "meters"}, {"source", "prediction"}, {"boxes", Json::array()}};
  Write(directory / "scene.json", snapshot.dump());
  auto review = LoadLabelReview(frame, labels);
  Require(review.boxes.empty(), "Expected a frame without detector boxes.");
  auto object = ReviewBox{"annotation-7", "car", {8., 0., 0.}, {4., 2., 2.}, {0., 0., 0., 1.}};
  const auto reference = AddLabelReviewBox(review, object, object.id);
  const auto manual = AddLabelReviewBox(review, object);
  Require(review.boxes[reference].state == ReviewBox::State::Pending &&
          review.boxes[reference].id != review.boxes[manual].id, "Expected unique pending additions.");
  review.boxes[reference].state = ReviewBox::State::Accepted;
  review.boxes[manual].state = ReviewBox::State::Rejected;
  const auto first = ExportLabelReview(review, "missing-case");
  Require(first.parent_path().filename() == "v1" && FindCaseLabelRevision(frame, labels, "missing-case") == 1,
          "Expected the first revision to identify the failure case.");
  const auto restored = LoadLabelReview(frame, labels);
  Require(restored.revision && restored.original == snapshot && restored.boxes.size() == 2 &&
          restored.boxes[reference].reference_id == "annotation-7" &&
          restored.boxes[reference].state == ReviewBox::State::Accepted &&
          restored.boxes[manual].state == ReviewBox::State::Rejected &&
          restored.revision->document.at("decisions").empty() &&
          restored.revision->document.at("accepted_boxes").size() == 1,
          "Expected restored edits to preserve source labels, reference and decision.");
  auto next = restored;
  next.boxes[reference].center[1] = 2.;
  ExportLabelReview(next, "different-case");
  Require(FindCaseLabelRevision(frame, labels, "missing-case") == 1 &&
          FindCaseLabelRevision(frame, labels, "different-case") == 2 &&
          !FindCaseLabelRevision(frame, labels, "untouched-case"),
          "Different cases on the same frame must keep their own revision links.");
}

void CheckCameraYawFault()
{
  CameraYawFault yaw{"CAM_FRONT", 10, 2, 10., false};
  Require(!yaw.Affects(8, "CAM_FRONT") && yaw.Affects(9, "CAM_FRONT") && yaw.Affects(10, "CAM_FRONT") &&
          !yaw.Affects(11, "CAM_FRONT") && !yaw.Affects(9, "CAM_BACK"), "Incorrect camera or yaw interval.");
  yaw.channel = "all";
  Require(yaw.Affects(9, "CAM_BACK"), "Expected all-camera fault.");
  const std::array<double,16> transform{1,0,0,2, 0,1,0,-1, 0,0,1,4, 0,0,0,1};
  const auto rotated = yaw.Transform(transform);
  Require(std::abs(rotated[2] - .17364817766693) < 1.e-10 && std::abs(rotated[8] + rotated[2]) < 1.e-10 &&
          std::abs(rotated[3] - 2.66420821669214) < 1.e-10 && rotated[7] == -1. && rotated[15] == 1.,
          "Positive yaw must rotate the camera frame and its translation together.");
  yaw.yaw_deg = -10.;
  const auto restored = yaw.Transform(rotated);
  for (std::size_t i = 0; i < restored.size(); ++i)
    Require(std::abs(restored[i] - transform[i]) < 1.e-10, "Negative yaw must invert the fault.");
  Require(CameraYawFault::Excluded("paired", .8, 1.) && !CameraYawFault::Excluded("adaptive", 1., 1.) &&
          CameraYawFault::Excluded("adaptive", -1.1, 1.) && !CameraYawFault::Excluded("", 2., 1.),
          "Yaw fallback must follow the replay pipeline and its saved tolerance.");
}

void CheckSensorFaultReports(const fs::path& root)
{
  const auto cache = root / "detection-runs";
  const auto manifest = root / "recording" / "frames.jsonl";
  const auto content = Frame("scene-0103", "old", 10).dump() + "\n" + Frame("scene-0103", "new", 20).dump() + "\n";
  Write(manifest, content);
  const auto report = root / "sensor-fault-ab" / "run1" / "result" / "summary.json";
  Json data{{"type", "NuScenesSensorFaultAB"}, {"version", 1}, {"manifest", manifest.u8string()},
    {"prepared_sha256", ContentSha256(content)}, {"scene", "scene-0103"}, {"frames", 2},
    {"camera", "CAM_FRONT"}, {"first_frame", 1}, {"frame_count", 1}, {"yaw_deg", 3.},
    {"model", "YOLOX-s + LiDAR depth + KF"}, {"cases", Json::array({
      {{"frame", "old"}, {"timestamp_ns", 10}, {"mode", "dropout"}, {"kind", "missed"}, {"normal", 1}, {"fault", 3}},
      {{"frame", "new"}, {"timestamp_ns", 20}, {"mode", "yaw"}, {"kind", "id_switch"}, {"normal", 0}, {"fault", 1},
       {"previous_frames", {{"car-1", "old"}}}}})}};
  Write(report, data.dump());
  const auto queue = ReadFailureQueue(cache);
  Require(queue.scenes == 1 && queue.cases.size() == 2, "Expected sensor fault rows in the same review queue.");
  Require(queue.cases[0].sensor_fault && queue.cases[0].sensor_fault->normal == 1 &&
          queue.cases[0].count == 2 && queue.cases[0].frame == 0 &&
          queue.cases[1].previous == 0 && queue.cases[1].frame == 1,
          "Expected metric deltas and the exact recorded frame for each case.");
  data["pipeline"] = "adaptive";
  data["delay_ms"] = 180;
  data["cases"][1]["track_transitions"] = {
    {"car-1", {{"category", "car"}, {"previous_id", "track-7"}, {"current_id", "track-12"},
                {"previous_still_visible", true}}}};
  data["cases"].push_back({{"frame", "new"}, {"timestamp_ns", 20}, {"mode", "delay"},
                           {"kind", "track_gap"}, {"normal", 0}, {"fault", 1}, {"previous_frames", {{"car-1", "old"}}}});
  data["cases"].push_back({{"frame", "old"}, {"timestamp_ns", 10}, {"mode", "normal"},
                           {"kind", "false_positive"}, {"normal", 0}, {"fault", 1}});
  Write(report, data.dump());
  const auto tracked = ReadFailureQueue(cache);
  Require(tracked.cases.size() == 4 && tracked.cases[3].previous == 0 &&
          tracked.cases[3].sensor_fault->delay_ms == 180 && tracked.cases[3].sensor_fault->tracked &&
          tracked.cases[3].kind == FailureKind::TrackGap && tracked.cases[1].kind == FailureKind::FalsePositive,
          "Expected delayed recovery and LiDAR baseline comparisons.");
  Require(tracked.cases[2].sensor_fault->yaw_excluded && !queue.cases[1].sensor_fault->yaw_excluded,
          "Only the adaptive replay excluded this camera.");
  const auto& changes = tracked.cases[2].sensor_fault->transitions;
  Require(changes.size() == 1 && changes[0].previous_frame == 0 && changes[0].previous_id == "track-7" &&
          changes[0].current_id == "track-12" && changes[0].previous_still_visible &&
          changes[0].previous_other_target.empty(),
          "Expected the selected object's earlier and current track numbers.");
  const auto newer = root / "sensor-fault-ab" / "run2" / "result" / "summary.json";
  auto clean = data;
  clean["cases"] = Json::array();
  clean["tracker_preset"] = "mini";
  clean["frustum_recovery"] = clean["sparse_recovery"] = true;
  const auto trace = Json::array({{{"review", false}}, {{"review", true}}});
  clean["totals"]["normal"]["alignment"] = trace;
  clean["totals"]["yaw"]["alignment"] = trace;
  Write(newer, clean.dump());
  fs::last_write_time(newer, fs::last_write_time(report) + std::chrono::seconds(5));
  const auto history = ReadFailureQueue(cache);
  Require(history.comparisons.size() == 2 && history.comparisons.front().latest &&
          !history.comparisons.back().latest && history.comparisons.front().cases == 0 &&
          history.comparisons.front().tracker == "mini" && history.comparisons.front().sparse &&
          history.cases.size() == tracked.cases.size() && history.cases[0].sensor_fault->comparison_index == 1 &&
          history.cases[0].id == tracked.cases[0].id,
          "A clean comparison must remain selectable without reviving old cases or resetting their identity.");
  Require(history.comparisons.front().has_alignment && !history.comparisons.back().has_alignment &&
          ReadSavedComparison(history.comparisons.front()) == clean,
          "Expected the selected comparison to reopen without requiring a failure case.");
  Write(newer, data.dump());
  bool changed_rejected = false;
  try { ReadSavedComparison(history.comparisons.front()); }
  catch (const std::runtime_error&) { changed_rejected = true; }
  Require(changed_rejected, "Reopened an overwritten comparison from an outdated selection.");
  fs::remove(newer);
  auto replacements = data;
  replacements["cases"][0].update(Json{{"normal", 2}, {"fault", 1}, {"introduced", 1}, {"resolved", 2},
                                        {"new_ids", Json::array({"object-9"})}});
  replacements["cases"][1].update(Json{{"normal", 1}, {"fault", 1}, {"introduced", 1}, {"resolved", 1},
                                        {"new_ids", Json::array({"car-1"})}});
  replacements["cases"][1]["track_transitions"]["car-1"]["previous_other_target"] = "car-2";
  Write(report, replacements.dump());
  const auto object_review = ReadFailureQueue(cache);
  Require(object_review.cases.size() == 4 &&
          object_review.cases[0].count == 1 && object_review.cases[0].sensor_fault->resolved == 2 &&
          object_review.cases[0].sensor_fault->missed_objects == std::vector<std::string>{"object-9"} &&
          object_review.cases[2].previous == 0 && object_review.cases[2].sensor_fault->resolved == 1 &&
          object_review.cases[2].sensor_fault->transitions.front().previous_other_target == "car-2",
          "New regressions must be reviewable even when other objects cancel the total increase.");
  auto incorrect_count = replacements;
  incorrect_count["cases"][0]["resolved"] = 1;
  Write(report, incorrect_count.dump());
  Require(ReadFailureQueue(cache).skipped_reports == 1, "Accepted inconsistent object-level counts.");
  incorrect_count = replacements;
  incorrect_count["cases"][1]["new_ids"] = Json::array({"different-object"});
  Write(report, incorrect_count.dump());
  Require(ReadFailureQueue(cache).skipped_reports == 1, "Accepted a transition for an unrelated object.");
  auto incorrect_owner = replacements;
  incorrect_owner["cases"][1]["track_transitions"]["car-1"]["previous_other_target"] = "car-1";
  Write(report, incorrect_owner.dump());
  Require(ReadFailureQueue(cache).skipped_reports == 1, "Accepted an ID as reused by the same reference.");
  auto invalid = data;
  invalid["cases"][1]["track_transitions"]["car-1"]["current_id"] = "track-7";
  Write(report, invalid.dump());
  Require(ReadFailureQueue(cache).skipped_reports == 1, "Accepted identical IDs for an ID switch.");
  auto lidar_dropout = data;
  lidar_dropout["lidar_dropout"] = true;
  lidar_dropout["cases"] = Json::array({
      {{"frame", "old"}, {"timestamp_ns", 10}, {"mode", "lidar_dropout"}, {"kind", "missed"}, {"normal", 0}, {"fault", 1}}});
  Write(report, lidar_dropout.dump());
  const auto loss = ReadFailureQueue(cache);
  Require(loss.cases.size() == 1 && loss.cases[0].sensor_fault && loss.cases[0].sensor_fault->mode == "lidar_dropout",
          "Expected native LiDAR dropout cases in Failure Review.");
  lidar_dropout["lidar_dropout"] = false;
  Write(report, lidar_dropout.dump());
  Require(ReadFailureQueue(cache).skipped_reports == 1, "Accepted LiDAR dropout when the run did not request it.");
  auto ground = lidar_dropout;
  ground["cases"][0]["mode"] = "ground_recovery";
  ground["cases"][0]["kind"] = "false_positive";
  ground["cases"][0]["added_false_detections"] = {"ground-4"};
  ground["ground_recovery"] = true;
  Write(report, ground.dump());
  const auto recovery = ReadFailureQueue(cache);
  Require(recovery.cases.size() == 1 && recovery.cases[0].sensor_fault &&
          recovery.cases[0].sensor_fault->mode == "ground_recovery",
          "Expected ground recovery cases in Failure Review.");
  Require(recovery.cases[0].sensor_fault->added_false_detections == std::vector<std::string>{"ground-4"},
          "Expected the ID of the additional false detection.");
  ground["cases"][0]["added_false_detections"] = {"track-4"};
  Write(report, ground.dump());
  Require(ReadFailureQueue(cache).skipped_reports == 1, "Accepted a track ID as a ground recovery detection.");
  ground["cases"][0]["added_false_detections"] = {"ground-4"};
  ground["ground_recovery"] = false;
  Write(report, ground.dump());
  Require(ReadFailureQueue(cache).skipped_reports == 1, "Accepted ground recovery when the run did not request it.");
  auto false_detections = data;
  false_detections["cases"][3]["false_detection_ids"] = {"lidar-5"};
  Write(report, false_detections.dump());
  const auto found = ReadFailureQueue(cache);
  Require(found.cases.size() == 4 &&
          found.cases[1].sensor_fault->false_detections == std::vector<std::string>{"lidar-5"},
          "Expected B detection references in a fusion false-positive case.");
  false_detections["cases"][3]["false_detection_ids"].push_back("lidar-6");
  Write(report, false_detections.dump());
  Require(ReadFailureQueue(cache).skipped_reports == 1, "Accepted false detection IDs that do not match the result count.");
  auto driving_fault = data;
  driving_fault["type"] = "DrivingSensorFaultAB";
  driving_fault["pipeline"] = "driving_masks";
  driving_fault["dataset"] = "nuscenes";
  driving_fault.erase("delay_ms");
  driving_fault["cases"] = Json::array({
      {{"frame", "old"}, {"timestamp_ns", 10}, {"mode", "yaw"}, {"kind", "false_positive"},
       {"normal", 0}, {"fault", 1}, {"false_detection_ids", {"15"}}}});
  Write(report, driving_fault.dump());
  const auto driving = ReadFailureQueue(cache);
  Require(driving.cases.size() == 1 && driving.comparisons[0].pipeline == "driving_masks" &&
          driving.cases[0].sensor_fault && !driving.cases[0].sensor_fault->yaw_excluded,
          "Expected causal Scene fault findings with the yaw-perturbed camera retained.");
  driving_fault["cases"][0].erase("false_detection_ids");
  driving_fault["cases"][0].update(Json{{"normal", 2}, {"fault", 2}, {"introduced", 1}, {"resolved", 1},
                                       {"new_ids", Json::array({"16"})}});
  Write(report, driving_fault.dump());
  const auto changed_detections = ReadFailureQueue(cache);
  Require(changed_detections.cases.size() == 1 && changed_detections.cases[0].count == 1 &&
          changed_detections.cases[0].sensor_fault->resolved == 1 &&
          changed_detections.cases[0].sensor_fault->false_detections == std::vector<std::string>{"16"},
          "Expected the new detection to open even when the number of false positives stays the same.");
  Write(report, data.dump());
  Write(manifest, content + "\n");
  const auto stale = ReadFailureQueue(cache);
  Require(stale.cases.empty() && stale.skipped_reports == 1, "Changed recording left an openable stale comparison.");
}
}

int main() try
{
  const auto root = fs::temp_directory_path() /
    ("perception-failures-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
  struct Cleanup {
    fs::path path;
    ~Cleanup() { std::error_code error; fs::remove_all(path, error); }
  } cleanup{root};
  Require(fs::create_directory(root), "Could not reserve an isolated test directory.");
  CheckCameraYawFault();
  CheckQueue(root);
  CheckCaseRevision(root);
  CheckSensorFaultReports(root / "faults");
  return 0;
} catch (const std::exception& problem) {
  std::cerr << problem.what() << '\n';
  return 1;
}
