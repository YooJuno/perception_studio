#include "failure_review.hpp"
#include "content_digest.hpp"
#include "camera_yaw_fault.hpp"

#include <lidar_viewer/settings_io.hpp>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iterator>
#include <map>
#include <set>
#include <stdexcept>
#include <tuple>

namespace perception {
namespace {
namespace fs = std::filesystem;
using Json = nlohmann::json;

struct ReportPath {
  fs::path path;
  fs::file_time_type modified;
};

std::vector<fs::path> Directories(const fs::path& root)
{
  std::error_code error;
  if (!fs::is_directory(root, error)) return {};
  std::vector<fs::path> result;
  for (const auto& entry : fs::directory_iterator(root)) {
    if (fs::is_directory(entry.symlink_status()) && entry.path().filename().u8string().front() != '.')
      result.push_back(entry.path());
  }
  return result;
}

std::vector<ReportPath> FindReports(const fs::path& root)
{
  std::vector<ReportPath> paths;
  const auto add = [&](const fs::path& result) {
    const auto report = result / "summary.json";
    std::error_code error;
    if (!fs::is_regular_file(report, error)) return;
    const auto modified = fs::last_write_time(report, error);
    if (!error) paths.push_back({report, modified});
  };
  for (const auto& folder : Directories(root)) {
    if (folder.filename() == "queues") {
      for (const auto& queue : Directories(folder))
        for (const auto& key : Directories(queue / "artifacts"))
          for (const auto& version : Directories(key)) add(version / "result");
    } else {
      for (const auto& run : Directories(folder)) add(run / "result");
    }
  }
  for (const auto& run : Directories(root.parent_path() / "sensor-fault-ab")) add(run / "result");
  std::sort(paths.begin(), paths.end(), [](const auto& a, const auto& b) {
    return std::tie(a.modified, a.path) > std::tie(b.modified, b.path);
  });
  return paths;
}

std::string ReadReport(const fs::path& path, std::uintmax_t limit = 8 * 1024 * 1024)
{
  if (fs::file_size(path) > limit) throw std::runtime_error("Review input is too large.");
  std::ifstream file(path, std::ios::binary);
  if (!file) throw std::runtime_error("Cannot open the review report.");
  return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}

std::size_t Count(const Json& value)
{
  if (!value.is_number_unsigned()) throw std::runtime_error("Expected a nonnegative detection count.");
  return value.get<std::size_t>();
}

const char* KindKey(FailureKind kind)
{
  switch (kind) {
    case FailureKind::Missed: return "missed";
    case FailureKind::FalsePositive: return "false_positive";
    case FailureKind::IdSwitch: return "id_switch";
    case FailureKind::TrackGap: return "track_gap";
  }
  throw std::invalid_argument("Unknown failure kind.");
}

const char* StatusKey(FailureStatus status)
{
  switch (status) {
    case FailureStatus::Pending: return "pending";
    case FailureStatus::NeedsCorrection: return "needs_correction";
    case FailureStatus::Reviewed: return "reviewed";
  }
  throw std::invalid_argument("Unknown review status.");
}

fs::path StatusPath(const fs::path& directory, const FailureCase& item)
{
  if (directory.empty() || item.id.size() != 64 || item.id.find_first_not_of("0123456789abcdef") != std::string::npos)
    throw std::runtime_error("Invalid failure review location.");
  return directory / (item.id + ".json");
}

using FrameIndices = std::map<std::string, std::size_t>;

std::vector<FailureCase> ReadSensorFaultCases(const Json& report, const std::string& revision, const fs::path& run,
    const std::shared_ptr<const PreparedSession>& session, const FrameIndices& frames)
{
  const auto first = Count(report.at("first_frame"));
  const auto length = Count(report.at("frame_count"));
  const auto yaw = report.at("yaw_deg").get<double>();
  const auto camera = report.at("camera").get<std::string>();
  const auto model = report.at("model").get<std::string>();
  if (!first || first > frames.size() || !length || length > frames.size() - first + 1 ||
      camera.empty() || !std::isfinite(yaw) || yaw == 0 || std::abs(yaw) > 15. || model.empty())
    throw std::runtime_error("Invalid sensor fault comparison settings.");
  const auto pipeline = report.value("pipeline", "");
  const bool legacy_tracked = pipeline == "adaptive" || pipeline == "paired";
  const bool tracked = legacy_tracked || pipeline == "driving_masks";
  const auto delay = legacy_tracked ? Count(report.at("delay_ms")) : 0;
  if ((!pipeline.empty() && !tracked) || (legacy_tracked && (delay == 0 || delay > 2000)))
    throw std::runtime_error("Invalid 3D replay configuration.");
  const auto& rows = report.at("cases");
  if (!rows.is_array()) throw std::runtime_error("Sensor fault cases must be a list.");
  std::vector<FailureCase> cases;
  std::set<std::tuple<std::size_t, std::string, FailureKind>> seen;
  for (const auto& row : rows) {
    const auto frame = frames.at(row.at("frame").get<std::string>());
    const auto& capture = session->frames.at(frame);
    const auto mode = row.at("mode").get<std::string>();
    const auto kind = row.at("kind").get<std::string>();
    const auto counts = ReadSensorFaultCounts(row, pipeline == "driving_masks");
    const auto& timestamp = row.at("timestamp_ns");
    const bool optional_mode = pipeline == "adaptive" &&
        ((mode == "lidar_dropout" && report.value("lidar_dropout", false)) ||
         (mode == "ground_recovery" && report.value("ground_recovery", false)));
    const bool known_mode = mode == "dropout" || mode == "yaw" || optional_mode ||
        (legacy_tracked && (mode == "normal" || mode == "delay"));
    if (!known_mode ||
        !capture.timestamp_ns || !timestamp.is_number_integer() ||
        timestamp.get<std::int64_t>() != *capture.timestamp_ns)
      throw std::runtime_error("Invalid sensor fault case.");
    FailureKind issue;
    if (kind == "missed") issue = FailureKind::Missed;
    else if (kind == "id_switch") issue = FailureKind::IdSwitch;
    else if (tracked && kind == "false_positive") issue = FailureKind::FalsePositive;
    else if (tracked && kind == "track_gap") issue = FailureKind::TrackGap;
    else throw std::runtime_error("Invalid replay metric.");
    if (!seen.emplace(frame, mode, issue).second) throw std::runtime_error("Repeated sensor fault case.");
    std::optional<std::size_t> previous;
    SensorFaultComparison comparison{mode, camera, counts.normal, counts.fault, first, length, yaw, delay, tracked};
    comparison.resolved = counts.resolved;
    if (issue == FailureKind::Missed)
      comparison.missed_objects.assign(counts.new_ids.begin(), counts.new_ids.end());
    if (issue == FailureKind::FalsePositive && counts.resolved)
      comparison.false_detections.assign(counts.new_ids.begin(), counts.new_ids.end());
    if (const auto detections = row.find("added_false_detections"); detections != row.end()) {
      if (mode != "ground_recovery" || issue != FailureKind::FalsePositive || !detections->is_array() ||
          detections->empty() || detections->size() > counts.fault)
        throw std::runtime_error("Invalid added false detections.");
      std::set<std::string> ids;
      for (const auto& value : *detections) {
        auto id = value.get<std::string>();
        if (id.size() <= 7 || id.size() > 32 || id.rfind("ground-", 0) != 0 ||
            id.find_first_not_of("0123456789", 7) != std::string::npos || !ids.insert(id).second)
          throw std::runtime_error("Invalid ground recovery detection ID.");
        comparison.added_false_detections.push_back(std::move(id));
      }
    }
    if (const auto detections = row.find("false_detection_ids"); detections != row.end()) {
      if (issue != FailureKind::FalsePositive || !detections->is_array() || detections->size() != counts.fault ||
          !comparison.added_false_detections.empty() || !comparison.false_detections.empty())
        throw std::runtime_error("Invalid false detection references.");
      std::set<std::string> ids;
      for (const auto& value : *detections) {
        auto id = value.get<std::string>();
        if (id.empty() || !ids.insert(id).second) throw std::runtime_error("Invalid false detection ID.");
        comparison.false_detections.push_back(std::move(id));
      }
    }
    if (mode == "yaw")
      comparison.yaw_excluded = CameraYawFault::Excluded(pipeline, yaw, report.value("angle_limit_deg", 1.));
    if (issue == FailureKind::IdSwitch || issue == FailureKind::TrackGap) {
      const auto& earlier = row.at("previous_frames");
      if (!earlier.is_object() || earlier.empty()) throw std::runtime_error("Missing prior track observations.");
      if (counts.resolved && earlier.size() != counts.introduced)
        throw std::runtime_error("Expected a prior observation for every new track regression.");
      const auto details = row.find("track_transitions");
      if (details != row.end() && (!tracked || !details->is_object() || details->size() != earlier.size() ||
                                   earlier.size() > counts.fault || earlier.size() < counts.introduced))
        throw std::runtime_error("Mismatched track transitions.");
      for (const auto& [object, entry] : earlier.items()) {
        if (counts.resolved && counts.new_ids.count(object) == 0)
          throw std::runtime_error("A prior track observation belongs to a different object.");
        const auto index = frames.at(entry.get<std::string>());
        if (index >= frame) throw std::runtime_error("Sensor fault tracking frames are out of order.");
        if (!previous || index > *previous) previous = index;
        if (details == row.end()) continue;  // Older reports only store frame references.
        const auto& detail = details->at(object);
        TrackTransition transition{detail.at("category").get<std::string>(),
                                   detail.at("previous_id").get<std::string>(),
                                   detail.at("current_id").get<std::string>(), index,
                                   detail.at("previous_still_visible").get<bool>()};
        if (object.empty() || (transition.category != "car" && transition.category != "person") ||
            transition.previous_id.empty() || transition.current_id.empty() ||
            (issue == FailureKind::IdSwitch && transition.previous_id == transition.current_id))
          throw std::runtime_error("Invalid track transition.");
        if (const auto other = detail.find("previous_other_target"); other != detail.end()) {
          transition.previous_other_target = other->get<std::string>();
          if (transition.previous_other_target.empty() || transition.previous_other_target == object ||
              !transition.previous_still_visible || transition.previous_id == transition.current_id)
            throw std::runtime_error("Invalid previous track assignment.");
        }
        comparison.transitions.push_back(std::move(transition));
      }
    }
    const auto id = ContentSha256(Json::array({run.u8string(), revision, row}).dump());
    cases.push_back({id, session, run, model, issue, frame, counts.introduced, previous, {}, {}, {},
                     std::move(comparison)});
  }
  return cases;
}
}

SensorFaultCounts ReadSensorFaultCounts(const nlohmann::json& row, bool match_false_detections)
{
  SensorFaultCounts counts{Count(row.at("normal")), Count(row.at("fault")), 0, {}, {}};
  if (!row.contains("introduced") && !row.contains("resolved")) {
    if (counts.fault <= counts.normal) throw std::runtime_error("Expected an increase in the saved metric.");
    counts.introduced = counts.fault - counts.normal;
    return counts;
  }
  counts.introduced = Count(row.at("introduced"));
  counts.resolved = Count(row.at("resolved"));
  if (!counts.introduced || counts.introduced > counts.fault || *counts.resolved > counts.normal ||
      counts.fault - counts.introduced != counts.normal - *counts.resolved ||
      (!match_false_detections && row.at("kind") == "false_positive"))
    throw std::runtime_error("Invalid object-level regression counts.");
  const auto& ids = row.at("new_ids");
  if (!ids.is_array() || ids.size() != counts.introduced)
    throw std::runtime_error("Missing object IDs for a regression.");
  for (const auto& entry : ids) {
    const auto& id = entry.get_ref<const std::string&>();
    if (id.empty() || !counts.new_ids.insert(id).second)
      throw std::runtime_error("Invalid object ID in a regression.");
  }
  return counts;
}

const char* FailureKindLabel(FailureKind kind)
{
  switch (kind) {
    case FailureKind::Missed: return "Missed detections";
    case FailureKind::FalsePositive: return "False positives";
    case FailureKind::IdSwitch: return "ID switch";
    case FailureKind::TrackGap: return "Track gap";
  }
  throw std::invalid_argument("Unknown failure kind.");
}

Json ReadSavedComparison(const SavedComparison& comparison)
{
  if (!comparison.session || !comparison.has_alignment)
    throw std::runtime_error("Camera alignment is unavailable for this comparison.");
  const auto bytes = ReadReport(comparison.report);
  if (ContentSha256(bytes) != comparison.report_sha256)
    throw std::runtime_error("The comparison changed. Refresh the saved results.");
  auto result = Json::parse(bytes);
  if (ContentSha256(ReadReport(comparison.session->manifest, 128 * 1024 * 1024)) != result.at("prepared_sha256"))
    throw std::runtime_error("The sensor fault recording changed.");
  return result;
}

FailureQueue ReadFailureQueue(const fs::path& cache)
{
  FailureQueue queue;
  std::map<fs::path, std::shared_ptr<const PreparedSession>> sessions;
  std::map<fs::path, std::string> manifest_digests;
  std::set<std::pair<fs::path, std::string>> scenes;
  std::set<std::pair<fs::path, std::string>> detector_scenes;
  std::set<std::tuple<fs::path, std::string, bool>> compared_scenes;
  for (const auto& file : FindReports(cache)) {
    try {
      const auto bytes = ReadReport(file.path);
      const auto report = Json::parse(bytes);
      const auto type = report.value("type", "");
      const bool driving_fault = type == "DrivingSensorFaultAB";
      const bool sensor_fault = type == "NuScenesSensorFaultAB" || driving_fault;
      if (!sensor_fault && type != "NuScenesSceneDetection") continue;
      if (report.at("version") != 1) throw std::runtime_error("Unsupported review report version.");
      if (driving_fault && report.at("pipeline") != "driving_masks")
        throw std::runtime_error("Unsupported Scene fault comparison pipeline.");
      const auto manifest = fs::canonical(fs::u8path(report.at("manifest").get<std::string>()));
      const auto scene = report.at("scene").get<std::string>();
      const auto dataset = driving_fault ? report.at("dataset").get<std::string>() : "nuscenes";
      const auto source = std::make_pair(manifest, scene);
      if (!sensor_fault && detector_scenes.count(source)) continue;

      auto& session = sessions[manifest];
      if (!session) session = std::make_shared<PreparedSession>(ReadPreparedSession(manifest));
      FrameIndices frames;
      for (std::size_t frame = 0; frame < session->frames.size(); ++frame) {
        const auto& value = session->frames[frame];
        if (value.scene == scene && value.dataset == dataset) frames.emplace(value.token, frame);
      }
      const auto expected = Count(sensor_fault ? report.at("frames") : report.at("labels").at("frames"));
      if (frames.empty() || frames.size() != expected)
        throw std::runtime_error("Review result does not match the recording.");

      const auto run = file.path.parent_path();
      if (sensor_fault) {
        auto& digest = manifest_digests[manifest];
        if (digest.empty()) digest = ContentSha256(ReadReport(manifest, 128 * 1024 * 1024));
        if (report.at("prepared_sha256") != digest) throw std::runtime_error("The sensor fault recording changed.");
        auto revision = ContentSha256(bytes);
        auto cases = ReadSensorFaultCases(report, revision, run, session, frames);
        const auto totals = report.find("totals");
        const auto has_trace = [&](const char* name) {
          if (totals == report.end()) return false;
          const auto mode = totals->find(name);
          if (mode == totals->end()) return false;
          const auto trace = mode->find("alignment");
          return trace != mode->end() && trace->is_array() && trace->size() == expected;
        };
        SavedComparison comparison{file.path, scene, report.value("pipeline", ""),
            report.value("tracker_preset", ""), report.at("camera").get<std::string>(),
            Count(report.at("first_frame")), Count(report.at("frame_count")), cases.size(), false,
            report.value("frustum_recovery", false), report.value("sparse_recovery", false),
            report.value("previous_sweep", false), has_trace("normal") && has_trace("yaw"), session, std::move(revision)};
        // Reports arrive newest first. A clean run with no cases also supersedes
        // the preceding run, without discarding any prior decisions.
        comparison.latest = compared_scenes.emplace(manifest, scene, comparison.pipeline == "driving_masks").second;
        for (auto& item : cases) item.sensor_fault->comparison_index = queue.comparisons.size();
        queue.comparisons.push_back(std::move(comparison));
        queue.cases.insert(queue.cases.end(), std::make_move_iterator(cases.begin()), std::make_move_iterator(cases.end()));
        scenes.insert(source);
        continue;
      }
      const auto model = report.at("model").get<std::string>();
      const auto revision = ContentSha256(bytes);
      std::vector<FailureCase> cases;
      std::set<std::string> ids;
      const auto add = [&](FailureKind kind, const Json& row, std::size_t count,
                           std::optional<std::size_t> previous = {}) {
        if (count == 0) return;
        const auto token = row.at("frame").get<std::string>();
        const auto frame = frames.at(token);
        const auto id = ContentSha256(Json::array({run.u8string(), revision, KindKey(kind), row}).dump());
        if (!ids.insert(id).second) return;
        cases.push_back({id, session, run, model, kind, frame, count, previous,
                         row.value("class", ""), row.value("previous_id", ""), row.value("id", "")});
      };
      const auto& detections = report.at("cases");
      if (!detections.is_array()) throw std::runtime_error("Detection cases must be a list.");
      for (const auto& row : detections) {
        add(FailureKind::Missed, row, Count(row.at("missed")));
        add(FailureKind::FalsePositive, row, Count(row.at("false_positives")));
      }

      const auto tracking = run / "track-review" / "review.json";
      if (report.at("sweeps").get<bool>() && fs::is_regular_file(tracking)) {
        const auto detection_count = cases.size();
        try {
          const auto review = Json::parse(ReadReport(tracking));
          const auto& events = review.at("cases");
          if (review.at("type") != "NuScenesTrackReview" || review.at("scene") != scene || !events.is_array() ||
              !fs::equivalent(manifest, fs::u8path(review.at("manifest").get<std::string>())))
            throw std::runtime_error("Track review belongs to a different scene or recording.");
          for (const auto& event : events) {
            const bool changed = event.at("switch").get<bool>();
            const bool gap = event.at("reacquired").get<bool>();
            if (!changed && !gap) continue;
            const auto previous = frames.at(event.at("previous_frame").get<std::string>());
            if (previous >= frames.at(event.at("frame").get<std::string>()))
              throw std::runtime_error("Track review frames are out of order.");
            add(changed ? FailureKind::IdSwitch : FailureKind::TrackGap, event, 1, previous);
          }
        } catch (const std::exception&) {
          cases.resize(detection_count);
          ++queue.skipped_reports;
        }
      }
      scenes.insert(source);
      detector_scenes.insert(source);
      queue.cases.insert(queue.cases.end(), std::make_move_iterator(cases.begin()), std::make_move_iterator(cases.end()));
    } catch (const std::exception&) {
      ++queue.skipped_reports;
    }
  }
  queue.scenes = scenes.size();
  std::stable_sort(queue.cases.begin(), queue.cases.end(), [](const auto& a, const auto& b) {
    return a.kind == b.kind ? a.count > b.count : a.kind < b.kind;
  });
  return queue;
}

FailureStatus ReadFailureStatus(const fs::path& directory, const FailureCase& item)
{
  const auto path = StatusPath(directory, item);
  if (!fs::exists(path)) return FailureStatus::Pending;
  const auto state = Json::parse(ReadReport(path));
  if (state.at("type") == "PerceptionFailureReview" && state.at("version") == 1 && state.at("id") == item.id) {
    for (const auto status : {FailureStatus::Pending, FailureStatus::NeedsCorrection, FailureStatus::Reviewed})
      if (state.at("status") == StatusKey(status)) return status;
  }
  throw std::runtime_error("The saved failure review is invalid.");
}

void SaveFailureStatus(const fs::path& directory, const FailureCase& item, FailureStatus status)
{
  const auto path = StatusPath(directory, item);
  const auto& frame = item.session->frames.at(item.frame);
  const Json document{{"type", "PerceptionFailureReview"}, {"version", 1}, {"id", item.id},
    {"status", StatusKey(status)}, {"kind", KindKey(item.kind)}, {"manifest", item.session->manifest.u8string()},
    {"run", item.run.u8string()}, {"scene", frame.scene}, {"frame", frame.token}};
  fs::create_directories(directory);
  lidar_viewer::settings::AtomicWriteText(path, document.dump(2) + "\n");
}
}
