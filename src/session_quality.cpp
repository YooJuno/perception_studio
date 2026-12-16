#include "perception/session_quality.hpp"

#include <lidar_viewer/platform.hpp>
#include <lidar_viewer/settings_io.hpp>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <utility>

namespace perception {
namespace {
using Json = nlohmann::json;

struct TimingSamples {
  std::vector<std::pair<double,std::optional<std::size_t>>> magnitudes;

  SessionTimingQuality Summarize(double max_skew_ms)
  {
    SessionTimingQuality result;
    result.paired = magnitudes.size();
    if (magnitudes.empty()) return result;
    std::sort(magnitudes.begin(), magnitudes.end());
    const auto over = std::upper_bound(magnitudes.begin(),magnitudes.end(),max_skew_ms,
      [](double limit, const auto& sample) { return limit < sample.first; });
    result.above_limit = static_cast<std::size_t>(magnitudes.end() - over);
    const double rank = .95 * static_cast<double>(magnitudes.size() - 1);
    const auto low = static_cast<std::size_t>(rank);
    const auto high = std::min(low + 1, magnitudes.size() - 1);
    result.p95_ms = magnitudes[low].first + (rank - low) * (magnitudes[high].first - magnitudes[low].first);
    result.maximum_ms = magnitudes.back().first;
    result.maximum_overlay_frame = magnitudes.back().second;
    return result;
  }
};

using SceneFrames = std::vector<std::size_t>;
using TimingByCamera = std::map<std::string, TimingSamples>;
using ScanIntervals = std::vector<std::pair<std::size_t, double>>;

bool IsRegularFile(const std::filesystem::path& path)
{
  std::error_code error;
  return std::filesystem::is_regular_file(path, error);
}

double DifferenceMs(std::int64_t time, std::int64_t reference)
{
  return static_cast<double>(time - reference) / 1e6;
}

void ReportPair(const SessionFrame& frame, std::optional<std::int64_t> time, std::string_view clock,
                TimingSamples& samples, double max_skew_ms, SessionQualityIssue issue,
                std::vector<SessionQualityIssue>& issues)
{
  if (!time || clock.empty()) {
    issue.code = "missing_time";
    issue.detail = "Timestamp or clock missing";
  } else if (!frame.timestamp_ns || frame.timestamp_domain.empty()) {
    return; // The LiDAR issue already reports that the reference time is missing.
  } else if (clock != frame.timestamp_domain) {
    issue.code = "clock_mismatch";
    issue.detail = "Clock differs from LiDAR";
  } else {
    const double offset = DifferenceMs(*time, *frame.timestamp_ns);
    const double magnitude = std::abs(offset);
    samples.magnitudes.emplace_back(magnitude,issue.camera_overlay_available ? std::optional{issue.frame} : std::nullopt);
    if (magnitude <= max_skew_ms) return;
    issue.code = "time_offset";
    issue.detail = "Time offset above limit";
    issue.offset_ms = offset;
  }
  issues.push_back(std::move(issue));
}

void ReportScanGaps(const ScanIntervals& intervals, SessionSceneQuality& result)
{
  if (intervals.size() < 3) return;
  std::vector<double> lengths;
  lengths.reserve(intervals.size());
  for (const auto& interval : intervals) lengths.push_back(interval.second);
  const auto middle = lengths.begin() + lengths.size() / 2;
  std::nth_element(lengths.begin(), middle, lengths.end());
  double median = *middle;
  if (lengths.size() % 2 == 0) median = (median + *std::max_element(lengths.begin(), middle)) / 2.;
  result.typical_scan_interval_ms = median;
  for (const auto& [index, interval] : intervals) {
    if (interval <= 3. * median) continue;
    result.issues.push_back({index, QualitySensor::Lidar, {}, "scan_gap", "Scan gap > 3× median",
                             std::nullopt, interval});
  }
  std::stable_sort(result.issues.begin(), result.issues.end(),
                   [](const auto& a, const auto& b) { return a.frame < b.frame; });
}

SessionSceneQuality AnalyzeScene(const PreparedSession& session, const SceneFrames& indices, double max_skew_ms)
{
  SessionSceneQuality result;
  result.frames = indices.size();
  TimingByCamera cameras;
  TimingSamples ego;
  ScanIntervals intervals;
  for (const auto index : indices) {
    for (const auto& camera : session.frames[index].cameras) {
      if (!camera.channel.empty()) cameras.try_emplace(camera.channel);
    }
  }

  const SessionFrame* previous = nullptr;
  for (const auto index : indices) {
    const auto& frame = session.frames[index];
    const auto add = [&](QualitySensor sensor, std::string camera, std::string_view code, std::string_view detail) {
      result.issues.push_back({index, sensor, std::move(camera), code, detail, std::nullopt, std::nullopt});
    };

    const bool scan_available = IsRegularFile(frame.scan);
    if (!scan_available) add(QualitySensor::Lidar, {}, "missing_scan", "Scan file unavailable");
    if (!frame.timestamp_ns || frame.timestamp_domain.empty()) {
      add(QualitySensor::Lidar, {}, "missing_time", "Timestamp or clock missing");
    } else if (previous && previous->timestamp_ns && !previous->timestamp_domain.empty()) {
      if (frame.timestamp_domain != previous->timestamp_domain) {
        add(QualitySensor::Lidar, {}, "clock_change", "Clock changed within scene");
      } else if (*frame.timestamp_ns <= *previous->timestamp_ns) {
        add(QualitySensor::Lidar, {}, "scan_order", "Scan time does not increase");
      } else {
        const double gap = DifferenceMs(*frame.timestamp_ns, *previous->timestamp_ns);
        intervals.emplace_back(index, gap);
        result.maximum_scan_gap_ms = std::max(result.maximum_scan_gap_ms.value_or(0.), gap);
      }
    }
    previous = &frame;

    std::map<std::string_view, const SessionCamera*> available;
    for (const auto& camera : frame.cameras) {
      if (camera.channel.empty()) {
        add(QualitySensor::Camera, {}, "missing_channel", "Camera channel missing");
      } else if (!available.emplace(camera.channel, &camera).second) {
        add(QualitySensor::Camera, camera.channel, "duplicate_channel", "Camera channel repeated");
      }
    }
    if (cameras.empty() && frame.cameras.empty()) {
      add(QualitySensor::Camera, {}, "missing_camera", "No camera in frame");
    }
    for (auto& [channel, samples] : cameras) {
      const auto found = available.find(channel);
      if (found == available.end()) {
        add(QualitySensor::Camera, channel, "missing_camera", "Camera absent from frame");
        continue;
      }
      const auto& camera = *found->second;
      const bool image_available = IsRegularFile(camera.image);
      if (!image_available) add(QualitySensor::Camera, channel, "missing_image", "Image file unavailable");
      if (camera.calibration == MetadataState::Missing) {
        add(QualitySensor::Camera, channel, "missing_calibration", "Calibration missing");
      } else if (camera.calibration == MetadataState::Invalid) {
        add(QualitySensor::Camera, channel, "invalid_calibration", "Calibration invalid");
      }
      ReportPair(frame, camera.timestamp_ns, camera.timestamp_domain, samples, max_skew_ms,
                 {index, QualitySensor::Camera, channel, {}, {}, std::nullopt, std::nullopt,
                  scan_available && image_available && camera.geometry.has_value()}, result.issues);
    }

    if (frame.ego_pose == MetadataState::Missing) add(QualitySensor::Ego, {}, "missing_pose", "Ego pose missing");
    if (frame.ego_pose == MetadataState::Invalid) add(QualitySensor::Ego, {}, "invalid_pose", "Ego pose invalid");
    if (frame.lidar_pose == MetadataState::Missing) add(QualitySensor::Lidar, {}, "missing_pose", "LiDAR pose missing");
    if (frame.lidar_pose == MetadataState::Invalid) add(QualitySensor::Lidar, {}, "invalid_pose", "LiDAR pose invalid");
    if (frame.ego_timestamp_ns || frame.ego_pose == MetadataState::Available) {
      ReportPair(frame, frame.ego_timestamp_ns, frame.ego_timestamp_domain, ego, max_skew_ms,
                 {index, QualitySensor::Ego, {}, {}, {}, std::nullopt, std::nullopt}, result.issues);
    }
  }

  ReportScanGaps(intervals, result);
  std::optional<std::size_t> last_issue_frame;
  for (const auto& issue : result.issues) {
    result.affected_frames += last_issue_frame != issue.frame;
    last_issue_frame = issue.frame;
  }
  for (auto& [channel, samples] : cameras) result.cameras.emplace(channel, samples.Summarize(max_skew_ms));
  result.ego = ego.Summarize(max_skew_ms);
  return result;
}

Json TimingJson(const SessionTimingQuality& quality)
{
  Json result{{"paired", quality.paired}, {"above_limit", quality.above_limit}};
  if (quality.p95_ms) result["p95_ms"] = *quality.p95_ms;
  if (quality.maximum_ms) result["maximum_ms"] = *quality.maximum_ms;
  return result;
}

Json QualityJson(const PreparedSession& session, const SessionQuality& quality, double max_skew_ms)
{
  Json scenes = Json::object();
  for (const auto& [scene, report] : quality) {
    Json cameras = Json::object();
    for (const auto& [channel, timing] : report.cameras) cameras[channel] = TimingJson(timing);
    Json issues = Json::array();
    for (const auto& issue : report.issues) {
      const char* sensor = issue.sensor == QualitySensor::Camera ? "camera" :
                           issue.sensor == QualitySensor::Ego ? "ego" : "lidar";
      Json row{{"session_frame", issue.frame + 1}, {"frame_id", session.frames[issue.frame].token},
               {"sensor", sensor}, {"code", issue.code}, {"detail", issue.detail}};
      if (!issue.camera.empty()) row["camera_id"] = issue.camera;
      if (issue.offset_ms) row["offset_ms"] = *issue.offset_ms;
      if (issue.interval_ms) row["interval_ms"] = *issue.interval_ms;
      issues.push_back(std::move(row));
    }
    auto& output = scenes[scene];
    output = {{"frames", report.frames}, {"affected_frames", report.affected_frames},
              {"cameras", std::move(cameras)}, {"ego", TimingJson(report.ego)}, {"issues", std::move(issues)}};
    if (report.maximum_scan_gap_ms) output["maximum_scan_gap_ms"] = *report.maximum_scan_gap_ms;
    if (report.typical_scan_interval_ms) output["typical_scan_interval_ms"] = *report.typical_scan_interval_ms;
  }
  return {{"schema_version", 1}, {"manifest", session.manifest.u8string()},
          {"max_skew_ms", max_skew_ms}, {"scenes", std::move(scenes)}};
}
}

SessionQuality AnalyzeSessionQuality(const PreparedSession& session, double max_skew_ms)
{
  if (!std::isfinite(max_skew_ms) || max_skew_ms < 0.) {
    throw std::runtime_error("The maximum time offset must be finite and nonnegative");
  }
  std::map<std::string, SceneFrames> scenes;
  for (std::size_t index = 0; index < session.frames.size(); ++index) {
    scenes[session.frames[index].scene].push_back(index);
  }
  SessionQuality quality;
  for (const auto& [name, indices] : scenes) quality.emplace(name, AnalyzeScene(session, indices, max_skew_ms));
  return quality;
}

std::filesystem::path SaveSessionQualityReport(const std::filesystem::path& folder, const PreparedSession& session,
                                               const SessionQuality& quality, double max_skew_ms)
{
  const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
  const auto file = folder / ("session-quality-" + std::to_string(stamp) + "-" +
                             std::to_string(lidar_viewer::ProcessId()) + ".json");
  const auto document = QualityJson(session,quality,max_skew_ms);
  std::filesystem::create_directories(folder);
  lidar_viewer::settings::AtomicWriteText(file,document.dump(2) + "\n");
  return file;
}

int PrintSessionQuality(const std::vector<std::string>& args)
{
  if (args.size() != 3 && (args.size() != 5 || args[3] != "--max-skew-ms")) {
    throw std::runtime_error("Use --session-quality PATH [--max-skew-ms MS]");
  }
  double limit = DefaultSessionSkewMs;
  if (args.size() == 5) {
    std::size_t parsed{};
    try {
      limit = std::stod(args[4], &parsed);
    } catch (const std::exception&) {
      throw std::runtime_error("--max-skew-ms needs a finite nonnegative number");
    }
    if (parsed != args[4].size()) throw std::runtime_error("--max-skew-ms needs a finite nonnegative number");
  }
  const auto session = ReadPreparedSession(std::filesystem::u8path(args[2]));
  std::cout << QualityJson(session, AnalyzeSessionQuality(session, limit), limit).dump(2) << '\n';
  return 0;
}
}
