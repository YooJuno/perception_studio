#include "fusion_results.hpp"
#include "session_detector_models.hpp"

#include <Eigen/Geometry>

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace perception {
struct FusionReport {
  nlohmann::json data;
  double match_distance_m{};
  std::optional<FusionSummary> summary;
};

namespace {
using Json = nlohmann::json;
constexpr std::uintmax_t max_report_bytes = 64 * 1024 * 1024;

std::size_t ReadCount(const Json& object, const char* name)
{
  const auto& value = object.at(name);
  if (!value.is_number_integer() || (!value.is_number_unsigned() && value.get<std::int64_t>() < 0) ||
      value.get<std::uint64_t>() > std::numeric_limits<std::size_t>::max())
    throw std::runtime_error("Invalid count in the detection summary.");
  return value.get<std::size_t>();
}

std::optional<FusionSummaryCounts> ReadSummaryCounts(const Json& detections, const char* mode, std::size_t reference)
{
  const auto found = detections.find(mode);
  if (found == detections.end()) return std::nullopt;
  const FusionSummaryCounts counts{ReadCount(*found, "matched"), ReadCount(*found, "false_positives"),
                                   ReadCount(*found, "missed")};
  if (counts.matched > reference || counts.missed != reference - counts.matched)
    throw std::runtime_error("Matched and missed counts do not agree with the dataset label count.");
  return counts;
}

FusionSummaryRow ReadSummaryRow(const Json& row, std::string label)
{
  FusionSummaryRow result;
  result.label = std::move(label);
  result.reference_boxes = ReadCount(row, "reference_boxes");
  const auto& counts = row.at("detection_counts");
  if (!counts.is_object()) throw std::runtime_error("Expected detector counts in the detection summary.");
  result.lidar = ReadSummaryCounts(counts, "lidar", result.reference_boxes);
  result.fusion = ReadSummaryCounts(counts, "fusion", result.reference_boxes);
  result.camera = ReadSummaryCounts(counts, "camera", result.reference_boxes);
  result.candidate = ReadSummaryCounts(counts, "candidate", result.reference_boxes);
  if (const auto changes = row.find("paired_changes"); changes != row.end()) {
    const FusionSummaryChanges paired{ReadCount(*changes, "recovered"), ReadCount(*changes, "newly_missed")};
    if (!result.lidar || !result.fusion || paired.recovered > result.lidar->missed ||
        paired.recovered > result.fusion->matched || paired.newly_missed > result.fusion->missed ||
        paired.newly_missed > result.lidar->matched ||
        result.lidar->matched - paired.newly_missed != result.fusion->matched - paired.recovered)
      throw std::runtime_error("The paired changes do not agree with the two detector counts.");
    result.changes = paired;
  }
  return result;
}

std::vector<FusionSummaryRow> ReadSummaryRows(const Json& rows)
{
  if (!rows.is_array()) throw std::runtime_error("Expected a list of detection summary rows.");
  std::set<std::string> labels;
  std::vector<FusionSummaryRow> result;
  result.reserve(rows.size());
  for (const auto& row : rows) {
    auto label = row.at("label").get<std::string>();
    if (label.empty() || !labels.insert(label).second)
      throw std::runtime_error("The detection summary has an empty or duplicate label.");
    result.push_back(ReadSummaryRow(row, std::move(label)));
  }
  return result;
}

std::optional<FusionOfficialScores> ReadOfficialScores(const Json& detectors, const char* key)
{
  const auto found = detectors.find(key);
  if (found == detectors.end() || !found->is_object()) return std::nullopt;
  const auto ap = found->find("mean_ap"), nds = found->find("nd_score");
  if (ap == found->end() || !ap->is_number() || nds == found->end() || !nds->is_number()) return std::nullopt;
  const auto score = FusionOfficialScores{ap->get<double>(), nds->get<double>()};
  if (!(score.mean_ap >= 0. && score.mean_ap <= 1. && score.nd_score >= 0. && score.nd_score <= 1.)) return std::nullopt;
  return score;
}

std::optional<FusionOfficialEvaluation> ReadOfficialEvaluation(const Json& report, const FusionSummary& summary)
{
  const auto provenance = report.find("provenance");
  if (provenance == report.end() || !provenance->is_object()) return std::nullopt;
  const auto imported = provenance->find("official_evaluation");
  const bool attached = imported != provenance->end();
  const auto metadata = attached ? imported : provenance->find("dataset");
  if (metadata == provenance->end() || !metadata->is_object()) return std::nullopt;
  const auto& metrics = attached ? *metadata : *provenance;
  const auto scores = metrics.find(attached ? "detectors" : "original_metrics");
  if (scores == metrics.end() || !scores->is_object()) return std::nullopt;
  const auto split = metadata->find("split"), samples = metadata->find("samples");
  if (split == metadata->end() || !split->is_string() || samples == metadata->end() || !samples->is_number_unsigned())
    return std::nullopt;
  const auto count = samples->get<std::uint64_t>();
  const auto name = split->get<std::string>();
  if ((name != "mini_val" && name != "val") || count == 0 || count > std::numeric_limits<std::size_t>::max() ||
      (attached && count != summary.frames)) return std::nullopt;
  FusionOfficialEvaluation result{name, static_cast<std::size_t>(count),
      summary.overall.lidar ? ReadOfficialScores(*scores, "lidar") : std::nullopt,
      summary.overall.fusion ? ReadOfficialScores(*scores, "fusion") : std::nullopt,
      summary.overall.camera ? ReadOfficialScores(*scores, "camera") : std::nullopt,
      summary.overall.candidate ? ReadOfficialScores(*scores, "candidate") : std::nullopt};
  return result.lidar || result.fusion || result.camera || result.candidate ? std::make_optional(std::move(result)) : std::nullopt;
}

std::optional<FusionSummary> ReadSummary(const Json& report)
{
  const auto found = report.find("summary");
  if (found == report.end() || !found->contains("by_scene") || !found->contains("by_class")) return std::nullopt;
  const auto frames = ReadCount(*found, "frames");
  const auto& captures = report.at("frames");
  if (frames != captures.size()) throw std::runtime_error("The summary covers a different number of frames.");
  const auto& sources = report.at("sources");
  const bool has_lidar = !sources.value("lidar", "").empty();
  const bool has_fusion = !sources.value("fusion", "").empty();
  const bool has_camera = !sources.value("camera", "").empty();
  const bool has_candidate = !sources.value("candidate", "").empty();
  const auto covers = [](const Json& frame, const char* mode, bool expected) {
    const auto found = frame.find(mode);
    return expected ? found != frame.end() && found->is_object() : found == frame.end();
  };
  if (!std::all_of(captures.begin(), captures.end(), [&](const auto& frame) {
        return covers(frame, "lidar", has_lidar) && covers(frame, "fusion", has_fusion) &&
               covers(frame, "camera", has_camera) && covers(frame, "candidate", has_candidate);
      }))
    throw std::runtime_error("The summary detectors do not cover the same recorded frames.");

  FusionSummary summary{frames, ReadSummaryRow(*found, "All frames"), ReadSummaryRows(found->at("by_scene")),
                        ReadSummaryRows(found->at("by_class")), {}, found->value("scope", "")};
  const auto matches_sources = [&](const FusionSummaryRow& row) {
    return row.lidar.has_value() == has_lidar && row.fusion.has_value() == has_fusion &&
           row.camera.has_value() == has_camera && row.candidate.has_value() == has_candidate &&
           row.changes.has_value() == (has_lidar && has_fusion);
  };
  if (!matches_sources(summary.overall) || !std::all_of(summary.by_scene.begin(), summary.by_scene.end(), matches_sources) ||
      !std::all_of(summary.by_class.begin(), summary.by_class.end(), matches_sources))
    throw std::runtime_error("The detection summary does not match the available detectors.");
  summary.official = ReadOfficialEvaluation(report, summary);
  return summary;
}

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
      item.camera_recovered = row.value("camera_recovered", false);
      if (row.contains("matched_label_id") || row.contains("center_error_m")) {
        FusionBoxMatch match{row.at("matched_label_id").get<std::string>(),row.at("center_error_m").get<double>()};
        if (item.false_positive || match.label_id.empty() || !std::isfinite(match.center_error_m) ||
            match.center_error_m < 0.)
          throw std::runtime_error("Invalid center error for a matched 3D box.");
        item.match = std::move(match);
      }
      if (const auto evidence = row.find("camera_evidence"); evidence != row.end()) {
        if (!evidence->is_array() || evidence->size() > 32)
          throw std::runtime_error("Expected camera evidence for a recorded 3D box.");
        std::set<std::string> channels;
        for (const auto& match : *evidence) {
          FusionCameraEvidence projected{match.at("camera").get<std::string>(),
            match.at("bounds").get<std::array<double,4>>(),match.at("iou").get<double>(),match.at("score").get<double>()};
          const auto& b = projected.bounds;
          if (projected.channel.empty() || !channels.insert(projected.channel).second ||
              !(b[0] >= 0. && b[1] >= 0. && b[2] > b[0] && b[3] > b[1] && b[2] <= 1e6 && b[3] <= 1e6) ||
              !(projected.overlap >= 0. && projected.overlap <= 1. &&
                projected.confidence >= 0. && projected.confidence <= 1.))
            throw std::runtime_error("Invalid camera evidence for a recorded 3D box.");
          item.camera_evidence.push_back(std::move(projected));
        }
      }
    }
  }
  return boxes;
}

std::optional<FusionDetectionResult> ReadDetection(const char* key, const Json& sources, const Json& frame,
                                                   const std::map<std::string, const ReviewBox*>& annotations,
                                                   const std::array<double,16>& world_from_lidar, double match_distance)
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
  std::set<std::string_view> matched_ids;
  for (const auto& prediction : detection.boxes) {
    if (!prediction.match) continue;
    const auto& match = *prediction.match;
    const auto target = annotations.find(match.label_id);
    if (target == annotations.end() || target->second->label != prediction.box.label ||
        !matched_ids.insert(match.label_id).second || match.center_error_m >= match_distance)
      throw std::runtime_error("A detection match must identify a unique label of the same class.");
    std::array<double,2> horizontal{};
    for (int i = 0; i < 3; ++i) {
      const auto delta = prediction.box.center[i] - target->second->center[i];
      horizontal[0] += world_from_lidar[i]*delta;
      horizontal[1] += world_from_lidar[4 + i]*delta;
    }
    if (std::abs(std::hypot(horizontal[0],horizontal[1])-match.center_error_m) > 1e-6)
      throw std::runtime_error("The saved center error differs from the recorded 3D box positions.");
  }
  std::set<std::string> ids;
  for (const auto& id : result->at("missed_ids").get<std::vector<std::string>>()) {
    const auto box = annotations.find(id);
    if (box == annotations.end() || !ids.insert(id).second || matched_ids.count(id))
      throw std::runtime_error("A missed object does not identify a unique dataset label.");
    detection.missed.push_back(*box->second);
  }
  if (detection.matched + detection.missed.size() != annotations.size())
    throw std::runtime_error("The comparison has inconsistent matched and missed object counts.");
  return detection;
}
}

bool IsNuScenesSubmission(const std::filesystem::path& path)
{
  // A submission may be larger than an entire preview report. Inspect only its first top-level key.
  std::error_code error;
  if (!std::filesystem::is_regular_file(path, error)) return false;
  std::array<char, 4096> buffer;
  std::ifstream stream(path, std::ios::binary);
  stream.read(buffer.data(), buffer.size());
  std::string_view header(buffer.data(), static_cast<std::size_t>(stream.gcount()));
  if (header.substr(0, 3) == "\xef\xbb\xbf") header.remove_prefix(3);
  constexpr auto whitespace = " \t\r\n";
  const auto object = header.find_first_not_of(whitespace);
  if (object == std::string_view::npos || header[object] != '{') return false;
  const auto key = header.find_first_not_of(whitespace, object + 1);
  if (key == std::string_view::npos) return false;
  return header.substr(key, 6) == "\"meta\"" || header.substr(key, 9) == "\"results\"";
}

bool IsNuScenesOfficialEvaluation(const std::filesystem::path& path)
{
  std::error_code error;
  if (!std::filesystem::is_regular_file(path, error) || std::filesystem::file_size(path, error) > 256 * 1024 || error)
    return false;
  std::ifstream stream(path, std::ios::binary);
  if (!stream) return false;
  const auto metadata = Json::parse(stream, nullptr, false);
  const auto kind = metadata.find("type");
  return kind != metadata.end() && kind->is_string() && *kind == "NuScenesOfficialDetectionMetrics";
}

std::shared_ptr<const FusionReport> ReadFusionReport(const std::filesystem::path& path)
{
  std::error_code status;
  const auto size = std::filesystem::file_size(path, status);
  if (status) throw std::runtime_error("The detection comparison could not be opened.");
  if (size > max_report_bytes) throw std::runtime_error("Choose a detection comparison JSON smaller than 64 MB.");
  std::ifstream stream(path, std::ios::binary);
  if (!stream) throw std::runtime_error("The detection comparison could not be opened.");
  auto report = Json::parse(stream);
  if (!report.is_object() || report.value("type", "") != "CameraLidarDetectionComparison" ||
      report.value("schema_version", 0) != 1 ||
      report.value("dataset", "").empty() || report.value("coordinates", "") != "lidar_flu" ||
      report.value("units", "") != "meters")
    throw std::runtime_error("Choose a detection comparison with recorded frames.");
  const auto frames = report.find("frames");
  if (frames == report.end() || !frames->is_object() || frames->empty())
    throw std::runtime_error("The comparison has no recorded frames.");
  const auto distance = report.at("match_distance_m").get<double>();
  if (!std::isfinite(distance) || distance <= 0. || distance > 10.)
    throw std::runtime_error("Invalid center distance in the detection comparison.");
  const auto sources = report.find("sources");
  if (sources == report.end() || !sources->is_object() || sources->value("dataset", "").empty())
    throw std::runtime_error("The comparison is missing a dataset label source.");
  auto summary = ReadSummary(report);
  return std::make_shared<const FusionReport>(FusionReport{std::move(report), distance, std::move(summary)});
}

const FusionSummary* GetFusionSummary(const FusionReport& report)
{
  return report.summary ? &*report.summary : nullptr;
}

std::optional<float> Argoverse2RescoreThreshold(const FusionReport& report, const std::filesystem::path& folder)
{
  const auto& data = report.data;
  if (data.at("dataset") != "argoverse2" || data.at("sources").contains("fusion")) return {};
  const auto proof = data.find("provenance");
  if (proof == data.end() || !proof->is_object()) return {};
  const auto detectors = proof->find("native_detectors");
  if (detectors == proof->end() || !detectors->is_object() || detectors->empty()) return {};
  std::error_code status;
  if (!std::filesystem::is_regular_file(folder / "scans.tsv",status)) return {};
  for (const auto& detector : *detectors) {
    if (!detector.is_object() || !detector.contains("model") || !detector.at("model").is_string()) return {};
    const auto model = detector.at("model").get<std::string>();
    const bool known = std::any_of(SessionDetectorModels.begin(),SessionDetectorModels.end(),
                                  [&](const auto& entry) { return entry.id == model; });
    if (!known || !std::filesystem::is_regular_file(folder / model / "detections.tsv",status) ||
        !std::filesystem::is_regular_file(folder / model / "timings.tsv",status)) return {};
  }
  const auto score = data.find("score_threshold");
  if (score == data.end() || !score->is_number()) return {};
  const auto threshold = score->get<float>();
  if (threshold >= .1f && threshold <= 1.f) return threshold;
  return {};
}

bool HasCameraRecoveryCandidates(const FusionReport& report)
{
  const auto score = report.data.find("score_threshold");
  return report.data.at("dataset") == "nuscenes" && score != report.data.end() && score->is_number() &&
         score->get<double>() >= 0. && score->get<double>() <= .15;
}

std::optional<FusionResults> FindFusionResults(const FusionReport& report, const SessionFrame& frame)
{
  if (report.data.at("dataset") != frame.dataset)
    throw std::runtime_error("The detection comparison belongs to a different dataset.");
  const auto& frames = report.data.at("frames");
  const auto found = frames.find(frame.token);
  if (found == frames.end()) return std::nullopt;
  if (!frame.world_from_lidar || !frame.timestamp_ns || frame.timestamp_domain.empty())
    throw std::runtime_error("This frame needs a recorded LiDAR timestamp and pose for comparison.");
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
  result.match_distance_m = report.match_distance_m;
  result.show_detector_names = report.data.value("show_detector_names", false);
  const auto& sources = report.data.at("sources");
  result.dataset.name = sources.at("dataset").get<std::string>();
  result.dataset.boxes = ReadBoxes(row.at("dataset"), false);
  std::map<std::string, const ReviewBox*> annotations;
  for (const auto& box : result.dataset.boxes) annotations.emplace(box.box.id, &box.box);
  result.lidar = ReadDetection("lidar",sources,row,annotations,pose,report.match_distance_m);
  result.fusion = ReadDetection("fusion",sources,row,annotations,pose,report.match_distance_m);
  result.camera = ReadDetection("camera",sources,row,annotations,pose,report.match_distance_m);
  result.candidate = ReadDetection("candidate",sources,row,annotations,pose,report.match_distance_m);
  return result;
}

const FusionDetectionResult* FindFusionDetector(const FusionResults& results, FusionDetector detector)
{
  const std::optional<FusionDetectionResult>* source = nullptr;
  switch (detector) {
    case FusionDetector::Lidar: source = &results.lidar; break;
    case FusionDetector::Fusion: source = &results.fusion; break;
    case FusionDetector::Camera: source = &results.camera; break;
    case FusionDetector::Candidate: source = &results.candidate; break;
  }
  return source && *source ? &**source : nullptr;
}

std::vector<FusionBox> FindFusionIssues(const FusionResults& results, const FusionIssueFilter& filter)
{
  const auto matches = [&](const ReviewBox& box) {
    return filter.class_name.empty() || box.label == filter.class_name;
  };
  const auto* detector = FindFusionDetector(results, filter.detector);
  std::vector<FusionBox> issues;
  if (filter.kind == FusionIssueKind::FalsePositive) {
    if (!detector) return issues;
    for (const auto& detection : detector->boxes) {
      if (detection.false_positive && matches(detection.box)) issues.push_back(detection);
    }
    return issues;
  }

  if (filter.kind == FusionIssueKind::Missed) {
    if (!detector) return issues;
    for (const auto& box : detector->missed) {
      if (matches(box)) issues.push_back({box,std::nullopt,false,{},{}});
    }
    return issues;
  }

  if (!results.lidar || !results.fusion) return issues;
  const bool recovered = filter.kind == FusionIssueKind::Recovered;
  const auto& missed = recovered ? results.lidar->missed : results.fusion->missed;
  const auto& still_missed = recovered ? results.fusion->missed : results.lidar->missed;
  std::set<std::string_view> excluded;
  for (const auto& box : still_missed) excluded.insert(box.id);
  for (const auto& box : missed) {
    if (matches(box) && excluded.find(box.id) == excluded.end()) issues.push_back({box,std::nullopt,false,{},{}});
  }
  return issues;
}

std::vector<std::size_t> FindFusionIssueFrames(const FusionReport& report, const PreparedSession& session,
                                              const FusionIssueFilter& filter)
{
  std::vector<std::size_t> frames;
  const auto dataset = report.data.at("dataset").get<std::string>();
  for (std::size_t index = 0; index < session.frames.size(); ++index) {
    const auto& frame = session.frames[index];
    if (frame.dataset != dataset || (!filter.scene.empty() && frame.scene != filter.scene)) continue;
    const auto results = FindFusionResults(report, frame);
    if (results && !FindFusionIssues(*results, filter).empty()) frames.push_back(index);
  }
  return frames;
}
}
