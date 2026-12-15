#include "perception/loop_review.hpp"
#include "perception/lidar_session.hpp"
#include "session_labels.hpp"

#include <Eigen/Geometry>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <map>
#include <stdexcept>

namespace perception {
namespace {
using Json = nlohmann::json;

double Metric(const Json& value)
{
  const auto number = value.get<double>();
  if (!std::isfinite(number) || number < 0) throw std::runtime_error("Invalid loop metric");
  return number;
}

FrameHandle ResolveEndpoint(const Json& endpoint, std::map<std::filesystem::path, PreparedSession>& sessions)
{
  const auto path = std::filesystem::absolute(
      std::filesystem::u8path(endpoint.at("recording").get<std::string>())).lexically_normal();
  auto session = sessions.find(path);
  if (session == sessions.end()) session = sessions.emplace(path, ReadPreparedSession(path)).first;
  const auto& frames = session->second.frames;
  const auto scene = endpoint.at("scene").get<std::string>();
  const auto token = endpoint.at("frame_id").get<std::string>();
  const auto domain = endpoint.at("timestamp_domain").get<std::string>();
  const auto& timestamp = endpoint.at("timestamp_ns");
  const auto frame = std::find_if(frames.begin(), frames.end(), [&](const auto& entry) {
    return entry.scene == scene && entry.token == token;
  });
  if (frame == frames.end() || !timestamp.is_number_integer() ||
      (endpoint.contains("session_frame") && endpoint.at("session_frame") != std::distance(frames.begin(), frame) + 1) ||
      frame->timestamp_ns != timestamp.get<std::int64_t>() || frame->timestamp_domain != domain) {
    throw std::runtime_error("A loop endpoint does not match the source frame and timestamp");
  }
  return MakeLidarFrames({&*frame}, 0, 1).front();
}

lidar_viewer::mapping::Pose ReadRelativePose(const Json& source)
{
  Eigen::Matrix4d matrix;
  if (!source.is_array() || source.size() != 4) throw std::runtime_error("Expected a 4×4 loop transform");
  for (int row = 0; row < 4; ++row) {
    const auto& values = source.at(row);
    if (!values.is_array() || values.size() != 4) throw std::runtime_error("Expected a 4×4 loop transform");
    for (int column = 0; column < 4; ++column) matrix(row, column) = values.at(column).get<double>();
  }
  const Eigen::Matrix3d basis = matrix.topLeftCorner<3, 3>();
  const Eigen::Vector3f translation = matrix.topRightCorner<3, 1>().cast<float>();
  if (!matrix.allFinite() || !translation.allFinite() ||
      !matrix.row(3).isApprox(Eigen::RowVector4d(0, 0, 0, 1), 1e-8) ||
      !(basis.transpose() * basis).isApprox(Eigen::Matrix3d::Identity(), 1e-6) ||
      std::abs(basis.determinant() - 1) > 1e-6) {
    throw std::runtime_error("Expected a rigid loop transform in metres");
  }
  const Eigen::Quaternionf rotation = Eigen::Quaterniond(basis).normalized().cast<float>();
  return {{translation.x(), translation.y(), translation.z()},
          {rotation.x(), rotation.y(), rotation.z(), rotation.w()}};
}
// Diagnostic pairs are reference-only and never enter the editable loop list.
void ReadDiagnostics(const Json& data, const Json& run, RevisitSearch& info)
{
  const auto& rows = data.at("rows");
  if (data.at("schema_version") != 1 || data.at("voxel_m") != .5 || data.at("support_m") != .75 ||
      data.at("min_range_m") != 3. || data.at("max_range_m") != 50. ||
      !rows.is_array() || rows.size() != info.positives || !info.misses)
    throw std::runtime_error("Invalid revisit diagnostic scope");
  const auto recording = ReadPreparedSession(std::filesystem::u8path(run.at("recording").get<std::string>()));
  const auto endpoint = [&](const Json& value) -> const SessionFrame& {
    const auto ordinal = value.at("session_frame").get<std::size_t>();
    if (!value.at("session_frame").is_number_unsigned() || ordinal < 1 || ordinal > recording.frames.size())
      throw std::runtime_error("Invalid diagnostic scan number");
    const auto& frame = recording.frames.at(ordinal - 1);
    if (frame.scene != run.at("scene") || frame.token != value.at("frame_id") ||
        !frame.timestamp_ns || frame.timestamp_domain.empty() || !value.at("timestamp_ns").is_number_integer() ||
        *frame.timestamp_ns != value.at("timestamp_ns"))
      throw std::runtime_error("Revisit diagnostic does not match the recording");
    return frame;
  };
  const auto bounded = [](const Json& value, double maximum) {
    const auto n = Metric(value);
    if (n > maximum) throw std::runtime_error("Out of range revisit metric");
    return n;
  };
  const auto cells = [](const Json& value) {
    if (!value.is_number_unsigned() || value > 10000000) throw std::runtime_error("Invalid overlap cell count");
    return value.get<std::size_t>();
  };
  std::size_t previous{};
  std::map<std::string, std::size_t> stages;
  for (const auto& row : rows) {
    const auto& a = endpoint(row.at("anchor"));
    const auto& q = endpoint(row.at("query"));
    RevisitExample example{};
    example.anchor = row.at("anchor").at("session_frame").get<std::size_t>();
    example.query = row.at("query").at("session_frame").get<std::size_t>();
    if (example.query <= previous || example.anchor >= example.query || a.timestamp_domain != q.timestamp_domain ||
        static_cast<long double>(*q.timestamp_ns) - *a.timestamp_ns <= std::round(info.exclusion_s * 1e9))
      throw std::runtime_error("Repeated or excluded diagnostic scan");
    previous = example.query;
    example.stage = row.at("stage").get<std::string>();
    ++stages[example.stage];
    const auto pose = ReadRelativePose(row.at("reference_transform"));
    example.distance = bounded(row.at("distance_m"), info.radius_m + 1e-6);
    if (std::abs(std::hypot(pose.position.x, pose.position.y, pose.position.z) - example.distance) > 1e-4)
      throw std::runtime_error("Diagnostic distance disagrees with the reference transform");
    if (!row.at("heading_deg").is_null()) example.heading = bounded(row.at("heading_deg"), 180.);
    const auto n = cells(row.at("anchor_cells")), m = cells(row.at("query_cells"));
    if (n && m) {
      const auto x = cells(row.at("anchor_supported")), y = cells(row.at("query_supported"));
      example.overlap = bounded(row.at("overlap"), 1.);
      if (x > n || y > m || std::abs(*example.overlap - .5 * (double(x)/n + double(y)/m)) > 1e-8)
        throw std::runtime_error("Inconsistent revisit surface overlap");
    } else if (!row.at("overlap").is_null()) throw std::runtime_error("No returns to compare");
    if (!row.at("crosses_gap").get<bool>()) {
      example.drift = Metric(row.at("odometry_error_m"));
      example.rotation = bounded(row.at("odometry_error_deg"), 180.);
    } else if (!info.gaps || !row.at("odometry_error_m").is_null() || !row.at("odometry_error_deg").is_null()) {
      throw std::runtime_error("Invalid odometry error across a recording gap");
    }
    example.pair = {MakeLidarFrame(a), MakeLidarFrame(q), pose, std::nullopt, LoopReference::Measured,
                    example.distance, std::nullopt, std::nullopt, std::nullopt};
    info.examples.push_back(std::move(example));
  }
  const auto& m = *info.misses;
  if (stages["matched"] != info.matches || stages["not_verified"] != m.not_verified ||
      stages["failed_verification"] != m.failed || stages["below_threshold"] != m.below_threshold ||
      stages["pose_disagreement"] != m.disagreement)
    throw std::runtime_error("Revisit diagnostics disagree with the search summary");
}

std::vector<LoopCandidate> ParseCandidates(const Json& document)
{
  if (document.value("type", "") != "LoopClosureReview" || document.value("schema_version", 0) != 1) {
    throw std::runtime_error("Expected a LoopClosureReview report");
  }
  const auto& candidates = document.at("candidates");
  if (!candidates.is_array()) throw std::runtime_error("Loop review candidates must be a list");
  std::map<std::filesystem::path, PreparedSession> sessions;
  std::vector<LoopCandidate> result;
  for (const auto& row : candidates) {
    const auto& check = row.at("reference_check");
    const auto status = check.at("status").get<std::string>();
    if (status != "consistent" && status != "inconsistent" && status != "unavailable") {
      throw std::runtime_error("Unknown reference check in loop review");
    }
    LoopCandidate candidate{
      ResolveEndpoint(row.at("anchor"), sessions), ResolveEndpoint(row.at("query"), sessions),
      ReadRelativePose(row.at("T_anchor_lidar_from_query_lidar")), Metric(row.at("score")),
      LoopReference::Unavailable, std::nullopt, std::nullopt, std::nullopt
    };
    if (status != "unavailable") {
      candidate.reference_status = status == "consistent" ? LoopReference::Consistent : LoopReference::Inconsistent;
      candidate.reference_distance_m = Metric(check.at("reference_distance_m"));
      candidate.translation_error_m = Metric(check.at("translation_error_m"));
      candidate.rotation_error_deg = Metric(check.at("rotation_error_deg"));
    }
    result.push_back(std::move(candidate));
  }
  return result;
}

void ReadKissMatcher(const Json& document, LoopReviewDocument& review)
{
  const auto& algorithm = document.at("algorithm");
  if (document.value("schema_version", 0) != 1 || !document.value("dataset_only", false) ||
      document.value("units", "") != "meters" || algorithm.at("name") != "KISS-Matcher") {
    throw std::runtime_error("Expected a dataset KISS-Matcher alignment in metres");
  }
  const auto& stats = document.at("registration");
  if (!stats.at("rotation_inliers").is_number_unsigned() || !stats.at("final_inliers").is_number_unsigned()) {
    throw std::runtime_error("Invalid KISS-Matcher inlier counts");
  }
  review.kiss_matcher = KissMatcherStatistics{algorithm.at("version").get<std::string>(),
    stats.at("rotation_inliers").get<std::size_t>(), stats.at("final_inliers").get<std::size_t>(),
    Metric(stats.at("elapsed_ms")), stats.at("upstream_valid").get<bool>()};
  const auto& pose = document.at("T_anchor_lidar_from_query_lidar");
  if (document.at("status") == "unavailable" && pose.is_null()) return;
  if (document.at("status") != "estimated" || !review.kiss_matcher->upstream_valid) {
    throw std::runtime_error("Invalid KISS-Matcher alignment status");
  }
  std::map<std::filesystem::path, PreparedSession> sessions;
  LoopCandidate candidate{ResolveEndpoint(document.at("anchor"), sessions), ResolveEndpoint(document.at("query"), sessions),
    ReadRelativePose(pose), std::nullopt, LoopReference::Unavailable, std::nullopt, std::nullopt, std::nullopt};
  const auto& evidence = document.at("reference_check");
  if (evidence.at("status") == "measured") {
    candidate.reference_status = LoopReference::Measured;
    candidate.reference_distance_m = Metric(evidence.at("reference_distance_m"));
    candidate.translation_error_m = Metric(evidence.at("translation_error_m"));
    candidate.rotation_error_deg = Metric(evidence.at("rotation_error_deg"));
  } else if (evidence.at("status") != "unavailable") {
    throw std::runtime_error("Invalid KISS-Matcher reference check");
  }
  review.candidates.push_back(std::move(candidate));
}

void ReadMapClosures(const Json& document, LoopReviewDocument& review)
{
  const auto& algorithm = document.at("algorithm");
  if (document.value("schema_version", 0) != 1 || !document.value("dataset_only", false) ||
      document.value("units", "") != "meters" || algorithm.at("name") != "MapClosures") {
    throw std::runtime_error("Expected a dataset MapClosures report in metres");
  }
  const auto& maps = document.at("local_maps");
  const auto& candidates = document.at("candidates");
  if (!maps.is_array() || !candidates.is_array() || maps.size() != document.at("total_local_maps") ||
      candidates.size() != document.at("total_candidates") ||
      document.at("status") != (candidates.empty() ? "no_candidates" : "candidates")) {
    throw std::runtime_error("The MapClosures map and candidate counts differ from the report");
  }
  review.map_closures = MapClosuresStatistics{algorithm.at("version").get<std::string>(),
    document.at("total_input_scans").get<std::size_t>(), maps.size()};
  if (candidates.empty()) return;

  const auto parent = std::filesystem::canonical(review.source.parent_path());
  std::map<std::size_t, FrameHandle> endpoints;
  for (const auto& map : maps) {
    const auto id = map.at("map_id").get<std::size_t>();
    auto file = std::filesystem::u8path(map.at("cloud_file").get<std::string>());
    if (file.is_absolute() || file.extension() != ".pcd") throw std::runtime_error("Expected a relative MapClosures PCD path");
    file = std::filesystem::canonical(parent / file);
    const auto relative = file.lexically_relative(parent);
    if (relative.empty() || *relative.begin() == ".." || !std::filesystem::is_regular_file(file)) {
      throw std::runtime_error("A MapClosures cloud is outside its saved result folder");
    }
    if (!endpoints.emplace(id, FrameHandle{file, InputFormat::Pcd, 0, 0, "Map " + std::to_string(id)}).second) {
      throw std::runtime_error("Repeated MapClosures local map ID");
    }
  }
  for (const auto& closure : candidates) {
    const auto anchor = closure.at("anchor_map_id").get<std::size_t>();
    const auto query = closure.at("query_map_id").get<std::size_t>();
    if (anchor == query || !endpoints.count(anchor) || !endpoints.count(query) ||
        !closure.at("number_of_inliers").is_number_unsigned()) {
      throw std::runtime_error("A MapClosures candidate does not identify two saved local maps and an inlier count");
    }
    LoopCandidate row{endpoints.at(anchor), endpoints.at(query),
      ReadRelativePose(closure.at("T_anchor_lidar_from_query_lidar")), std::nullopt, LoopReference::Unavailable,
      std::nullopt, std::nullopt, std::nullopt, closure.at("number_of_inliers").get<std::size_t>()};
    const auto& evidence = closure.at("reference_check");
    if (evidence.at("status") == "measured") {
      row.reference_status = LoopReference::Measured;
      row.reference_distance_m = Metric(evidence.at("reference_distance_m"));
      row.translation_error_m = Metric(evidence.at("translation_error_m"));
      row.rotation_error_deg = Metric(evidence.at("rotation_error_deg"));
    } else if (evidence.at("status") != "unavailable") {
      throw std::runtime_error("Invalid MapClosures reference check");
    }
    review.candidates.push_back(std::move(row));
  }
}
}

LoopReviewDocument ReadLoopDecisions(const std::filesystem::path& path)
{
  std::ifstream file(path);
  if (!file) throw std::runtime_error("Cannot open loop review: " + path.u8string());
  auto document = Json::parse(file);
  LoopReviewDocument review;
  if (document.value("type", "") == "ReviewedLoopClosures") {
    if (document.value("schema_version", 0) != 1) throw std::runtime_error("Unknown loop revision format");
    review.source = std::filesystem::u8path(document.at("source_review").get<std::string>());
    review.revision = std::filesystem::absolute(path);
    review.original = document.at("original_review");
    review.candidates = ParseCandidates(review.original);
    const auto& decisions = document.at("decisions");
    if (!decisions.is_array() || decisions.size() != review.candidates.size()) {
      throw std::runtime_error("Loop revision requires one decision per candidate");
    }
    for (const auto& entry : decisions) {
      if (entry == "approved") review.decisions.push_back(LoopDecision::Approved);
      else if (entry == "rejected") review.decisions.push_back(LoopDecision::Rejected);
      else if (entry == "unreviewed") review.decisions.push_back(LoopDecision::Unreviewed);
      else throw std::runtime_error("Invalid loop decision");
    }
  } else if (document.value("type", "") == "KissMatcherAlignment") {
    review.source = std::filesystem::absolute(path);
    ReadKissMatcher(document, review);
  } else if (document.value("type", "") == "MapClosuresResearch") {
    review.source = std::filesystem::absolute(path);
    ReadMapClosures(document, review);
  } else {
    review.source = std::filesystem::absolute(path);
    review.candidates = ParseCandidates(document);
    review.original = std::move(document);
    review.decisions.resize(review.candidates.size(), LoopDecision::Unreviewed);
  }
  if (review.original.contains("search")) {
    const auto& run = review.original.at("search");
    const auto& c = run.at("coverage");
    auto count = [](const Json& value) {
      if (!value.is_number_unsigned() || value.get<std::uint64_t>() > 1'000'000'000)
        throw std::runtime_error("Invalid scan count in revisit report");
      return value.get<std::size_t>();
    };
    auto& info = review.search.emplace();
    info.scans = count(run.at("scans"));
    info.accepted = count(c.at("accepted_scans"));
    info.queries = count(c.at("queries_with_candidate"));
    info.positives = count(c.at("revisit_queries"));
    info.matches = count(c.at("consistent_queries"));
    info.negatives = count(c.at("nonrevisit_queries"));
    info.alerts = count(c.at("nonrevisit_with_candidate"));
    info.nearby = count(c.at("nearby_only"));
    info.missing = count(c.at("reference_missing"));
    info.gaps = count(run.at("gaps"));
    const auto read_misses = [&](const Json& coverage, std::size_t matches) -> std::optional<MissedRevisits> {
      if (!coverage.contains("misses")) return std::nullopt;
      const auto& m = coverage.at("misses");
      MissedRevisits missed{count(m.at("not_verified")), count(m.at("failed_verification")),
                            count(m.at("below_threshold")), count(m.at("pose_disagreement"))};
      if (std::uint64_t(matches) + missed.not_verified + missed.failed + missed.below_threshold +
          missed.disagreement != info.positives)
        throw std::runtime_error("The missed revisit counts do not match the reference total");
      return missed;
    };
    info.misses = read_misses(c, info.matches);
    if (run.contains("submap_scans")) {
      info.window = count(run.at("submap_scans"));
      info.full_windows = count(run.at("full_windows"));
      info.seconds = Metric(run.at("search_seconds"));
      if (!info.window || info.window > 5 || info.full_windows > info.accepted ||
          (info.window > 1) != run.contains("single_scan"))
        throw std::runtime_error("Invalid scan accumulation summary");
      if (info.window > 1) {
        const auto& base = run.at("single_scan");
        const auto& ref = base.at("coverage");
        for (const auto key : {"accepted_scans", "revisit_queries", "nonrevisit_queries",
                               "outside_window", "nearby_only", "reference_missing", "reference_scans"})
          if (count(c.at(key)) != count(ref.at(key)))
            throw std::runtime_error("The two searches use different reference scans");
        info.single_matches = count(ref.at("consistent_queries"));
        info.single_misses = read_misses(ref, info.single_matches);
        info.single_alerts = count(ref.at("nonrevisit_with_candidate"));
        info.single_queries = count(ref.at("queries_with_candidate"));
        info.single_seconds = Metric(base.at("search_seconds"));
        if (count(base.at("submap_scans")) != 1 || count(base.at("full_windows")) != info.accepted ||
            info.single_queries > info.accepted || info.single_matches > info.positives ||
            info.single_alerts > info.negatives || info.single_matches + info.single_alerts > info.single_queries)
          throw std::runtime_error("Invalid single-scan reference counts");
      }
    }
    info.profile = run.value("profile", "default");
    if (info.profile != "default" && info.profile != "sparse" && info.profile != "neighbor")
      throw std::runtime_error("Unknown InLiER matching profile");
    info.exclusion_s = Metric(run.at("exclusion_s"));
    info.score = Metric(run.at("threshold"));
    info.longest_interval_s = Metric(run.at("longest_interval_s"));
    info.radius_m = Metric(review.original.at("limits").at("reference_distance_m"));
    info.departure_m = Metric(run.at("departure_m"));
    std::map<std::size_t, int> by_query;
    for (std::size_t i = 0; i < review.candidates.size(); ++i) {
      const auto& row = review.original.at("candidates").at(i);
      const auto query = count(row.at("query").at("session_frame"));
      const auto anchor = count(row.at("anchor").at("session_frame"));
      if (anchor == 0 || query <= anchor || row.at("query").at("scene") != run.at("scene") ||
          row.at("anchor").at("scene") != run.at("scene"))
        throw std::runtime_error("Mismatched scans in the InLiER report");
      auto [it, added] = by_query.emplace(query, static_cast<int>(i));
      if (!added && review.candidates[i].score > review.candidates[it->second].score)
        it->second = static_cast<int>(i);
    }
    for (const auto& entry : by_query) info.best_pairs.push_back(entry.second);
    if (info.queries != by_query.size() || run.at("method") != "InLiER" || run.at("odometry") != "GICP" ||
        info.queries > review.candidates.size() || info.accepted > info.scans ||
        info.matches > info.positives || info.alerts > info.negatives ||
        info.matches + info.alerts > info.queries ||
        info.positives + info.negatives + info.nearby + info.missing + count(c.at("outside_window")) != info.accepted)
      throw std::runtime_error("The revisit summary does not match the scan counts");
    if (review.original.contains("revisit_diagnostics"))
      ReadDiagnostics(review.original.at("revisit_diagnostics"), run, info);
  }
  return review;
}

std::vector<LoopCandidate> ReadLoopReview(const std::filesystem::path& path)
{
  return ReadLoopDecisions(path).candidates;
}

std::filesystem::path ExportLoopDecisions(const LoopReviewDocument& review)
{
  if (review.kiss_matcher || review.map_closures) throw std::runtime_error("This research report has no loop review decisions");
  Json decisions = Json::array();
  Json accepted = Json::array();
  const auto& source_candidates = review.original.at("candidates");
  if (review.decisions.size() != source_candidates.size()) throw std::runtime_error("Incomplete loop decisions");
  for (std::size_t index = 0; index < review.decisions.size(); ++index) {
    const auto decision = review.decisions[index];
    if (decision == LoopDecision::Approved) accepted.push_back(source_candidates.at(index));
    decisions.push_back(decision == LoopDecision::Approved ? "approved" :
                        decision == LoopDecision::Rejected ? "rejected" : "unreviewed");
  }
  return WriteVersionedReview(review.source.parent_path() / "loop-reviews" / review.source.stem(),
      "loops.json", {{"schema_version", 1}, {"type", "ReviewedLoopClosures"},
      {"source_review", review.source.u8string()}, {"original_review", review.original},
      {"decisions", std::move(decisions)}, {"approved_candidates", std::move(accepted)}});
}

LoopOverlay BuildLoopOverlay(const LoopCandidate& candidate)
{
  lidar_viewer::mapping::Options options;
  options.voxel_m = .25f;
  LoopOverlay pair;
  pair.anchor = lidar_viewer::mapping::LoadScanOverlay(candidate.anchor, options, {});
  pair.unaligned = lidar_viewer::mapping::LoadScanOverlay(candidate.query, options, {});
  pair.query = pair.unaligned;
  const auto& pose = candidate.anchor_from_query;
  const auto& q = pose.orientation_xyzw;
  const Eigen::Matrix3f rotation = Eigen::Quaternionf(q[3], q[0], q[1], q[2]).toRotationMatrix();
  const auto project = [&](Vec3& p) {
    const Eigen::Vector3f v = rotation * Eigen::Vector3f(p.x, p.y, p.z);
    p = {v.x() + pose.position.x, v.y() + pose.position.y, v.z() + pose.position.z};
  };
  for (auto& point : pair.query.points) project(point);
  project(pair.query.origin);
  for (auto& axis : pair.query.axis_ends) project(axis);
  return pair;
}
}
