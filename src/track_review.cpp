#include "track_review.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <fstream>
#include <iterator>
#include <set>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace perception {
namespace {
using Json = nlohmann::json;
using SceneClock = std::pair<std::string, std::string>;
using FrameKey = std::pair<std::string, std::string>;
using FrameLookup = std::map<FrameKey, std::size_t>;
using PoseSamples = std::map<std::int64_t, std::optional<Eigen::Isometry3d>>;
constexpr double kNanoseconds = 1e9;
constexpr double kDegrees = 57.29577951308232;
constexpr std::int64_t kMaxPoseInterval = 250'000'000;

std::string Identifier(const Json& id)
{
  const auto value = id.is_number_integer() ? id.dump() : id.get<std::string>();
  if (value.empty()) throw std::runtime_error("A track ID is empty");
  return value;
}

Eigen::Quaterniond Quaternion(const std::array<double, 4>& q)
{
  const Eigen::Quaterniond rotation(q[3], q[0], q[1], q[2]);
  if (!std::isfinite(rotation.norm()) || std::abs(rotation.norm() - 1.) > 1e-5) {
    throw std::runtime_error("Track boxes require a unit quaternion");
  }
  return rotation.normalized();
}

void SetOrientation(ReviewBox& box, const Eigen::Quaterniond& rotation)
{
  box.source_rotation = {rotation.x(), rotation.y(), rotation.z(), rotation.w()};
  const auto forward = rotation * Eigen::Vector3d::UnitX();
  box.yaw_deg = std::atan2(forward.y(), forward.x()) * kDegrees;
}

std::optional<Eigen::Isometry3d> PoseAt(const PoseSamples& poses, std::int64_t time)
{
  const auto after = poses.lower_bound(time);
  if (after != poses.end() && after->first == time) return after->second;
  if (after == poses.end() || after == poses.begin()) return std::nullopt;
  const auto before = std::prev(after);
  const auto span = after->first - before->first;
  if (span > kMaxPoseInterval || !before->second || !after->second) return std::nullopt;
  const auto fraction = double(time - before->first) / double(span);
  Eigen::Isometry3d result = Eigen::Isometry3d::Identity();
  const Eigen::Quaterniond first(before->second->linear()), last(after->second->linear());
  result.linear() = first.slerp(fraction, last).toRotationMatrix();
  result.translation() = (1. - fraction) * before->second->translation() + fraction * after->second->translation();
  return result;
}

void PrepareScanPoses(TrackReview& review)
{
  std::map<SceneClock, PoseSamples> poses;
  std::map<SceneClock, std::vector<std::int64_t>> intervals;
  std::map<SceneClock, std::int64_t> previous_time;
  for (const auto& frame : review.session->frames) {
    const SceneClock key{frame.scene, frame.timestamp_domain};
    if (frame.timestamp_ns && !frame.timestamp_domain.empty()) {
      const auto previous = previous_time.find(key);
      if (previous != previous_time.end() && *frame.timestamp_ns > previous->second) {
        intervals[key].push_back(*frame.timestamp_ns - previous->second);
      }
      previous_time[key] = *frame.timestamp_ns;
    }
    if (!frame.ego_timestamp_ns || !frame.world_from_lidar ||
        frame.timestamp_domain.empty() || frame.ego_timestamp_domain != frame.timestamp_domain) continue;
    const Eigen::Map<const Eigen::Matrix<double, 4, 4, Eigen::RowMajor>> matrix(frame.world_from_lidar->data());
    Eigen::Isometry3d transform = Eigen::Isometry3d::Identity();
    transform.linear() = Eigen::Quaterniond(matrix.topLeftCorner<3, 3>()).normalized().toRotationMatrix();
    transform.translation() = matrix.topRightCorner<3, 1>();
    auto [old, inserted] = poses[key].emplace(*frame.ego_timestamp_ns, transform);
    if (!inserted && old->second && !old->second->matrix().isApprox(transform.matrix(), 1e-7)) old->second.reset();
  }
  for (auto& [key, values] : intervals) {
    const auto mid = values.begin() + values.size() / 2;
    std::nth_element(values.begin(), mid, values.end());
    review.nominal_intervals_ns.emplace(key, static_cast<double>(*mid));
  }
  review.scan_poses.reserve(review.session->frames.size());
  for (const auto& frame : review.session->frames) {
    const auto samples = poses.find({frame.scene, frame.timestamp_domain});
    review.scan_poses.push_back(frame.timestamp_ns && samples != poses.end() ?
                                PoseAt(samples->second, *frame.timestamp_ns) : std::nullopt);
  }
}

std::size_t CaptureIndex(const PreparedSession& session, const FrameLookup& lookup, const std::string& scene,
                         const Json& entry)
{
  const auto found = lookup.find({scene, entry.at("frame").get<std::string>()});
  if (found == lookup.end()) throw std::runtime_error("A track frame does not belong to this recording");
  const auto& frame = session.frames[found->second];
  const auto& stamp = entry.at("timestamp_ns");
  if (!stamp.is_number_integer() || !frame.timestamp_ns || stamp.get<std::int64_t>() != *frame.timestamp_ns ||
      frame.timestamp_domain.empty() || entry.value("timestamp_domain", "") != frame.timestamp_domain) {
    throw std::runtime_error("A track observation has a different scan timestamp or clock");
  }
  return found->second;
}

TrackEvidence Evidence(const std::string& value)
{
  if (value == "observed") return TrackEvidence::Observed;
  if (value == "predicted_gap") return TrackEvidence::Predicted;
  if (value == "interpolated") return TrackEvidence::Interpolated;
  if (value == "camera_assisted") return TrackEvidence::CameraAssisted;
  throw std::runtime_error("Unknown track evidence: " + value);
}

ReviewTrack ReadTrack(TrackReview& review, const FrameLookup& lookup, const Json& input, bool revision)
{
  const auto& session = *review.session;
  ReviewTrack track;
  track.scene = input.at("scene").get<std::string>();
  track.id = Identifier(input.at("track_id"));
  track.profile = input.at("profile").get<std::string>();
  track.dataset_annotations = input.value("source", "") == "ground_truth";
  track.source_ids = input.value("source_track_ids", std::vector<std::string>{track.id});
  const auto& observations = input.at("observations");
  if (!observations.is_array() || track.scene.empty() || track.profile.empty() || track.source_ids.empty() ||
      std::any_of(track.source_ids.begin(), track.source_ids.end(), [](const auto& id){return id.empty();})) {
    throw std::runtime_error("Invalid track metadata");
  }

  std::map<std::string, std::size_t> classes;
  for (const auto& value : observations) {
    TrackObservation sample;
    sample.frame = CaptureIndex(session, lookup, track.scene, value);
    const auto& clock = session.frames[sample.frame].timestamp_domain;
    if (track.clock.empty()) track.clock = clock;
    if (track.clock != clock) throw std::runtime_error("A track crosses recording clocks");
    const auto geometry = value.find("box_lidar");
    if (geometry == value.end()) {
      ++review.missing_boxes;
      continue;
    }
    sample.source_id = value.value("source_track_id", track.id);
    sample.evidence = Evidence(value.at("evidence").get<std::string>());
    if (const auto score = value.find("confidence"); score != value.end() && score->is_number()) {
      const auto number = score->get<double>();
      if (std::isfinite(number) && number >= 0. && number <= 1.) sample.model_score = number;
    }
    if (const auto cameras = value.find("camera_support"); cameras != value.end()) {
      if (!cameras->is_array()) throw std::runtime_error("Invalid supporting camera list.");
      for (const auto& row : *cameras) {
        const auto channel = row.get<std::string>();
        const auto& views = session.frames[sample.frame].cameras;
        if (std::none_of(views.begin(), views.end(), [&](const auto& camera) { return camera.channel == channel; }))
          throw std::runtime_error("A track observation names an unavailable supporting camera.");
        if (std::find(sample.camera_support.begin(), sample.camera_support.end(), channel) == sample.camera_support.end())
          sample.camera_support.push_back(channel);
      }
    }
    if (sample.evidence == TrackEvidence::CameraAssisted) {
      const auto count = value.find("lidar_support");
      if (sample.camera_support.empty() || count == value.end() || !count->is_number_unsigned() || *count < 3)
        throw std::runtime_error("A camera-assisted label needs camera evidence and at least three LiDAR returns.");
      sample.lidar_support = count->get<std::size_t>();
      if (const auto recovery = value.find("recovery"); recovery != value.end()) {
        const auto method = recovery->at("method").get<std::string>();
        const auto& sweeps = recovery->at("sweeps");
        const auto iou = recovery->at("reprojection_iou").get<double>();
        if ((method != "single_scan" && method != "ego_aligned_pair" &&
             method != "ego_aligned_multi_sweep" && method != "subject_aligned") ||
            !sweeps.is_number_unsigned() || sweeps < 1 || sweeps > 4 || !std::isfinite(iou) || iou < .35 || iou > 1.) {
          throw std::runtime_error("Invalid recorded-sweep proposal evidence.");
        }
        if (const auto speed = recovery->find("speed_mps"); speed != recovery->end()) {
          const double meters_per_second = speed->get<double>();
          if (!std::isfinite(meters_per_second) || meters_per_second < 0. || meters_per_second > 3.500001)
            throw std::runtime_error("Invalid recorded-sweep pedestrian speed.");
        }
        if (const auto association = recovery->find("association"); association != recovery->end() &&
            *association != "motion" && *association != "motion_and_appearance")
          throw std::runtime_error("Invalid recorded pedestrian association.");
        sample.recovery = *recovery;
      }
    }
    sample.box.id = track.id;
    sample.box.label = value.at("class_name").get<std::string>();
    sample.box.center = geometry->at("center_m").get<std::array<double, 3>>();
    sample.box.size = geometry->at("size_m").get<std::array<double, 3>>();
    SetOrientation(sample.box, Quaternion(geometry->at("orientation_xyzw").get<std::array<double, 4>>()));
    if (!ValidReviewBox(sample.box) || sample.box.label.empty()) throw std::runtime_error("Invalid track box");
    if (sample.evidence == TrackEvidence::Interpolated) {
      if (!revision) throw std::runtime_error("Interpolated evidence belongs in a track review revision");
      const auto& anchors = value.at("anchors");
      if (!anchors.is_array() || anchors.size() != 2) throw std::runtime_error("Invalid interpolation anchors");
      sample.anchors = {CaptureIndex(session, lookup, track.scene, anchors[0]),
                        CaptureIndex(session, lookup, track.scene, anchors[1])};
      if ((*sample.anchors)[0] >= sample.frame || (*sample.anchors)[1] <= sample.frame) {
        throw std::runtime_error("Interpolation anchors must surround the pose");
      }
    }
    const auto state = revision ? value.value("state", "unreviewed") : "unreviewed";
    if (state == "accepted") sample.box.state = ReviewBox::State::Accepted;
    else if (state == "rejected") sample.box.state = ReviewBox::State::Rejected;
    else if (state != "unreviewed") throw std::runtime_error("Invalid track review decision");
    if (sample.evidence == TrackEvidence::Observed) ++classes[sample.box.label];
    track.observations.push_back(std::move(sample));
  }
  std::sort(track.observations.begin(), track.observations.end(), [](const auto& a, const auto& b){return a.frame < b.frame;});
  if (std::adjacent_find(track.observations.begin(), track.observations.end(),
      [](const auto& a, const auto& b){return a.frame == b.frame;}) != track.observations.end()) {
    throw std::runtime_error("A track has more than one box in a frame");
  }
  if (!track.observations.empty()) {
    track.label = classes.empty() ? track.observations.front().box.label :
      std::max_element(classes.begin(), classes.end(), [](const auto& a, const auto& b){return a.second < b.second;})->first;
  }
  return track;
}

bool Committed(const TrackObservation& point)
{
  return point.box.state != ReviewBox::State::Rejected &&
         (point.evidence == TrackEvidence::Observed || point.box.state == ReviewBox::State::Accepted);
}

int Priority(const TrackObservation& point)
{
  if (point.box.state == ReviewBox::State::Rejected) return 0;
  if (Committed(point)) return 3;
  return point.evidence == TrackEvidence::Predicted ? 1 : 2;
}

Json Capture(const SessionFrame& frame)
{
  return {{"frame", frame.token}, {"timestamp_ns", *frame.timestamp_ns}, {"timestamp_domain", frame.timestamp_domain}};
}

Json ObservationJson(const TrackObservation& observation, const PreparedSession& session)
{
  Json row = Capture(session.frames[observation.frame]);
  const auto& box = observation.box;
  row["box_lidar"] = {{"center_m", box.center}, {"size_m", box.size},
                      {"orientation_xyzw", ReviewBoxOrientation(box)}};
  row["source_track_id"] = observation.source_id;
  row["class_name"] = box.label;
  row["evidence"] = TrackEvidenceName(observation.evidence);
  row["state"] = box.state == ReviewBox::State::Accepted ? "accepted" :
                 box.state == ReviewBox::State::Rejected ? "rejected" : "unreviewed";
  if (observation.model_score) row["confidence"] = *observation.model_score;
  if (!observation.camera_support.empty()) row["camera_support"] = observation.camera_support;
  if (observation.lidar_support) row["lidar_support"] = observation.lidar_support;
  if (!observation.recovery.is_null()) row["recovery"] = observation.recovery;
  if (observation.anchors) {
    row["anchors"] = Json::array({Capture(session.frames[(*observation.anchors)[0]]),
                                 Capture(session.frames[(*observation.anchors)[1]])});
  }
  return row;
}

std::vector<std::size_t> FramesBetween(const TrackReview& review, const ReviewTrack& track,
                                       std::size_t first, std::size_t last)
{
  const auto nominal = review.nominal_intervals_ns.find({track.scene, track.clock});
  if (nominal == review.nominal_intervals_ns.end()) return {};
  const auto& frames = review.session->frames;
  std::vector<std::size_t> result;
  auto previous = *frames[first].timestamp_ns;
  for (auto index = first + 1; index <= last; ++index) {
    const auto& frame = frames[index];
    if (frame.scene != track.scene) continue;
    if (!frame.timestamp_ns || frame.timestamp_domain != track.clock || !review.scan_poses[index]) return {};
    const auto dt = *frame.timestamp_ns - previous;
    if (dt <= 0 || dt > 3. * nominal->second) return {};
    previous = *frame.timestamp_ns;
    if (index != last) result.push_back(index);
  }
  return result;
}
}

const char* TrackEvidenceName(TrackEvidence evidence)
{
  return evidence == TrackEvidence::Observed ? "observed" :
         evidence == TrackEvidence::Predicted ? "predicted_gap" :
         evidence == TrackEvidence::CameraAssisted ? "camera_assisted" : "interpolated";
}

std::filesystem::path LatestTrackReviewFile(const std::filesystem::path& revisions)
{
  std::filesystem::path latest;
  std::size_t highest = 0;
  std::error_code status;
  if (std::filesystem::is_directory(revisions, status)) {
    for (const auto& entry : std::filesystem::directory_iterator(revisions)) {
      const auto name = entry.path().filename().u8string();
      if (name.size() < 2 || name.front() != 'v') continue;
      std::size_t version{};
      const auto end = name.data() + name.size();
      const auto parsed = std::from_chars(name.data()+1, end, version);
      const auto file = entry.path() / "tracks.json";
      if (parsed.ec == std::errc{} && parsed.ptr == end && version > highest &&
          std::filesystem::is_regular_file(file, status)) {
        highest = version;
        latest = file;
      }
    }
  }
  return latest;
}

std::filesystem::path DefaultTrackReviewFile(const PreparedSession& session)
{
  const auto directory = session.manifest.parent_path();
  const auto latest = LatestTrackReviewFile(directory / "track-reviews");
  if (!latest.empty()) return latest;
  const auto original = directory / "tracklets.jsonl";
  std::error_code status;
  return std::filesystem::is_regular_file(original, status) ? original : std::filesystem::path{};
}

std::vector<std::string> TrackProfilesForScene(const std::filesystem::path& path, std::string_view scene)
{
  std::ifstream stream(path);
  if (!stream) throw std::runtime_error("Cannot open this track file. Choose another file.");
  std::set<std::string> names;
  const auto add = [&](const Json& row) {
    if (row.at("scene") != scene) return;
    const auto& name = row.at("profile").get_ref<const std::string&>();
    if (!name.empty() && name.find('\0') == std::string::npos) names.insert(name);
  };
  try {
    if (path.extension() == ".json") {
      const auto document = Json::parse(stream);
      if (document.at("type") != "ReviewedTracklets" || !document.at("tracks").is_array())
        throw std::runtime_error("Choose a saved track revision.");
      for (const auto& row : document.at("tracks")) add(row);
    } else {
      std::string line;
      while (std::getline(stream, line))
        if (line.find_first_not_of(" \t\r") != std::string::npos) add(Json::parse(line));
      if (stream.bad()) throw std::runtime_error("Could not read all tracker profiles.");
    }
  } catch (const Json::exception&) {
    throw std::runtime_error("Choose a tracklets JSONL file or a saved tracks.json revision.");
  }
  if (names.empty()) throw std::runtime_error("No tracks for " + std::string(scene) + ". Choose the matching recording.");
  return {names.begin(), names.end()};
}

std::filesystem::path SnapshotUnreviewedTracks(std::shared_ptr<const PreparedSession> session,
    const std::filesystem::path& source, const std::filesystem::path& runs)
{
  if (!session || runs.empty() || source.extension() != ".jsonl")
    throw std::runtime_error("Choose a recording and its original tracklets.jsonl file.");
  auto review = ReadTrackReview(std::move(session), source);
  // A processing input must never become the user's latest manual review.
  review.revision_root = runs / "object-inputs";
  return ExportTrackReview(review);
}

TrackReview ReadTrackReview(std::shared_ptr<const PreparedSession> session, const std::filesystem::path& path)
{
  std::ifstream stream(path);
  if (!stream) throw std::runtime_error("Cannot open tracklets: " + path.u8string());
  TrackReview review;
  review.session = std::move(session);
  review.source = std::filesystem::absolute(path);
  FrameLookup lookup;
  for (std::size_t index = 0; index < review.session->frames.size(); ++index) {
    const auto& frame = review.session->frames[index];
    lookup.emplace(FrameKey{frame.scene, frame.token}, index);
  }
  std::set<std::tuple<std::string, std::string, std::string>> unique_tracks;
  const auto append = [&](const Json& row, bool revision) {
    auto track = ReadTrack(review, lookup, row, revision);
    if (!unique_tracks.emplace(track.scene, track.profile, track.id).second) {
      throw std::runtime_error("Duplicate track ID in the same scene and profile");
    }
    if (!track.observations.empty()) review.tracks.push_back(std::move(track));
  };
  if (path.extension() == ".json") {
    const auto document = Json::parse(stream);
    if (document.value("type", "") != "ReviewedTracklets" || document.value("schema_version", 0) != 1) {
      throw std::runtime_error("Expected a ReviewedTracklets revision");
    }
    review.source = std::filesystem::u8path(document.at("source_tracklets").get<std::string>());
    const auto& tracks = document.at("tracks");
    if (!tracks.is_array()) throw std::runtime_error("A track revision must contain a track list");
    for (const auto& row : tracks) append(row, true);
  } else {
    std::size_t line_number{};
    std::string line;
    while (std::getline(stream, line)) {
      ++line_number;
      if (line.find_first_not_of(" \r\t") == std::string::npos) continue;
      try {
        append(Json::parse(line), false);
      } catch (const std::exception& problem) {
        throw std::runtime_error("Tracklets line " + std::to_string(line_number) + ": " + problem.what());
      }
    }
    if (stream.bad()) throw std::runtime_error("The tracklet file could not be read completely");
  }
  if (review.tracks.empty()) throw std::runtime_error("No tracklets with 3D box geometry were found");
  if (std::all_of(review.tracks.begin(), review.tracks.end(), [](const auto& track) {return track.dataset_annotations;})) {
    const auto directory = std::filesystem::absolute(path).parent_path();
    const auto parent = directory.parent_path();
    review.revision_root = path.extension() == ".json" && parent.filename() == "track-reviews" ?
                           parent : directory / "track-reviews";
  }
  PrepareScanPoses(review);
  return review;
}

std::array<TrackReviewLocation, 2> LocateTrackSwitch(const TrackReview& review, const TrackSwitchFocus& focus)
{
  const auto locate = [&](const std::string& source_id, std::size_t frame) {
    std::optional<TrackReviewLocation> joined;
    for (std::size_t index = 0; index < review.tracks.size(); ++index) {
      const auto& track = review.tracks[index];
      if (track.scene != focus.scene || track.profile != focus.profile ||
          std::find(track.source_ids.begin(), track.source_ids.end(), source_id) == track.source_ids.end()) continue;
      const auto point = std::lower_bound(track.observations.begin(), track.observations.end(), frame,
        [](const auto& row, auto value) { return row.frame < value; });
      if (point == track.observations.end() || point->frame != frame) continue;
      const TrackReviewLocation location{index, static_cast<std::size_t>(point - track.observations.begin())};
      if (point->source_id == source_id) return location;
      joined = location;
    }
    if (joined) return *joined;
    throw std::runtime_error("Track #" + source_id + " has no observation at scan " + std::to_string(frame + 1));
  };
  return {locate(focus.previous_id, focus.previous_frame), locate(focus.current_id, focus.current_frame)};
}

TrackReviewLocation LocateDatasetTrackObservation(const TrackReview& review, std::string_view id, std::size_t frame)
{
  const auto& scene = review.session->frames.at(frame).scene;
  for (std::size_t index = 0; index < review.tracks.size(); ++index) {
    const auto& track = review.tracks[index];
    if (!track.dataset_annotations || track.scene != scene || track.id != id) continue;
    const auto found = std::lower_bound(track.observations.begin(),track.observations.end(),frame,
      [](const auto& observation, auto value) { return observation.frame < value; });
    if (found != track.observations.end() && found->frame == frame)
      return {index,static_cast<std::size_t>(found - track.observations.begin())};
  }
  throw std::runtime_error("This dataset track has no annotation at the selected frame.");
}

std::optional<std::size_t> ConflictingTrackFrame(const ReviewTrack& first, const ReviewTrack& second)
{
  auto a = first.observations.begin(), b = second.observations.begin();
  while (a != first.observations.end() && b != second.observations.end()) {
    if (a->frame == b->frame) {
      if (Committed(*a) && Committed(*b)) return a->frame;
      ++a;
      ++b;
    } else if (a->frame < b->frame) {
      ++a;
    } else {
      ++b;
    }
  }
  return std::nullopt;
}

bool CanJoinTracks(const ReviewTrack& first, const ReviewTrack& second)
{
  return first.id != second.id && first.scene == second.scene && first.profile == second.profile &&
         first.dataset_annotations == second.dataset_annotations &&
         first.clock == second.clock && first.label == second.label && !ConflictingTrackFrame(first, second);
}

void JoinTracks(TrackReview& review, std::size_t target, std::size_t fragment)
{
  auto& first = review.tracks.at(target);
  const auto& second = review.tracks.at(fragment);
  if (!CanJoinTracks(first, second)) {
    throw std::runtime_error("Join requires one class, recording and tracker profile without overlapping observations");
  }
  std::map<std::size_t, TrackObservation> points;
  for (const auto* track : std::array<const ReviewTrack*, 2>{&first, &second}) {
    for (const auto& point : track->observations) {
      auto [old, inserted] = points.emplace(point.frame, point);
      if (!inserted && Priority(point) > Priority(old->second)) old->second = point;
    }
  }
  auto ids = first.source_ids;
  for (const auto& id : second.source_ids) {
    if (std::find(ids.begin(), ids.end(), id) == ids.end()) ids.push_back(id);
  }
  std::vector<TrackObservation> joined;
  joined.reserve(points.size());
  for (auto& [index, point] : points) joined.push_back(std::move(point));
  first.observations = std::move(joined);
  first.source_ids = std::move(ids);
  review.tracks.erase(review.tracks.begin() + static_cast<std::ptrdiff_t>(fragment));
}

std::size_t ProposeTrackGaps(const TrackReview& review, ReviewTrack& track, double max_gap_s)
{
  if (!std::isfinite(max_gap_s) || max_gap_s <= 0.) throw std::runtime_error("Use a positive gap duration");
  std::map<std::size_t, TrackObservation> updated;
  const TrackObservation* previous = nullptr;
  const auto& frames = review.session->frames;
  std::size_t count{};
  for (const auto& current : track.observations) {
    if (current.evidence != TrackEvidence::Observed || current.box.state == ReviewBox::State::Rejected) continue;
    const auto* start = std::exchange(previous, &current);
    if (!start || !review.scan_poses[start->frame] || !review.scan_poses[current.frame]) continue;
    const auto first_time = *frames[start->frame].timestamp_ns;
    const auto elapsed = *frames[current.frame].timestamp_ns - first_time;
    if (elapsed <= 0 || elapsed / kNanoseconds > max_gap_s) continue;
    const auto& first_pose = *review.scan_poses[start->frame];
    const auto& last_pose = *review.scan_poses[current.frame];
    const Eigen::Vector3d a = first_pose * Eigen::Map<const Eigen::Vector3d>(start->box.center.data());
    const Eigen::Vector3d b = last_pose * Eigen::Map<const Eigen::Vector3d>(current.box.center.data());
    const Eigen::Quaterniond first = Eigen::Quaterniond(first_pose.linear()) * Quaternion(ReviewBoxOrientation(start->box));
    const Eigen::Quaterniond last = Eigen::Quaterniond(last_pose.linear()) * Quaternion(ReviewBoxOrientation(current.box));
    for (const auto index : FramesBetween(review, track, start->frame, current.frame)) {
      const auto existing = std::lower_bound(track.observations.begin(), track.observations.end(), index,
          [](const auto& point, auto frame){return point.frame < frame;});
      if (existing != track.observations.end() && existing->frame == index &&
          (existing->evidence != TrackEvidence::Predicted || existing->box.state != ReviewBox::State::Pending)) continue;
      const double alpha = double(*frames[index].timestamp_ns - first_time) / double(elapsed);
      const Eigen::Isometry3d local = review.scan_poses[index]->inverse();
      const Eigen::Vector3d position = local * ((1.-alpha) * a + alpha * b);
      TrackObservation sample;
      sample.frame = index;
      sample.source_id = existing != track.observations.end() && existing->frame == index ? existing->source_id : track.id;
      sample.evidence = TrackEvidence::Interpolated;
      sample.anchors = {start->frame, current.frame};
      sample.box.id = track.id;
      sample.box.label = track.label;
      sample.box.center = {position.x(), position.y(), position.z()};
      for (std::size_t axis = 0; axis < 3; ++axis) {
        sample.box.size[axis] = (1.-alpha) * start->box.size[axis] + alpha * current.box.size[axis];
      }
      SetOrientation(sample.box, (Eigen::Quaterniond(local.linear()) * first.slerp(alpha,last)).normalized());
      updated.emplace(index, std::move(sample));
      ++count;
    }
  }
  if (!count) return 0;
  for (const auto& row : track.observations) updated.try_emplace(row.frame, row);
  std::vector<TrackObservation> replacement;
  replacement.reserve(updated.size());
  for (auto& [index, point] : updated) replacement.push_back(std::move(point));
  track.observations = std::move(replacement);
  return count;
}

std::size_t AddCameraAssistedTracks(TrackReview& review, const std::filesystem::path& source)
{
  constexpr std::string_view draft_prefix = "pedestrian-draft-";
  auto stem = source.stem().u8string();
  constexpr std::string_view clip_suffix = "-clip";
  if (stem.size() >= clip_suffix.size() &&
      stem.compare(stem.size() - clip_suffix.size(), clip_suffix.size(), clip_suffix) == 0)
    stem.resize(stem.size() - clip_suffix.size());
  const bool draft = source.extension() == ".jsonl" && stem.size() > draft_prefix.size() &&
      stem.compare(0, draft_prefix.size(), draft_prefix) == 0 &&
      stem.find_first_not_of("0123456789", draft_prefix.size()) == std::string::npos;
  if ((source.filename() != kCameraAssistedTracklets && !draft) ||
      !std::filesystem::equivalent(source.parent_path(), review.source.parent_path()))
    throw std::runtime_error("Choose the camera-assisted proposals from this driving analysis.");
  auto proposals = ReadTrackReview(review.session, source);
  if (std::any_of(proposals.tracks.begin(), proposals.tracks.end(), [](const auto& track) {
        return track.dataset_annotations || std::any_of(track.observations.begin(), track.observations.end(),
            [](const auto& sample) { return sample.evidence != TrackEvidence::CameraAssisted; });
      })) throw std::runtime_error("Choose the camera-assisted proposals from this driving analysis.");
  std::size_t added{};
  for (auto& candidate : proposals.tracks) {
    const auto matches = [&](const auto& track) {
      return track.scene == candidate.scene && track.profile == candidate.profile &&
             (track.id == candidate.id || std::find(track.source_ids.begin(), track.source_ids.end(), candidate.id) != track.source_ids.end());
    };
    const auto first = std::find_if(review.tracks.begin(), review.tracks.end(), matches);
    if (first == review.tracks.end()) {
      added += candidate.observations.size();
      review.tracks.push_back(std::move(candidate));
      continue;
    }
    if (std::any_of(std::next(first), review.tracks.end(), matches)) continue;
    for (auto& proposal : candidate.observations) {
      const auto position = std::lower_bound(first->observations.begin(), first->observations.end(), proposal.frame,
          [](const auto& existing, auto index) { return existing.frame < index; });
      if (position != first->observations.end() && position->frame == proposal.frame) continue;
      proposal.box.id = first->id;
      first->observations.insert(position, std::move(proposal));
      ++added;
    }
  }
  return added;
}

TrackClipAttachment AttachPedestrianClip(TrackReview& review, std::string_view source_id, const TrackClipFocus& clip)
{
  const auto& linked_id = clip.linked_id;
  if (linked_id.empty()) return TrackClipAttachment::Unlinked;
  const auto matches = [](const ReviewTrack& track, std::string_view id) {
    return track.id == id || std::find(track.source_ids.begin(), track.source_ids.end(), id) != track.source_ids.end();
  };
  const auto source = std::find_if(review.tracks.begin(), review.tracks.end(),
                                   [&](const auto& track) { return matches(track, source_id); });
  if (source == review.tracks.end() || source->label != "pedestrian") return TrackClipAttachment::Unlinked;
  if (matches(*source, linked_id)) return TrackClipAttachment::AlreadyLinked;
  if (source->id != source_id) return TrackClipAttachment::Unlinked;
  const auto same_recording = [&](const auto& track) {
    return track.scene == source->scene && track.profile == source->profile && matches(track, linked_id);
  };
  const auto target = std::find_if(review.tracks.begin(), review.tracks.end(), same_recording);
  if (target == review.tracks.end()) {
    if (!std::all_of(clip.measured_frames.begin(), clip.measured_frames.end(), [&](auto frame) {
          return std::any_of(source->observations.begin(), source->observations.end(),
                             [&](const auto& row) { return row.frame == frame; });
        })) return TrackClipAttachment::Unlinked;
    source->id = linked_id;
    for (auto& row : source->observations) row.box.id = linked_id;
    return TrackClipAttachment::Attached;
  }
  if (std::any_of(std::next(target), review.tracks.end(), same_recording) || !CanJoinTracks(*target, *source))
    return TrackClipAttachment::Unlinked;
  std::set<std::size_t> duplicates;
  for (const auto& row : source->observations) {
    const auto at = std::lower_bound(target->observations.begin(), target->observations.end(), row.frame,
                                     [](const auto& point, auto frame) { return point.frame < frame; });
    if (at == target->observations.end() || at->frame != row.frame) continue;
    if (row.box.state != ReviewBox::State::Pending || row.source_id != at->source_id ||
        !std::binary_search(clip.measured_frames.begin(), clip.measured_frames.end(), row.frame))
      return TrackClipAttachment::Unlinked;
    duplicates.insert(row.frame);
  }
  source->observations.erase(std::remove_if(source->observations.begin(), source->observations.end(),
      [&](const auto& row) { return duplicates.count(row.frame); }), source->observations.end());
  JoinTracks(review, std::size_t(target - review.tracks.begin()), std::size_t(source - review.tracks.begin()));
  return TrackClipAttachment::Attached;
}

std::size_t AcceptPedestrianClip(ReviewTrack& track, std::string_view source_id, const TrackClipFocus& clip)
{
  const bool linked = !clip.linked_id.empty() &&
      (track.id == clip.linked_id || std::find(track.source_ids.begin(), track.source_ids.end(), clip.linked_id) != track.source_ids.end());
  std::size_t count{};
  for (auto& row : track.observations) {
    if (row.box.state != ReviewBox::State::Pending || !ValidReviewBox(row.box)) continue;
    const bool proposed = row.source_id == source_id && row.evidence == TrackEvidence::CameraAssisted &&
        std::binary_search(clip.proposed_frames.begin(), clip.proposed_frames.end(), row.frame);
    const bool measured = linked && (row.evidence == TrackEvidence::Observed || row.evidence == TrackEvidence::CameraAssisted) &&
        std::binary_search(clip.measured_frames.begin(), clip.measured_frames.end(), row.frame);
    if (!proposed && !measured) continue;
    row.box.state = ReviewBox::State::Accepted;
    ++count;
  }
  return count;
}

std::optional<std::size_t> NextCameraHandoff(const ReviewTrack& track, std::size_t observation)
{
  if (observation >= track.observations.size()) return {};
  const auto* previous = &track.observations[observation].camera_support;
  for (auto i = observation + 1; i < track.observations.size(); ++i) {
    const auto& cameras = track.observations[i].camera_support;
    if (cameras.empty()) continue;
    if (!previous->empty() && !std::is_permutation(previous->begin(), previous->end(), cameras.begin(), cameras.end()))
      return i;
    previous = &cameras;
  }
  return {};
}

std::filesystem::path ExportApprovedTrackLabels(const std::filesystem::path& revision)
{
  std::ifstream input(revision);
  const auto saved = Json::parse(input);
  const auto& labels = saved.at("accepted_labels");
  if (saved.at("type") != "ReviewedTracklets" || saved.at("schema_version") != 1 ||
      !labels.is_array() || labels.empty() ||
      std::any_of(labels.begin(), labels.end(), [](const auto& row) { return row.at("state") != "accepted"; }))
    throw std::runtime_error("Save a revision with approved boxes before exporting.");
  return WriteVersionedReview(revision.parent_path() / "exports", "approved.json",
      {{"type", "ApprovedTrackLabels"}, {"schema_version", 1}, {"revision", saved.at("version")},
       {"recording", saved.at("recording")}, {"source_tracklets", saved.at("source_tracklets")},
       {"units", saved.at("units")}, {"frame_id", saved.at("frame_id")}, {"accepted_labels", labels}});
}

std::filesystem::path ExportTrackReview(const TrackReview& review)
{
  Json tracks = Json::array();
  Json accepted = Json::array();
  for (const auto& track : review.tracks) {
    Json points = Json::array();
    for (const auto& point : track.observations) {
      if (!ValidReviewBox(point.box) || point.box.label.empty()) throw std::runtime_error("Invalid 3D box in review");
      auto row = ObservationJson(point, *review.session);
      if (point.box.state == ReviewBox::State::Accepted) {
        auto label = row;
        label["scene"] = track.scene;
        label["profile"] = track.profile;
        label["track_id"] = track.id;
        accepted.push_back(std::move(label));
      }
      points.push_back(std::move(row));
    }
    tracks.push_back({{"scene", track.scene}, {"track_id", track.id}, {"profile", track.profile},
                      {"source_track_ids", track.source_ids}, {"observations", std::move(points)}});
    if (track.dataset_annotations) tracks.back()["source"] = "ground_truth";
  }
  const auto revisions = review.revision_root.empty() ? review.session->manifest.parent_path() / "track-reviews" :
                                                       review.revision_root;
  return WriteVersionedReview(revisions, "tracks.json",
      {{"schema_version", 1}, {"type", "ReviewedTracklets"}, {"source_tracklets", review.source.u8string()},
       {"recording", review.session->manifest.u8string()}, {"units", "meters"}, {"frame_id", "lidar_flu"},
       {"tracks", std::move(tracks)}, {"accepted_labels", std::move(accepted)}});
}
}
