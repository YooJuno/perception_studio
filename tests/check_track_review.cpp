#include "track_review.hpp"
#include "review_camera_selection.hpp"
#include "driving_track_history.hpp"
#include "track_world_path.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>

using namespace perception;
using Json = nlohmann::json;

namespace {
void Check(bool condition, const char* message)
{
  if (!condition) throw std::runtime_error(message);
}

struct TestDirectory {
  std::filesystem::path path;
  TestDirectory() {
    const auto nonce = std::chrono::steady_clock::now().time_since_epoch().count();
    path = std::filesystem::temp_directory_path() / ("perception-track-review-" + std::to_string(nonce));
    Check(std::filesystem::create_directory(path), "Cannot set up track review test directory");
  }
  ~TestDirectory() {
    std::error_code error;
    std::filesystem::remove_all(path, error);
  }
};

constexpr std::array<std::int64_t, 8> kTime{
    0, 100'000'000, 200'000'000, 300'000'000, 400'000'000, 500'000'000, 2'000'000'000, 2'100'000'000};

void MakeManifest(const std::filesystem::path& file)
{
  std::ofstream stream(file);
  for (std::size_t frame = 0; frame < kTime.size(); ++frame) {
    const double x = static_cast<double>(frame);
    const Json pose = {{1, 0, 0, x}, {0, 1, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 1}};
    stream << Json{{"scene", "street"}, {"frame", std::to_string(frame)}, {"lidar", "sample.bin"},
                   {"timestamp_ns", kTime[frame]}, {"timestamp_domain", "clock"}, {"ego_timestamp_ns", kTime[frame]},
                   {"world_from_lidar", pose}, {"cameras", Json::array()}}.dump() << '\n';
  }
}

Json Sample(std::size_t frame, double yaw, bool predicted = false)
{
  constexpr double kHalfRad = .008726646259971647;
  const auto x = predicted ? 99. : 10. + frame;
  return {{"frame", std::to_string(frame)}, {"timestamp_ns", kTime[frame]}, {"timestamp_domain", "clock"},
          {"evidence", predicted ? "predicted_gap" : "observed"}, {"class_name", "car"},
          {"box_lidar", {{"center_m", {x, 0., 0.}}, {"size_m", {4., 2., 1.6}},
                         {"orientation_xyzw", {0., 0., std::sin(yaw*kHalfRad), std::cos(yaw*kHalfRad)}}}}};
}

Json Track(const char* id, Json samples)
{
  return {{"track_id", id}, {"scene", "street"}, {"profile", "studio"}, {"observations", std::move(samples)}};
}

const TrackObservation& ByFrame(const ReviewTrack& track, std::size_t frame)
{
  const auto point = std::find_if(track.observations.begin(), track.observations.end(),
                                  [&](const auto& entry){return entry.frame == frame;});
  Check(point != track.observations.end(), "A recorded frame was lost");
  return *point;
}
}

int main(int argc, char** argv)
{
  if (argc == 4) {
    const auto recording = std::make_shared<const PreparedSession>(ReadPreparedSession(std::filesystem::u8path(argv[1])));
    const auto snapshot = SnapshotUnreviewedTracks(recording, std::filesystem::u8path(argv[2]), std::filesystem::u8path(argv[3]));
    Check(Json::parse(std::ifstream(snapshot)).at("accepted_labels").empty(), "Snapshot contains approved boxes");
    std::cout << snapshot.u8string() << '\n';
    return 0;
  }
  const TestDirectory directory;
  const auto manifest = directory.path / "frames.jsonl";
  const auto source = directory.path / "tracklets.jsonl";
  {
    DrivingTrackHistory track;
    track.Append(1, TrackSample::Fused);
    track.Append(2, TrackSample::Fused);
    track.Append(3, TrackSample::Predicted);
    track.Append(6, TrackSample::Lidar);
    track.Append(8, TrackSample::Fused);
    track.Append(9, TrackSample::Predicted);
    Check(track.intervals.size() == 7 && track.intervals[0].last == 2 &&
          track.intervals[2].sample == TrackSample::Missing &&
          track.intervals[2].first == 4 && track.intervals[2].last == 5, "Keep a sparse observation timeline");
    Check(track.gaps == std::vector<std::size_t>{3, 7}, "Join adjacent predicted and missing frames into a single gap");
    Check(track.Gap(2, true) == 3 && track.Gap(3, true) == 7 && track.Gap(7, false) == 3 &&
          !track.Gap(7, true) && !track.Gap(3, false), "Gap navigation must advance without wrapping");
    Check(track.Observed(2) && track.Observed(6) && !track.Observed(0) && !track.Observed(3) &&
          !track.Observed(4) && !track.Observed(9) && !track.Observed(10), "Use measured track samples only");
    for (std::size_t i = 3; i <= 5; ++i)
      Check(track.Observation(i, false) == 2 && track.Observation(i, true) == 6,
            "Find both observations around a combined prediction and missing interval");
    Check(!track.Observation(0, false) && track.Observation(0, true) == 1 &&
          track.Observation(1, true) == 2 && track.Observation(2, false) == 1 &&
          track.Observation(9, false) == 8 && !track.Observation(9, true) &&
          track.Observation(21, false) == 8 && !track.Observation(21, true),
          "Find observations inside and beyond a track without wrapping");
    bool duplicate = false;
    try { track.Append(9, TrackSample::Fused); } catch (const std::runtime_error&) { duplicate = true; }
    Check(duplicate, "Reject duplicate track observations for the same frame");
  }
  MakeManifest(manifest);
  {
    SessionCamera camera;
    camera.channel = "front";
    camera.image = manifest;
    camera.calibration = MetadataState::Available;
    camera.geometry = SessionCameraGeometry{{100,0,100, 0,100,60, 0,0,1},
        {1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1}, {200,120}};
    SessionFrame frame;
    frame.cameras = {camera, camera, camera};
    frame.cameras[1].channel = "right";
    frame.cameras[2].channel = "absent";
    frame.cameras[2].image = directory.path / "missing.png";
    ReviewBox box{};
    box.center = {0., 0., 10.};
    box.size = {2., 2., 2.};
    box.source_rotation = {0.,0.,0.,1.};
    const auto& lens = *frame.cameras[0].geometry;
    Check(std::abs(ReviewBoxDepth(box, lens, 100., 60.).value() - 9.) < 1.e-7,
          "An image ray first hits the near face");
    auto nearer = box;
    nearer.center[2] = 6.;
    Check(ReviewBoxDepth(nearer, lens, 100., 60.).value() < ReviewBoxDepth(box, lens, 100., 60.).value(),
          "Overlapping boxes can be selected in depth order");
    auto turned = box;
    turned.yaw_deg = 45.;
    Check(!ReviewBoxDepth(turned, lens, 112., 72.) && ReviewBoxDepth(turned, lens, 112., 60.),
          "The empty corner of a projected rectangle is outside the rotated cuboid");
    auto shifted = lens;
    shifted.camera_from_lidar[3] = 2.;
    Check(!ReviewBoxDepth(box, shifted, 100., 60.) && ReviewBoxDepth(box, shifted, 120., 60.) &&
          !ReviewBoxDepth(box, shifted, -1., 0.), "Camera translation and image boundaries affect picking");
    shifted.intrinsics = {};
    Check(!ReviewBoxDepth(box, shifted, 120., 60.), "Singular calibration cannot pick a box");
    const auto focus = BestProjectedView(frame, box, "right");
    Check(focus.camera == &frame.cameras[1], "Prefer a comparable requested camera");
    const auto& bounds = focus.normalized_bounds;
    Check(std::abs(bounds[0] - 4.f / 9.f) < 1.e-5 && std::abs(bounds[1] - (0.5f - 10.f / 108.f)) < 1.e-5 &&
          std::abs(bounds[0] + bounds[2] - 1.f) < 1.e-5 && std::abs(bounds[1] + bounds[3] - 1.f) < 1.e-5,
          "Use calibrated image dimensions for normalized zoom bounds");
    Check(ProjectedCamera(frame, box, "absent") == &frame.cameras[0], "Skip missing camera files");
    frame.cameras[1].geometry->camera_from_lidar[3] = 10.7;
    Check(ProjectedCamera(frame, box, "right") == &frame.cameras[0], "Prefer a full view over a clipped projection");
    box.center[2] = -10.;
    Check(!ProjectedCamera(frame, box), "Do not suggest a camera behind the object");
    Check(!ReviewBoxDepth(box, lens, 100., 60.), "Do not select objects behind the camera");
  }
  {
    std::ofstream stream(source);
    stream << Track("1", {Sample(0, 179), Sample(1, 179), Sample(2, 0, true)}).dump() << '\n';
    stream << Track("7", {Sample(4, -179), Sample(5, -179), Sample(7, -179)}).dump() << '\n';
    stream << Track("9", {Sample(1, 0)}).dump() << '\n';
  }

  const auto session = std::make_shared<const PreparedSession>(ReadPreparedSession(manifest));
  const auto profiles = directory.path / "profiles.jsonl";
  {
    std::ofstream file(profiles);
    for (const auto name : {"studio", "fast", "studio"})
      file << Json{{"scene", "street"}, {"profile", name}}.dump() << '\n';
    file << Json{{"scene", "elsewhere"}, {"profile", "different"}}.dump() << '\n';
  }
  Check(TrackProfilesForScene(profiles, "street") == std::vector<std::string>{"fast", "studio"},
        "Tracker choices must be scene-specific and unique");
  bool missing = false;
  try { TrackProfilesForScene(profiles, "missing"); } catch (const std::runtime_error&) { missing = true; }
  Check(missing, "A mismatched scene must not show a usable profile");
  const auto snapshot = SnapshotUnreviewedTracks(session, source, directory.path / "runs");
  const auto input = Json::parse(std::ifstream(snapshot));
  Check(input.at("accepted_labels").empty() && input.at("source_tracklets") == source.u8string() &&
        input.at("tracks").at(0).at("observations").at(2).at("evidence") == "predicted_gap" &&
        TrackProfilesForScene(snapshot, "street") == std::vector<std::string>{"studio"},
        "Processing must preserve predictions without approving or publishing a review");
  auto review = ReadTrackReview(session, source);
  Check(review.tracks.size() == 3, "Both fragments and the overlapping track are required");
  {
    TrackReview clips;
    auto detected = review.tracks.front();
    detected.id = "walker";
    detected.source_ids = {detected.id};
    detected.label = "pedestrian";
    auto proposed = detected;
    proposed.id = "pedestrian-draft-4";
    proposed.source_ids = {proposed.id};
    detected.observations[1].box.state = ReviewBox::State::Rejected;
    proposed.observations.erase(proposed.observations.begin());
    proposed.observations[0].source_id = detected.observations[1].source_id;
    proposed.observations[0].evidence = TrackEvidence::CameraAssisted;
    proposed.observations[0].box.state = ReviewBox::State::Pending;
    proposed.observations[1].frame = 3;
    proposed.observations[1].source_id = proposed.id;
    proposed.observations[1].evidence = TrackEvidence::CameraAssisted;
    clips.tracks = {detected, proposed};
    const TrackClipFocus focus{"walker", {3}, {1}, {{2, "no_observation"}}, true};
    Check(AttachPedestrianClip(clips, proposed.id, focus) == TrackClipAttachment::Attached &&
          clips.tracks.size() == 1, "A clip should keep the existing pedestrian ID");
    Check(AttachPedestrianClip(clips, proposed.id, focus) == TrackClipAttachment::AlreadyLinked,
          "Reopening a clip should keep the selected ID");
    auto& joined = clips.tracks.front();
    Check(AcceptPedestrianClip(joined, proposed.id, focus) == 1 &&
          ByFrame(joined, 0).box.state == ReviewBox::State::Pending &&
          ByFrame(joined, 1).box.state == ReviewBox::State::Rejected &&
          ByFrame(joined, 2).box.state == ReviewBox::State::Pending &&
          ByFrame(joined, 3).box.state == ReviewBox::State::Accepted,
          "Accept pending clip boxes while keeping existing decisions and other frames");
    proposed.observations[0].source_id = "different";
    clips.tracks = {detected, proposed};
    Check(AttachPedestrianClip(clips, proposed.id, focus) == TrackClipAttachment::Unlinked &&
          clips.tracks.size() == 2, "A conflict with a different source needs review");
  }
  const auto observed_path = BuildWorldTrackPath(review,review.tracks[0]);
  const auto local_speed = WorldTrackSpeedAt(observed_path,1);
  Check(observed_path.points.size() == 2 && std::abs(observed_path.traveled_m - 2.) < 1e-9 &&
        local_speed && std::abs(*local_speed - 20.) < 1e-9 && !WorldTrackSpeedAt(observed_path,2),
        "World motion must account for the scan pose and skip predicted observations");
  const auto csv = WorldTrackCsv(review,review.tracks[0],observed_path);
  Check(csv.find("world_x_m,world_y_m,elapsed_s,local_speed_m_s") != std::string::npos &&
        csv.find(",1,\"0\",0,\"clock\",1,10,0,0,") != std::string::npos &&
        std::count(csv.begin(),csv.end(),'\n') == 3,
        "Trajectory CSV must keep absolute world coordinates, timestamp, and observed rows only");
  auto interrupted = review.tracks[1];
  const auto gap = BuildWorldTrackPath(review,interrupted);
  Check(gap.points.size() == 3 && gap.points[1].connected && !gap.points[2].connected && !WorldTrackSpeedAt(gap,2),
        "World motion must leave a break across a recording gap");
  interrupted.observations[1].box.state = ReviewBox::State::Rejected;
  const auto rejected = BuildWorldTrackPath(review,interrupted);
  Check(rejected.points.size() == 2 && !rejected.points.back().connected && rejected.connected_seconds == 0.,
        "A rejected detection must leave a break in the observed path");
  Check(DefaultTrackReviewFile(*session) == source, "The default source file could not be found");
  Check(!CanJoinTracks(review.tracks[0], review.tracks[2]), "Simultaneous detections must not be merged");
  Check(ConflictingTrackFrame(review.tracks[0], review.tracks[2]) == 1, "Expected the overlapping scan");
  auto resolved_conflict = review;
  resolved_conflict.tracks[2].observations.front().box.state = ReviewBox::State::Rejected;
  JoinTracks(resolved_conflict, 0, 2);
  Check(ByFrame(resolved_conflict.tracks[0], 1).source_id == "1" &&
        ByFrame(resolved_conflict.tracks[0], 1).box.state != ReviewBox::State::Rejected,
        "The rejected observation must not replace the remaining detection");

  const TrackSwitchFocus focus{"street", "studio", "1", "7", 1, 4};
  const auto before = LocateTrackSwitch(review, focus);
  Check(before[0].track == 0 && before[0].observation == 1 &&
        before[1].track == 1 && before[1].observation == 0,
        "ID switches must open the two exact observations");
  JoinTracks(review, 0, 1);
  Check(review.tracks.size() == 2 && review.tracks[0].source_ids == std::vector<std::string>{"1", "7"},
        "The primary ID and both source IDs must survive the merge");

  auto missing_pose = review;
  missing_pose.scan_poses[3].reset();
  Check(ProposeTrackGaps(missing_pose, missing_pose.tracks[0], 5.) == 0,
        "A proposal crossed a missing ego pose");
  Check(ProposeTrackGaps(review, review.tracks[0], 5.) == 2,
        "Expected proposals at frames 2 and 3 only");
  auto& track = review.tracks[0];
  const auto& interpolated = ByFrame(track, 2);
  Check(interpolated.evidence == TrackEvidence::Interpolated &&
        interpolated.box.state == ReviewBox::State::Pending &&
        interpolated.anchors == std::optional<std::array<std::size_t, 2>>{{1, 4}},
        "Interpolated geometry must retain both anchors and await review");
  Check(std::abs(interpolated.box.center[0] - 12.) < 1e-8, "The moving LiDAR frame was ignored");
  Check(std::abs(interpolated.box.yaw_deg) > 179., "Interpolation must take the short path across ±180 degrees");
  Check(std::none_of(track.observations.begin(), track.observations.end(),
      [](const auto& row){return row.frame == 6;}), "A proposal crossed a recording gap");
  auto point = std::find_if(track.observations.begin(), track.observations.end(),
                            [](const auto& row){return row.frame == 2;});
  point->box.state = ReviewBox::State::Accepted;
  const auto first = ExportTrackReview(review);
  const auto second = ExportTrackReview(review);
  Check(first.parent_path().filename() == "v1" && second.parent_path().filename() == "v2",
        "Export must create sequential immutable revisions");
  Check(DefaultTrackReviewFile(*session) == second && std::filesystem::is_regular_file(first),
        "Unable to resume the newest revision");
  std::ifstream exported(second);
  const auto saved = Json::parse(exported);
  Check(saved.at("accepted_labels").size() == 1 &&
        saved.at("accepted_labels")[0].at("evidence") == "interpolated",
        "A saved review must include approved evidence only as training labels");
  {
    const auto path = ExportApprovedTrackLabels(second);
    std::ifstream stream(path);
    const auto approved = Json::parse(stream);
    Check(!approved.contains("tracks") && approved.at("accepted_labels") == saved.at("accepted_labels") &&
          approved.at("revision") == 2, "Only approved labels from the selected revision may leave Scene");
    ReviewTrack example;
    example.observations.resize(5);
    example.observations[0].camera_support = {"left", "front"};
    example.observations[2].camera_support = {"front", "left"};
    example.observations[4].camera_support = {"front"};
    Check(NextCameraHandoff(example, 0) == 4 && NextCameraHandoff(example, 1) == 4 &&
          !NextCameraHandoff(example, 4) && !NextCameraHandoff(example, 5),
          "Camera changes ignore missing observations and differences in camera order");
  }
  const auto reopened = ReadTrackReview(session, second);
  Check(ByFrame(reopened.tracks[0], 2).box.state == ReviewBox::State::Accepted,
        "Approvals must survive reopening");
  const auto joined = LocateTrackSwitch(reopened, focus);
  Check(joined[0].track == joined[1].track && reopened.tracks[joined[0].track].id == "1",
        "The original ID switch should locate both observations after re-opening the merged track");
  auto scoped = reopened;
  scoped.revision_root = directory.path / "evaluation" / "review-revisions";
  const auto scoped_revision = ExportTrackReview(scoped);
  Check(LatestTrackReviewFile(scoped.revision_root) == scoped_revision && DefaultTrackReviewFile(*session) == second,
        "A tracking evaluation revision should stay under its run");

  auto assisted_review = reopened;
  auto cameras_session = std::make_shared<PreparedSession>(*session);
  SessionCamera camera;
  camera.channel = "front";
  for (const auto index : {2, 5, 6}) cameras_session->frames[index].cameras.push_back(camera);
  assisted_review.session = cameras_session;
  assisted_review.revision_root = directory.path / "assisted-revisions";
  const auto candidate_file = directory.path / kCameraAssistedTracklets;
  const auto assisted_sample = [](std::size_t index) {
    auto row = Sample(index, 0);
    row["evidence"] = "camera_assisted";
    row["camera_support"] = {"front"};
    row["lidar_support"] = 8;
    return row;
  };
  {
    std::ofstream candidates(candidate_file);
    candidates << Track("7", {assisted_sample(2), assisted_sample(6)}).dump() << '\n';
    candidates << Track("9", {assisted_sample(5)}).dump() << '\n';
  }
  Check(AddCameraAssistedTracks(assisted_review, candidate_file) == 2 &&
        AddCameraAssistedTracks(assisted_review, candidate_file) == 0,
        "Camera-assisted proposals must use merged source IDs and avoid duplicate frames");
  const auto& proposal = ByFrame(assisted_review.tracks[0], 6);
  Check(proposal.box.id == "1" && proposal.lidar_support == 8 && proposal.box.state == ReviewBox::State::Pending &&
        ByFrame(assisted_review.tracks[0], 2).box.state == ReviewBox::State::Accepted,
        "Adding proposals must preserve approvals and keep new boxes unreviewed");
  const auto assisted_revision = ExportTrackReview(assisted_review);
  Check(Json::parse(std::ifstream(assisted_revision)).at("accepted_labels").size() == 1,
        "Pending camera-assisted boxes must stay out of exported labels");
  const auto restored = ReadTrackReview(cameras_session, assisted_revision);
  Check(ByFrame(restored.tracks[0], 6).evidence == TrackEvidence::CameraAssisted &&
        ByFrame(restored.tracks[0], 6).lidar_support == 8, "Camera-assisted evidence must survive reopening");

  const auto reference_path = directory.path / "labels" / "street" / "tracklets.jsonl";
  std::filesystem::create_directories(reference_path.parent_path());
  auto reference_track = Track("reference", {Sample(0, 0)});
  reference_track["source"] = "ground_truth";
  std::ofstream(reference_path) << reference_track.dump() << '\n';
  const auto reference = ReadTrackReview(session, reference_path);
  Check(reference.tracks.front().dataset_annotations, "Dataset track provenance was lost");
  const auto observation = LocateDatasetTrackObservation(reference,"reference",0);
  Check(observation.track == 0 && observation.observation == 0, "The selected dataset track must open at the exact scan");
  bool absent_annotation = false;
  try { LocateDatasetTrackObservation(reference,"reference",1); }
  catch (const std::runtime_error&) { absent_annotation = true; }
  Check(absent_annotation,"A missing track observation must not open a different scan or object");
  const auto reference_revision = ExportTrackReview(reference);
  const auto reopened_reference = ReadTrackReview(session, reference_revision);
  Check(reopened_reference.tracks.front().dataset_annotations &&
        reopened_reference.revision_root == reference_path.parent_path() / "track-reviews" &&
        DefaultTrackReviewFile(*session) == second, "Reference and detection revisions must remain independent");

  auto stale = Sample(0, 0);
  stale["timestamp_ns"] = 1;
  const auto other_file = directory.path / "stale.jsonl";
  std::ofstream(other_file) << Track("1", {stale}).dump() << '\n';
  try {
    ReadTrackReview(session, other_file);
  } catch (const std::exception& problem) {
    Check(std::string(problem.what()).find("different scan timestamp") != std::string::npos,
          "Expected a source timestamp mismatch");
    return 0;
  }
  throw std::runtime_error("A tracklet with a wrong capture timestamp was accepted");
}
