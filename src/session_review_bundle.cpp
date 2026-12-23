#include "session_review_bundle.hpp"
#include "content_digest.hpp"
#include "road_label_results.hpp"
#include "session_labels.hpp"
#include "track_review.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <set>
#include <stdexcept>

namespace perception {
namespace {
namespace fs = std::filesystem;
using Json = nlohmann::json;

Json ReadDetectorRun(const PreparedSession& session, const fs::path& labels, std::string_view scene,
                     const fs::path& track_revision)
{
  if (labels.filename() == "auto-labels") {
    if (track_revision.empty()) throw std::runtime_error("Save a track revision before exporting auto labels.");
    std::ifstream input(labels.parent_path() / "report.json", std::ios::binary);
    std::ifstream recording(session.manifest, std::ios::binary);
    if (!input || !recording) throw std::runtime_error("The driving analysis or its recording is missing.");
    auto run = Json::parse(input);
    const std::string contents{std::istreambuf_iterator<char>(recording), std::istreambuf_iterator<char>()};
    const auto frames = std::count_if(session.frames.begin(), session.frames.end(), [&](const auto& frame) {
      return frame.scene == scene && frame.dataset == "nuscenes";
    });
    if (recording.bad() || run.at("type") != "DrivingPerception" || run.at("schema_version") != 1 ||
        run.at("scene") != scene || run.at("dataset") != "nuscenes" || frames == 0 || run.at("frames") != frames ||
        run.at("manifest_sha256") != ContentSha256(contents) || run.at("camera_model").get<std::string>().empty()) {
      throw std::runtime_error("The driving analysis belongs to a different scene or recording.");
    }
    run["model"] = run.at("camera_model");
    return run;
  }
  const auto summary = labels.parent_path() / "summary.json";
  std::ifstream input(summary);
  if (labels.filename() != "labels" || !input) throw std::runtime_error("Choose the labels folder of a completed nuScenes detector run.");
  auto run = Json::parse(input);
  std::error_code error;
  if (run.at("type") != "NuScenesSceneDetection" || run.at("version") != 1 || run.at("scene") != scene ||
      !fs::equivalent(fs::u8path(run.at("manifest").get<std::string>()), session.manifest, error)) {
    throw std::runtime_error("The detector run belongs to a different scene or recording.");
  }
  return run;
}

std::size_t AcceptedCount(const LabelReview& review)
{
  if (!review.revision) return 0;
  return static_cast<std::size_t>(std::count_if(review.boxes.begin(), review.boxes.end(), [](const auto& box) {
    return box.state == ReviewBox::State::Accepted;
  }));
}

void CheckModel(const LabelReview& review, const Json& run)
{
  if (review.original.at("source") != "prediction" ||
      review.original.at("provenance").at("model_id") != run.at("model")) {
    throw std::runtime_error("The saved review uses a different detection model.");
  }
}

struct TrackFrameBox {
  ReviewBox geometry;
  Json provenance;
};

struct TrackBundleSource {
  std::size_t version{};
  Json document;
  std::map<std::size_t, std::vector<TrackFrameBox>> frames;
};

TrackBundleSource ReadTrackBundle(const PreparedSession& session, const fs::path& labels, std::string_view scene,
                                  const fs::path& revision, const Json& run)
{
  const bool driving = run.at("type") == "DrivingPerception";
  const auto root = fs::canonical(driving ? labels : labels.parent_path() / "track-review");
  const auto file = fs::canonical(revision);
  if ((!driving && !run.value("sweeps", false)) || file.filename() != "tracks.json" ||
      file.parent_path().parent_path() != root / "reviews") {
    throw std::runtime_error("Choose a track revision saved in this detector run.");
  }
  std::ifstream input(file);
  auto document = Json::parse(input);
  const auto version = document.at("version").get<std::size_t>();
  if (!version || !fs::equivalent(fs::u8path(document.at("recording").get<std::string>()), session.manifest) ||
      !fs::equivalent(fs::u8path(document.at("source_tracklets").get<std::string>()), root / "tracklets.jsonl")) {
    throw std::runtime_error("The track revision describes a different capture or detector run.");
  }
  auto source = std::shared_ptr<const PreparedSession>(&session, [](const PreparedSession*) {});
  const auto track_review = ReadTrackReview(std::move(source), file);
  TrackBundleSource tracks{version, std::move(document), {}};
  const auto profile = driving ? run.at("camera_model").get<std::string>() : "studio";
  for (const auto& track : track_review.tracks) {
    if (track.scene != scene || track.profile != profile || track.dataset_annotations) {
      throw std::runtime_error("The track revision does not match the detector scene and profile.");
    }
    for (const auto& row : track.observations) {
      Json provenance{{"track_id", track.id}, {"profile", track.profile}, {"source_track_id", row.source_id},
                      {"evidence", TrackEvidenceName(row.evidence)}};
      if (row.model_score) provenance["source_score"] = *row.model_score;
      if (!row.camera_support.empty()) provenance["camera_support"] = row.camera_support;
      if (row.lidar_support) provenance["lidar_support"] = row.lidar_support;
      if (!row.recovery.is_null()) provenance["recovery"] = row.recovery;
      if (row.anchors) provenance["anchor_frames"] = {session.frames.at((*row.anchors)[0]).token,
                                                     session.frames.at((*row.anchors)[1]).token};
      tracks.frames[row.frame].push_back({row.box, std::move(provenance)});
    }
  }
  return tracks;
}

LabelReview TrackFrameReview(const SessionFrame& frame, const fs::path& labels, const TrackBundleSource& source,
                             std::size_t index, const Json& run)
{
  auto review = run.at("type") == "DrivingPerception" ? NewTrackLabelReview(frame, run.at("model").get<std::string>()) :
                                                       LoadLabelReview(frame, labels, false);
  review.boxes.clear();
  review.original["boxes"] = Json::array();
  Json track_boxes = Json::object();
  for (const auto& observation : source.frames.at(index)) {
    const auto& box = observation.geometry;
    review.boxes.push_back(box);
    review.original["boxes"].push_back({{"id", box.id}, {"class_name", box.label}, {"center", box.center},
                                       {"size", box.size}, {"orientation_xyzw", ReviewBoxOrientation(box)}});
    track_boxes[box.id] = observation.provenance;
  }
  auto saved = LabelReviewSnapshot(review);
  saved["version"] = source.version;
  saved["track_boxes"] = std::move(track_boxes);
  review.revision = SavedLabelRevision{source.version, std::move(saved)};
  return review;
}

class StagedBundle {
public:
  explicit StagedBundle(const fs::path& output) : target(fs::absolute(output).lexically_normal()) {
    if (fs::exists(target)) throw std::runtime_error("Choose a new folder for the reviewed scene.");
    fs::create_directories(target.parent_path());
    const auto time = std::chrono::steady_clock::now().time_since_epoch().count();
    stage = target.parent_path() / fs::u8path("." + target.filename().u8string() + "-export-" + std::to_string(time));
    if (!fs::create_directory(stage)) throw std::runtime_error("Could not create a staging folder for the scene.");
  }
  ~StagedBundle() {
    if (stage.empty()) return;
    std::error_code status;
    fs::remove_all(stage, status);
  }
  const fs::path& Path() const { return stage; }
  void Finish() {
    if (fs::exists(target)) throw std::runtime_error("An export already exists at the selected destination.");
    fs::rename(stage, target);
    stage.clear();
  }
  StagedBundle(const StagedBundle&) = delete;
  StagedBundle& operator=(const StagedBundle&) = delete;
private:
  fs::path target, stage;
};

void WriteJson(const fs::path& file, const Json& data)
{
  std::ofstream stream(file, std::ios::binary);
  stream.exceptions(std::ios::failbit | std::ios::badbit);
  stream << data.dump(2) << '\n';
  stream.close();
}

template <std::size_t N, typename T>
Json Matrix(const std::array<T, N * N>& values)
{
  Json result = Json::array();
  for (std::size_t row = 0; row < N; ++row) {
    Json columns = Json::array();
    for (std::size_t col = 0; col < N; ++col) columns.push_back(values[row * N + col]);
    result.push_back(std::move(columns));
  }
  return result;
}

std::string Relative(const fs::path& path) { return path.generic_u8string(); }

void CopySensorFile(const fs::path& source, const fs::path& output)
{
  if (!fs::is_regular_file(source) || fs::file_size(source) == 0) {
    throw std::runtime_error("Missing or empty sensor file: " + source.u8string());
  }
  fs::copy_file(source, output);
}

void WriteProjectedLabels(std::ostream& output, const Json& review, const Json& scene,
                          const fs::path& annotation, const fs::path& receipt)
{
  const auto lidar_time = review.at("timestamp_ns").get<std::int64_t>();
  for (const auto& camera : review.at("cameras")) {
    auto boxes = camera.at("boxes");
    for (auto& box : boxes) {
      box.erase("edges_xyxy");
      box["source_3d"] = scene.at("source");
    }
    output << Json{{"type","CameraImageLabelProjection"}, {"schema_version",1}, {"review_state","accepted"},
      {"coverage","reviewed_candidates"}, {"scene",review.at("scene")}, {"frame",review.at("frame")},
      {"camera",camera.at("camera_id")}, {"image",camera.at("image")}, {"image_size",camera.at("image_size")},
      {"intrinsics_row_major",camera.at("intrinsics_row_major")},
      {"camera_from_lidar_row_major",camera.at("camera_from_lidar_row_major")},
      {"lidar_timestamp_ns",lidar_time}, {"lidar_timestamp_domain",review.at("timestamp_domain")},
      {"camera_timestamp_ns",camera.at("image_timestamp_ns")}, {"camera_timestamp_domain",camera.at("image_timestamp_domain")},
      {"camera_minus_lidar_ns",camera.at("image_timestamp_ns").get<std::int64_t>() - lidar_time},
      {"source_labels",Relative(annotation)}, {"source_review",Relative(receipt)}, {"boxes",std::move(boxes)}}.dump() << '\n';
  }
}

Json ExportFrame(const PreparedSession& session, const fs::path& root, Json record, const LabelReview& review,
                 bool with_road_labels, std::ostream& projected_labels)
{
  const auto& frame = review.frame;
  RequireSameLabelFrame({{"scene_id", record.at("frame")}, {"timestamp_ns", record.at("timestamp_ns")},
                         {"timestamp_domain", record.at("timestamp_domain")}}, frame);
  if (record.at("scene") != frame.scene || record.at("dataset") != frame.dataset ||
      !fs::equivalent(session.manifest.parent_path() / fs::u8path(record.at("lidar").get<std::string>()), frame.scan)) {
    throw std::runtime_error("The prepared sensor record has changed since opening the session.");
  }
  auto views = LabelReviewSnapshot(review);
  const auto& saved = review.revision->document;
  const auto& saved_cameras = saved.at("cameras");
  const auto& current_cameras = views.at("cameras");
  for (const auto* key : {"schema_version", "type", "dataset", "scene", "frame", "timestamp_ns", "timestamp_domain"}) {
    if (saved.at(key) != views.at(key)) throw std::runtime_error("The saved revision does not match its LiDAR capture.");
  }
  if (current_cameras.empty() || saved_cameras.size() != current_cameras.size()) {
    throw std::runtime_error("The saved revision's calibrated camera captures are unavailable.");
  }
  for (std::size_t index = 0; index < current_cameras.size(); ++index) {
    for (const auto* key : {"camera_id", "image", "image_timestamp_ns", "image_timestamp_domain",
                           "image_size", "intrinsics_row_major", "camera_from_lidar_row_major"}) {
      if (saved_cameras.at(index).at(key) != current_cameras.at(index).at(key)) {
        throw std::runtime_error("The saved revision's camera calibration or exposure changed.");
      }
    }
  }
  const auto relative_labels = SessionLabelDirectory(frame, "labels");
  const auto sensor_folder = SessionLabelDirectory(frame, "sensors");
  fs::create_directories(root / relative_labels);
  fs::create_directories(root / sensor_folder);

  const auto cloud = sensor_folder / "lidar.bin";
  if (fs::file_size(frame.scan) % (5 * sizeof(float))) throw std::runtime_error("Invalid nuScenes LiDAR point layout.");
  CopySensorFile(frame.scan, root / cloud);
  record["lidar"] = record["cloud"] = Relative(cloud);
  record["cameras"] = Json::array();
  for (std::size_t index = 0; index < review.cameras.size(); ++index) {
    const auto& camera = review.cameras[index];
    const auto& stream = camera.stream;
    const auto same = [](double left, double right) { return std::abs(left - right) <= 1e-6; };
    if (with_road_labels && (!stream.geometry || camera.geometry.image_size != stream.geometry->image_size ||
        !std::equal(camera.geometry.intrinsics.begin(), camera.geometry.intrinsics.end(),
                    stream.geometry->intrinsics.begin(), same) ||
        !std::equal(camera.geometry.camera_from_lidar.begin(), camera.geometry.camera_from_lidar.end(),
                    stream.geometry->camera_from_lidar.begin(), same))) {
      throw std::runtime_error("The saved review uses different camera calibration from the road labels: " + stream.channel);
    }
    const auto image = sensor_folder / fs::u8path(stream.channel + stream.image.extension().u8string());
    CopySensorFile(stream.image, root / image);
    record["cameras"].push_back({{"camera_id", stream.channel}, {"image", Relative(image)},
      {"timestamp_ns", *stream.timestamp_ns}, {"timestamp_domain", stream.timestamp_domain}, {"calibrated", true},
      {"image_size", camera.geometry.image_size}, {"K", Matrix<3>(camera.geometry.intrinsics)},
      {"T_camera_source", Matrix<4>(camera.geometry.camera_from_lidar)}});
    views["cameras"][index]["image"] = Relative(image);
  }

  auto snapshot = review.original;
  snapshot["boxes"] = Json::array();
  const auto& originals = review.original.at("boxes");
  const auto& decisions = views.at("decisions");
  const auto append_approved = [&](Json box, const Json& decision) {
    if (decision.at("review_state") != "accepted") return;
    for (const auto& dimension : decision.at("size")) {
      const auto size = dimension.get<double>();
      if (size < 1e-6 || size > 100'000.) throw std::runtime_error("An approved box exceeds the Vision scene size limits.");
    }
    for (const auto* key : {"class_name", "center", "size", "orientation_xyzw"}) box[key] = decision.at(key);
    snapshot["boxes"].push_back(std::move(box));
  };
  for (std::size_t index = 0; index < originals.size(); ++index) {
    append_approved(originals[index], decisions[index]);
  }
  if (const auto added = views.find("added_boxes"); added != views.end()) {
    for (const auto& decision : *added) {
      Json provenance{{"producer", "perception_studio.label_review"},
                      {"notes", "Manually added during label review."}};
      Json box{{"id", decision.at("id")}, {"provenance", std::move(provenance)}};
      append_approved(std::move(box), decision);
    }
  }
  const auto annotation = relative_labels / "scene.json";
  const auto camera_labels = relative_labels / "cameras.json";
  const auto receipt = relative_labels / "saved-review.json";
  WriteJson(root / annotation, snapshot);
  WriteJson(root / camera_labels, views.at("cameras"));
  WriteJson(root / receipt, review.revision->document);
  WriteProjectedLabels(projected_labels,views,snapshot,annotation,receipt);
  record["review"] = {{"revision", review.revision->version}, {"coverage", "reviewed_candidates"},
      {"camera_label_type", "projected_lidar_boxes"},
      {"boxes_3d", Relative(annotation)}, {"camera_labels", Relative(camera_labels)}, {"receipt", Relative(receipt)}};
  return record;
}
}

std::vector<ReviewedFrameSelection> FindReviewedFrames(const PreparedSession& session,
    const fs::path& labels, std::string_view scene, const fs::path& track_revision)
{
  const auto run = ReadDetectorRun(session, labels, scene, track_revision);
  std::vector<ReviewedFrameSelection> result;
  if (!track_revision.empty()) {
    const auto tracks = ReadTrackBundle(session, labels, scene, track_revision, run);
    for (const auto& [index, rows] : tracks.frames) {
      const auto count = std::count_if(rows.begin(), rows.end(), [](const auto& row) {
        return row.geometry.state == ReviewBox::State::Accepted;
      });
      if (count) result.push_back({index, tracks.version, static_cast<std::size_t>(count)});
    }
    return result;
  }
  for (std::size_t index = 0; index < session.frames.size(); ++index) {
    const auto& frame = session.frames[index];
    if (frame.scene != scene || frame.dataset != "nuscenes" ||
        !fs::is_directory(SessionLabelDirectory(frame, labels) / "reviews")) continue;
    const auto review = LoadLabelReview(frame, labels);
    if (const auto accepted = AcceptedCount(review)) {
      CheckModel(review, run);
      result.push_back({index, review.revision->version, accepted});
    }
  }
  return result;
}

void ExportReviewedScene(const PreparedSession& session, const fs::path& labels,
    std::string_view scene, const std::vector<ReviewedFrameSelection>& selection, const fs::path& output,
    const fs::path& track_revision, const fs::path& road_labels)
{
  if (selection.empty()) throw std::runtime_error("Save and select at least one frame with approved boxes.");
  const auto run = ReadDetectorRun(session, labels, scene, track_revision);
  const auto tracks = track_revision.empty() ? std::optional<TrackBundleSource>{} :
      std::optional<TrackBundleSource>{ReadTrackBundle(session, labels, scene, track_revision, run)};
  const auto roads = road_labels.empty() ? nullptr : ReadRoadLabelReport(road_labels, session);
  std::map<std::size_t, ReviewedFrameSelection> selected;
  for (const auto& item : selection) {
    const auto& frame = session.frames.at(item.index);
    if (frame.scene != scene || frame.dataset != "nuscenes" || !selected.emplace(item.index, item).second) {
      throw std::runtime_error("The selected frames must be unique and belong to this nuScenes scene.");
    }
  }

  StagedBundle bundle(output);
  std::ifstream source(session.manifest, std::ios::binary);
  if (!source) throw std::runtime_error("Could not reopen the original session manifest.");
  std::ofstream manifest(bundle.Path() / "frames.jsonl", std::ios::binary);
  manifest.exceptions(std::ios::failbit | std::ios::badbit);
  constexpr char projection_filename[] = "projected-labels.jsonl";
  std::ofstream projected_labels(bundle.Path() / projection_filename,std::ios::binary);
  projected_labels.exceptions(std::ios::failbit | std::ios::badbit);
  std::size_t index = 0, written = 0, boxes = 0, cameras = 0;
  std::string line;
  while (written < selected.size() && std::getline(source, line)) {
    if (line.find_first_not_of(" \r\t") == std::string::npos) continue;
    const auto found = selected.find(index++);
    if (found == selected.end()) continue;
    const auto& frame = session.frames.at(found->first);
    const auto review = tracks ? TrackFrameReview(frame, labels, *tracks, found->first, run) : LoadLabelReview(frame, labels);
    if (!review.revision || review.revision->version != found->second.version || AcceptedCount(review) != found->second.accepted) {
      throw std::runtime_error("A selected review changed. Reopen the frame selection and export again.");
    }
    CheckModel(review, run);
    manifest << ExportFrame(session,bundle.Path(),Json::parse(line),review,roads != nullptr,projected_labels).dump() << '\n';
    boxes += found->second.accepted;
    cameras += review.cameras.size();
    ++written;
  }
  if (written != selected.size()) throw std::runtime_error("The source recording no longer contains the selected frames.");
  manifest.close();
  projected_labels.close();
  Json info{{"type", "ReviewedSceneBundle"}, {"schema_version", 1},
      {"dataset", "nuscenes"}, {"scene", scene}, {"coverage", "reviewed_candidates"}, {"frames", written},
      {"approved_boxes", boxes}, {"camera_images", cameras}, {"source_recording", session.manifest.u8string()},
      {"source_run", fs::absolute(labels).parent_path().u8string()}, {"detector", "detector-run.json"},
      {"projected_labels", projection_filename}};
  if (tracks) {
    info["track_revision"] = "track-revision.json";
    WriteJson(bundle.Path() / "track-revision.json", tracks->document);
  }
  if (roads) {
    const auto exported = ReadPreparedSession(bundle.Path());
    const auto fingerprint = ExportRoadLabelSubset(*roads, exported, bundle.Path() / BundledRoadReport, session.manifest);
    info["road_labels"] = {{"report", BundledRoadReport}, {"sha256", fingerprint}, {"coverage", "map_projection"}};
  }
  WriteJson(bundle.Path() / "bundle.json", info);
  WriteJson(bundle.Path() / "detector-run.json", run);
  bundle.Finish();
}

int ExportReviewedSceneCommand(const std::vector<std::string>& args)
{
  if (args.size() < 3) throw std::runtime_error("--export-reviewed-scene needs a prepared recording path.");
  fs::path labels, output, track_revision, road_labels;
  std::string scene;
  std::set<std::string> tokens;
  bool allow_empty = false;
  for (std::size_t i = 3; i < args.size();) {
    const auto& option = args[i];
    if (option == "--allow-empty") {
      if (allow_empty) throw std::runtime_error("Repeated option: " + option);
      allow_empty = true;
      ++i;
      continue;
    }
    if (i + 1 == args.size()) throw std::runtime_error("Missing value for " + option);
    const auto& value = args[i + 1];
    if (option == "--labels") labels = fs::u8path(value);
    else if (option == "--output") output = fs::u8path(value);
    else if (option == "--scene") scene = value;
    else if (option == "--track-revision") track_revision = fs::u8path(value);
    else if (option == "--road-labels" && road_labels.empty() && !value.empty()) road_labels = fs::u8path(value);
    else if (option != "--frame" || !tokens.insert(value).second) throw std::runtime_error("Invalid or repeated option: " + option);
    i += 2;
  }
  if (scene.empty() || labels.empty() || output.empty()) throw std::runtime_error("Provide --scene, --labels and --output.");
  const auto session = ReadPreparedSession(fs::u8path(args[2]));
  labels = fs::canonical(labels);
  auto selected = FindReviewedFrames(session, labels, scene, track_revision);
  if (!tokens.empty()) {
    const auto count = tokens.size();
    selected.erase(std::remove_if(selected.begin(), selected.end(), [&](const auto& item) {
      return !tokens.count(session.frames.at(item.index).token);
    }), selected.end());
    if (selected.size() != count) throw std::runtime_error("Some selected frames have no saved approvals in this run.");
  }
  if (allow_empty && selected.empty()) {
    std::cout << "No approved boxes in " << scene << '\n';
    return 0;
  }
  ExportReviewedScene(session, labels, scene, selected, output, track_revision, road_labels);
  std::cout << "Exported " << selected.size() << " reviewed frames to " << output.u8string() << '\n';
  return 0;
}
}
