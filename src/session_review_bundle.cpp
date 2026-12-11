#include "session_review_bundle.hpp"
#include "session_labels.hpp"

#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>

namespace perception {
namespace {
namespace fs = std::filesystem;
using Json = nlohmann::json;

Json ReadDetectorRun(const PreparedSession& session, const fs::path& labels, std::string_view scene)
{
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

Json ExportFrame(const PreparedSession& session, const fs::path& root, Json record, const LabelReview& review)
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
  for (std::size_t index = 0; index < originals.size(); ++index) {
    const auto& decision = decisions[index];
    if (decision.at("review_state") != "accepted") continue;
    for (const auto& dimension : decision.at("size")) {
      const auto size = dimension.get<double>();
      if (size < 1e-6 || size > 100'000.) throw std::runtime_error("An approved box exceeds the Vision scene size limits.");
    }
    auto box = originals[index];
    for (const auto* key : {"class_name", "center", "size", "orientation_xyzw"}) box[key] = decision.at(key);
    snapshot["boxes"].push_back(std::move(box));
  }
  const auto annotation = relative_labels / "scene.json";
  const auto camera_labels = relative_labels / "cameras.json";
  const auto receipt = relative_labels / "saved-review.json";
  WriteJson(root / annotation, snapshot);
  WriteJson(root / camera_labels, views.at("cameras"));
  WriteJson(root / receipt, review.revision->document);
  record["review"] = {{"revision", review.revision->version}, {"coverage", "reviewed_candidates"},
      {"camera_label_type", "projected_lidar_boxes"},
      {"boxes_3d", Relative(annotation)}, {"camera_labels", Relative(camera_labels)}, {"receipt", Relative(receipt)}};
  return record;
}
}

std::vector<ReviewedFrameSelection> FindReviewedFrames(const PreparedSession& session,
    const fs::path& labels, std::string_view scene)
{
  const auto run = ReadDetectorRun(session, labels, scene);
  std::vector<ReviewedFrameSelection> result;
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
    std::string_view scene, const std::vector<ReviewedFrameSelection>& selection, const fs::path& output)
{
  if (selection.empty()) throw std::runtime_error("Save and select at least one frame with approved boxes.");
  const auto run = ReadDetectorRun(session, labels, scene);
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
  std::size_t index = 0, written = 0, boxes = 0, cameras = 0;
  std::string line;
  while (written < selected.size() && std::getline(source, line)) {
    if (line.find_first_not_of(" \r\t") == std::string::npos) continue;
    const auto found = selected.find(index++);
    if (found == selected.end()) continue;
    const auto review = LoadLabelReview(session.frames.at(found->first), labels);
    if (!review.revision || review.revision->version != found->second.version || AcceptedCount(review) != found->second.accepted) {
      throw std::runtime_error("A selected review changed. Reopen the frame selection and export again.");
    }
    CheckModel(review, run);
    manifest << ExportFrame(session, bundle.Path(), Json::parse(line), review).dump() << '\n';
    boxes += found->second.accepted;
    cameras += review.cameras.size();
    ++written;
  }
  if (written != selected.size()) throw std::runtime_error("The source recording no longer contains the selected frames.");
  manifest.close();
  WriteJson(bundle.Path() / "bundle.json", {{"type", "ReviewedSceneBundle"}, {"schema_version", 1},
      {"dataset", "nuscenes"}, {"scene", scene}, {"coverage", "reviewed_candidates"}, {"frames", written},
      {"approved_boxes", boxes}, {"camera_images", cameras}, {"source_recording", session.manifest.u8string()},
      {"source_run", fs::absolute(labels).parent_path().u8string()}, {"detector", "detector-run.json"}});
  WriteJson(bundle.Path() / "detector-run.json", run);
  bundle.Finish();
}

int ExportReviewedSceneCommand(const std::vector<std::string>& args)
{
  if (args.size() < 3) throw std::runtime_error("--export-reviewed-scene needs a prepared recording path.");
  fs::path labels, output;
  std::string scene;
  std::set<std::string> tokens;
  for (std::size_t i = 3; i < args.size(); i += 2) {
    const auto& option = args[i];
    if (i + 1 == args.size()) throw std::runtime_error("Missing value for " + option);
    const auto& value = args[i + 1];
    if (option == "--labels") labels = fs::u8path(value);
    else if (option == "--output") output = fs::u8path(value);
    else if (option == "--scene") scene = value;
    else if (option != "--frame" || !tokens.insert(value).second) throw std::runtime_error("Invalid or repeated option: " + option);
  }
  if (scene.empty() || labels.empty() || output.empty()) throw std::runtime_error("Provide --scene, --labels and --output.");
  const auto session = ReadPreparedSession(fs::u8path(args[2]));
  labels = fs::canonical(labels);
  auto selected = FindReviewedFrames(session, labels, scene);
  if (!tokens.empty()) {
    const auto count = tokens.size();
    selected.erase(std::remove_if(selected.begin(), selected.end(), [&](const auto& item) {
      return !tokens.count(session.frames.at(item.index).token);
    }), selected.end());
    if (selected.size() != count) throw std::runtime_error("Some selected frames have no saved approvals in this run.");
  }
  ExportReviewedScene(session, labels, scene, selected, output);
  std::cout << "Exported " << selected.size() << " reviewed frames to " << output.u8string() << '\n';
  return 0;
}
}
