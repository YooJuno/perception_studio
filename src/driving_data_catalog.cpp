#include "driving_data_catalog.hpp"

#include "perception/runtime_paths.hpp"
#include "lidar_capture_index.hpp"
#include "session_labels.hpp"
#include "dataset_catalog.hpp"

#include <lidar_viewer/data_io.hpp>
#include <lidar_viewer/example_dataset.hpp>
#include <lidar_viewer/settings_io.hpp>

#include <openssl/sha.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <map>
#include <set>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace perception {
namespace {
namespace fs = std::filesystem;
using Json = nlohmann::json;

bool IsFile(const fs::path& file)
{
  std::error_code error;
  return fs::is_regular_file(file, error);
}

Json ReadMetadata(const fs::path& file, std::uintmax_t limit = 1024 * 1024)
{
  std::error_code error;
  const auto size = fs::file_size(file, error);
  if (error || size > limit) return {};
  std::ifstream stream(file);
  return Json::parse(stream, nullptr, false);
}

bool HasType(const Json& receipt, const char* type)
{
  return receipt.is_object() && receipt.contains("type") && receipt.at("type") == type;
}

std::string Text(const Json& object, const char* key)
{
  if (!object.is_object()) return {};
  const auto field = object.find(key);
  return field != object.end() && field->is_string() ? field->get<std::string>() : std::string{};
}

const Json& DrivingTaxonomy()
{
  static const auto taxonomy = ReadMetadata(ToolsDirectory().parent_path() / "config/driving_classes.json");
  return taxonomy;
}

void CountLabelClasses(DrivingSceneData& scene, const std::string& dataset, const Json& label)
{
  const auto& taxonomy = DrivingTaxonomy();
  if (!taxonomy.is_object() || !taxonomy.contains("reference") || !taxonomy.contains("classes") || !label.contains("boxes")) return;
  const auto mapping = taxonomy.at("reference").find(dataset);
  std::set<std::string> seen;
  for (const auto& box : label.at("boxes")) {
    const auto name = Text(box, "class_name");
    const auto category = mapping == taxonomy.at("reference").end() ? name : Text(*mapping, name.c_str());
    const auto& classes = taxonomy.at("classes");
    if (!category.empty() && std::find(classes.begin(), classes.end(), category) != classes.end()) seen.insert(category);
  }
  for (const auto& category : seen) ++scene.class_frames[category];
}

std::string DatasetTitle(const SessionFrame& frame)
{
  if (frame.dataset == "camera-local") return "Local images";
  if (frame.dataset.rfind("camera-", 0) == 0) return frame.scene.substr(0, frame.scene.find(" — "));
  if (frame.dataset == "local-lidar") return "Local point clouds";
  if (frame.dataset == "argoverse2") return "Argoverse 2 Sensor";
  if (frame.dataset == "nuscenes") return "nuScenes";
  if (frame.dataset == "kitti-raw") return "KITTI Raw";
  if (frame.dataset == "boreas-objects-v1") return "Boreas Objects";
  if (frame.dataset == "a2d2-preview") return "Audi A2D2";
  if (frame.dataset == "k-radar-frame") return "KAIST K-Radar";
  return frame.dataset.empty() ? "Local recording" : frame.dataset;
}

std::string SceneTitle(const SessionFrame& frame)
{
  const auto separator = frame.scene.find(" — ");
  if (frame.dataset != "camera-local" && frame.dataset.rfind("camera-", 0) == 0 && separator != std::string::npos)
    return frame.scene.substr(separator + std::string(" — ").size());
  if (frame.dataset == "argoverse2") {
    static const auto config = ReadMetadata(ToolsDirectory().parent_path() / "config/av2_driving_examples.json");
    if (config.is_object() && config.contains("scenes")) {
      for (const auto& scene : config.at("scenes")) {
        if (Text(scene, "id") != frame.scene) continue;
        const auto title = Text(scene, "title");
        if (!title.empty()) return title;
        break;
      }
    }
  }
  return frame.scene;
}

std::string SceneSplit(const SessionFrame& frame, const Json& receipt, const Json& source)
{
  if (frame.dataset == "nuscenes") {
    if (!HasType(receipt, "NuScenesImport") || !receipt.contains("source")) return "Unspecified";
    const auto release = Text(receipt.at("source"), "release");
    if (release == "v1.0-test") return "Test";
    if (release == "v1.0-trainval") return "Train / validation";
    if (release == "v1.0-mini") {
      constexpr std::array<std::string_view, 8> training{"scene-0061", "scene-0553", "scene-0655", "scene-0757",
        "scene-0796", "scene-1077", "scene-1094", "scene-1100"};
      if (frame.scene == "scene-0103" || frame.scene == "scene-0916") return "Mini validation";
      if (std::find(training.begin(), training.end(), frame.scene) != training.end()) return "Mini train";
    }
  }
  if (frame.dataset == "argoverse2" && HasType(receipt, "Argoverse2Import") && receipt.contains("upstream") &&
      Text(receipt.at("upstream"), "source").find("/datasets/av2/sensor/val/") != std::string::npos)
    return "Validation";
  if (frame.dataset == "boreas-objects-v1" && Text(source, "source") ==
      "https://boreas.s3.us-west-2.amazonaws.com/boreas-objects-v1") return "Train";
  if (frame.dataset == "k-radar-frame") return "한국 · 단일 장면";
  if (frame.dataset == "a2d2-preview" && HasType(source, "AudiA2D2PreviewRecording")) return "Unannotated";
  return "Unspecified";
}

void CollectManifests(const fs::path& datasets, std::set<fs::path>& manifests)
{
  const auto add = [&](const fs::path& directory) {
    const auto manifest = directory / "frames.jsonl";
    if (IsFile(manifest)) manifests.insert(fs::weakly_canonical(manifest));
  };
  for (const auto* directory : {"argoverse2/recordings", "nuscenes-imports", "kitti-raw/recordings", "a2d2/recordings", "recordings",
                                "prepared-boreas-revisit", "prepared-boreas-revisit-sample"}) {
    std::error_code error;
    for (const auto& entry : fs::directory_iterator(datasets / directory, fs::directory_options::skip_permission_denied, error))
      add(entry.path());
  }
  std::error_code error;
  for (const auto& entry : fs::directory_iterator(datasets, fs::directory_options::skip_permission_denied, error)) {
    if (entry.path().filename().u8string().find("prepared-") == 0) add(entry.path());
  }
  add(datasets / "nuscenes-mini/prepared");
}

std::string RecordingKey(std::string_view identity)
{
  std::array<unsigned char, SHA256_DIGEST_LENGTH> hash{};
  SHA256(reinterpret_cast<const unsigned char*>(identity.data()), identity.size(), hash.data());
  constexpr std::string_view digits = "0123456789abcdef";
  std::string name;
  for (auto byte : hash) {
    name += digits[byte >> 4];
    name += digits[byte & 15];
  }
  return name;
}

fs::path ReceiptPath(const fs::path& datasets, const fs::path& manifest)
{
  return datasets / "driving-library" / (RecordingKey(fs::weakly_canonical(manifest).u8string()) + ".json");
}
}

std::optional<double> DrivingCameraOffsetMs(const SessionFrame& frame, const SessionCamera& camera)
{
  if (!frame.timestamp_ns || !camera.timestamp_ns || frame.timestamp_domain.empty() ||
      frame.timestamp_domain != camera.timestamp_domain || *frame.timestamp_ns < 0 || *camera.timestamp_ns < 0) return {};
  return double(*camera.timestamp_ns - *frame.timestamp_ns) * 1.e-6;
}

bool HasDrivingCameraImage(const SessionCamera& camera)
{
  return IsFile(camera.image);
}

bool HasDrivingScan(const SessionFrame& frame)
{
  if (IsFile(frame.scan)) return true;
  std::error_code status;
  return frame.capture && fs::is_directory(frame.scan, status);
}

bool HasSynchronizedDrivingCamera(const SessionFrame& frame)
{
  return HasDrivingScan(frame) && std::any_of(frame.cameras.begin(), frame.cameras.end(), [&](const auto& camera) {
    const auto offset = DrivingCameraOffsetMs(frame, camera);
    return camera.geometry && offset && std::abs(*offset) <= DrivingCameraSyncLimitMs && IsFile(camera.image);
  });
}

std::vector<DrivingSceneData> IndexDrivingRecording(std::shared_ptr<const PreparedSession> session)
{
  const auto base = session->manifest.parent_path();
  const auto receipt = ReadMetadata(base / "import.json");
  const auto source = ReadMetadata(base / "source.json");
  const auto labels = LocalSessionLabels(*session);
  std::vector<DrivingSceneData> results;
  std::vector<std::set<fs::path>> assets;
  std::map<std::pair<std::string, std::string>, std::size_t> index;
  for (std::size_t at = 0; at < session->frames.size(); ++at) {
    const auto& frame = session->frames[at];
    const auto [group, inserted] = index.try_emplace({frame.dataset, frame.scene}, results.size());
    if (inserted) {
      DrivingSceneData scene;
      scene.recording = session;
      scene.title = SceneTitle(frame);
      scene.dataset = DatasetTitle(frame);
      scene.scene = frame.scene;
      scene.split = SceneSplit(frame, receipt, source);
      results.push_back(std::move(scene));
      assets.emplace_back();
    }
    auto& scene = results[group->second];
    const auto count_asset = [&](const fs::path& path) {
      if (path.empty() || !assets[group->second].insert(path.lexically_normal()).second) return;
      std::error_code error;
      const auto bytes = fs::file_size(path, error);
      if (!error) scene.sensor_bytes = scene.sensor_bytes.value_or(0) + bytes;
      else if (frame.capture && fs::is_directory(path, error)) {
        fs::directory_iterator files(path, fs::directory_options::skip_permission_denied, error), end;
        for (; !error && files != end; files.increment(error)) {
          const auto suffix = files->path().extension();
          if (suffix != ".mcap" && suffix != ".db3") continue;
          std::error_code size_error;
          const auto part = files->file_size(size_error);
          if (!size_error) scene.sensor_bytes = scene.sensor_bytes.value_or(0) + part;
        }
      }
    };
    count_asset(frame.scan);
    for (const auto& camera : frame.cameras) count_asset(camera.image);
    scene.frames.push_back(at);
    const bool scan = HasDrivingScan(frame);
    const auto views = std::count_if(frame.cameras.begin(), frame.cameras.end(), [](const auto& camera) {
      return camera.geometry && IsFile(camera.image);
    });
    scene.scans += scan;
    scene.images += static_cast<std::size_t>(std::count_if(frame.cameras.begin(), frame.cameras.end(), HasDrivingCameraImage));
    scene.paired_frames += scan && views > 0;
    scene.ego_poses += frame.world_from_ego.has_value() && frame.world_from_lidar.has_value();
    scene.synchronized_frames += HasSynchronizedDrivingCamera(frame);
    const bool known = frame.dataset == "nuscenes" || frame.dataset == "argoverse2" ||
                       frame.dataset == "kitti-raw" || frame.dataset == "boreas-objects-v1" ||
                       frame.dataset == "a2d2-preview" || frame.dataset == "k-radar-frame";
    scene.detector_ready += known && scan && frame.timestamp_ns && frame.ego_timestamp_ns == frame.timestamp_ns &&
                            !frame.timestamp_domain.empty() && frame.timestamp_domain == frame.ego_timestamp_domain &&
                            frame.world_from_ego && frame.world_from_lidar && frame.detector_from_lidar &&
                            (*frame.detector_from_lidar)[11] > 0.;
    if (!labels.empty()) {
      const auto label = ReadMetadata(SessionLabelDirectory(frame, labels) / "scene.json", 4 * 1024 * 1024);
      if (Text(label, "source") == "ground_truth" && label.contains("provenance") &&
          Text(label.at("provenance"), "annotation_origin") == "dataset") {
        ++scene.official_labels;
        CountLabelClasses(scene, frame.dataset, label);
      }
      else if (HasType(label, "SceneSnapshot") && Text(label, "source") != "prediction") ++scene.local_labels;
    }
  }
  for (auto& scene : results) {
    const auto& first = session->frames[scene.frames.front()];
    if (!first.timestamp_ns || first.timestamp_domain.empty()) continue;
    auto earliest = *first.timestamp_ns;
    auto latest = earliest;
    bool common_clock = true;
    for (const auto index : scene.frames) {
      const auto& frame = session->frames[index];
      if (!frame.timestamp_ns || frame.timestamp_domain != first.timestamp_domain) {
        common_clock = false;
        break;
      }
      earliest = std::min(earliest, *frame.timestamp_ns);
      latest = std::max(latest, *frame.timestamp_ns);
    }
    if (common_clock)
      scene.duration_seconds = static_cast<double>((static_cast<long double>(latest) - earliest) / 1.e9L);
  }
  return results;
}

namespace {
fs::path CameraCache()
{
#ifdef _WIN32
  const auto* root = _wgetenv(L"VISION_STUDIO_STATE_DIR");
#else
  const auto* root = std::getenv("VISION_STUDIO_STATE_DIR");
#endif
  const auto folder = (root ? fs::path(root) : ToolsDirectory().parent_path() / "modules/vision") / ".cache";
  const auto custom = fs::u8path(Text(ReadMetadata(folder / "settings.json"), "dataset_cache"));
  return custom.is_absolute() ? custom : folder / "examples";
}

// Describe the sample imported by Scene, which can be a subset of the
// publisher's sensor streams and annotations.
DrivingDatasetInfo PairedSampleInfo(const std::string& key)
{
  if (key == "argoverse2" || key.rfind("av2-", 0) == 0)
    return {"Seven camera views, dual LiDAR, ego poses and 3D annotations.",
            "https://argoverse.github.io/user-guide/datasets/sensor.html", {}, {}, PairedSample::Sequence};
  if (key == "kradar" || key == "k-radar-frame")
    return {"One LiDAR scan and a front stereo pair from the public example. Full sequences are separate.",
            "https://github.com/kaist-avelab/K-Radar", "KAIST AVELab · CC BY-NC-ND", {}, PairedSample::Frame};
  if (key == "nuscenes")
    return {"Mini split with 10 scenes, surround cameras, LiDAR, ego poses and 3D annotations.",
            "https://www.nuscenes.org/nuscenes", {}, {}, PairedSample::Sequence};
  if (key == "kitti" || key == "kitti-raw")
    return {"Camera images, Velodyne scans and OXTS poses aligned by capture time.",
            "https://www.cvlibs.net/datasets/kitti/raw_data.php", "CC BY-NC-SA 3.0",
            "https://creativecommons.org/licenses/by-nc-sa/3.0/", PairedSample::Sequence};
  if (key == "boreas" || key == "boreas-objects-v1")
    return {"Front camera, LiDAR scans, ego poses and 3D boxes on annotated frames.",
            "https://github.com/utiasASRL/pyboreas", {}, {}, PairedSample::Sequence};
  if (key == "a2d2" || key == "a2d2-preview")
    return {"Preview with six camera views, LiDAR and vehicle motion data. No object labels in this sample.",
            "https://registry.opendata.aws/aev-a2d2/", "CC BY-ND 4.0",
            "https://creativecommons.org/licenses/by-nd/4.0/", PairedSample::Sequence};
  return {};
}

DrivingDatasetInfo CameraSampleInfo(const Json& item)
{
  const auto format = Text(item, "format");
  std::string contents;
  if (format == "surround_avm") contents = "Front, rear, left and right fisheye images with camera calibration.";
  else if (format == "calibrated_stereo") contents = "Calibrated left and right camera images for stereo depth.";
  else if (format == "kitti_raw") contents = "Rectified RGB images in capture order.";
  else if (format == "camvid") contents = "RGB images and semantic masks. Scene displays the RGB frames.";
  else if (format == "tum_rgbd") contents = "RGB frames with reference camera poses.";
  else if (format == "rgbd_manifest") contents = "RGB images with registered depth. Scene displays the RGB frames.";
  return {contents, Text(item, "homepage"), Text(item, "license"), Text(item, "license_url")};
}

void IndexDatasetEntries(DrivingDataCatalog& catalog)
{
  std::set<std::string> installed;
  auto& rows = catalog.entries;
  for (std::size_t index = 0; index < catalog.scenes.size(); ++index) {
    const auto& scene = catalog.scenes[index];
    const auto& frame = scene.recording->frames.at(scene.frames.front());
    const auto group = scene.images ? (scene.scans ? SensorGroup::CameraLidar : SensorGroup::CameraOnly)
                                    : (scene.scans ? SensorGroup::LidarOnly : SensorGroup::Missing);
    auto& row = rows.emplace_back();
    row.dataset = scene.dataset;
    row.title = scene.title;
    row.sensors = group;
    row.local = index;
    row.info = PairedSampleInfo(frame.dataset);
    row.keywords = scene.scene + " " + frame.dataset + " " + scene.recording->manifest.u8string();
    if (!scene.Playable()) continue;
    if (group == SensorGroup::CameraLidar || frame.dataset.rfind("camera-", 0) == 0)
      installed.insert(frame.dataset == "argoverse2" ? scene.scene : frame.dataset);
    if (frame.capture) {
      row.imu = !frame.capture->input.imu_topic.empty();
      if (const auto* item = lidar_viewer::FindExampleAtPath(frame.capture->input.path)) {
        installed.insert(std::string("lidar-") + item->id);
        row.dataset = item->dataset;
        row.example = item;
        row.keywords += std::string(" ") + item->sensor + " " + item->scene;
        row.imu = item->HasLivoxMotion();
      }
    }
  }

  const auto add = [&](std::string dataset, std::string title, SensorGroup group, std::string source,
                       std::uintmax_t bytes = 0) -> DrivingDatasetEntry& {
    auto& row = rows.emplace_back();
    row.dataset = std::move(dataset);
    row.title = std::move(title);
    row.sensors = group;
    row.info = PairedSampleInfo(source);
    row.source = std::move(source);
    row.download_bytes = bytes;
    return row;
  };
  const auto root = ToolsDirectory().parent_path();
  const auto examples = ReadMetadata(root / "config/av2_driving_examples.json");
  if (examples.is_object() && examples.contains("scenes")) {
    for (const auto& [name, item] : examples.at("scenes").items()) {
      const auto id = Text(item, "id");
      if (installed.count(id)) continue;
      const auto title = Text(item, "title");
      add("Argoverse 2 Sensor", title.empty() ? id.substr(0, 8) : title, SensorGroup::CameraLidar, "av2-" + name).keywords = id;
    }
  }
  if (!installed.count("k-radar-frame")) add("KAIST K-Radar", "Single frame", SensorGroup::CameraLidar, "kradar", 7400000);
  if (!installed.count("nuscenes")) add("nuScenes", "Mini · 10 scenes", SensorGroup::CameraLidar, "nuscenes");
  if (!installed.count("kitti-raw")) add("KITTI Raw", "City drive", SensorGroup::CameraLidar, "kitti");
  if (!installed.count("boreas-objects-v1")) add("Boreas Objects", "Toronto", SensorGroup::CameraLidar, "boreas");
  if (!installed.count("a2d2-preview")) add("Audi A2D2", "Preview", SensorGroup::CameraLidar, "a2d2", 4600000000ULL);
  for (const auto& item : ParkingRecordings) {
    auto& row = add("ParkRecon3D", item.title, SensorGroup::CameraOnly, item.id, item.download_bytes);
    row.keywords = "parking garage AVM BEV wheel speed";
    row.imu = true;
    row.parking = item.recording;
  }

  const auto cache = CameraCache();
  for (const auto* file : {"datasets.json", "additional_datasets.json"}) {
    const auto development = root / "modules/vision/config" / file;
    const auto config = ReadMetadata(IsFile(development) ? development : root / "config" / file);
    if (!config.is_object() || !config.contains("datasets")) continue;
    for (const auto& item : config.at("datasets")) {
      const auto source = "camera-" + Text(item, "id");
      if (Text(item, "sampler").empty()) continue;
      auto info = CameraSampleInfo(item);
      if (installed.count(source)) {
        for (auto& row : rows) {
          if (!row.local) continue;
          const auto& scene = catalog.scenes[*row.local];
          if (scene.recording->frames.at(scene.frames.front()).dataset == source) row.info = info;
        }
        continue;
      }
      const auto name = Text(item, "name");
      const auto split = name.find(" — ");
      auto& row = add(name.substr(0, split), split == std::string::npos ? Text(item, "format") :
                      name.substr(split + std::string(" — ").size()), SensorGroup::CameraOnly, source,
                      item.value("download_estimate_bytes", std::uintmax_t{}));
      row.info = std::move(info);
      row.cached = studio::LocalSampleReadyAt(studio::CachedDatasetPath(cache, item), item);
      row.keywords = Text(item, "format");
    }
  }
  for (const auto& item : lidar_viewer::DrivingExamples()) {
    const auto source = std::string("lidar-") + item.id;
    if (installed.count(source)) continue;
    const auto info = lidar_viewer::InspectExampleCache(item.kind);
    const bool cached = item.IsPreparedRecording() ?
        info.scans_ready && (!item.HasLivoxMotion() || info.point_timing_ready) && info.files == item.count :
        info.present && info.files == item.count;
    // Keep local recordings directly playable. Group only the remaining
    // download lengths that share the exact same source files.
    if (!cached) {
      const auto group = std::find_if(rows.begin(), rows.end(), [&](const auto& row) {
        return row.example && !row.Available() && item.IsExampleVariant(*row.example);
      });
      if (group != rows.end()) {
        group->lengths.push_back(&item);
        group->keywords += " " + source;
        continue;
      }
    }
    auto& row = add(item.dataset, item.scene,
                    SensorGroup::LidarOnly, source, item.TotalBytes());
    row.example = &item;
    row.lengths.push_back(&item);
    row.keywords = std::string(item.title) + " " + item.sensor;
    row.imu = item.HasLivoxMotion();
    row.cached = cached;
  }
  std::stable_sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) {
    if (a.Available() != b.Available()) return a.Available();
    return std::tie(a.sensors, a.dataset, a.title) < std::tie(b.sensors, b.dataset, b.title);
  });
}
}

DrivingDataCatalog ReadDrivingDataCatalog(const fs::path& datasets, std::shared_ptr<const PreparedSession> active)
{
  DrivingDataCatalog catalog;
  std::set<fs::path> manifests;
  if (!datasets.empty()) {
    try {
      CollectManifests(datasets, manifests);
      std::error_code status;
      for (const auto& item : fs::directory_iterator(datasets / "driving-library", status)) {
        if (item.path().extension() != ".json") continue;
        const auto receipt = ReadMetadata(item.path());
        const auto path = fs::u8path(Text(receipt, "manifest"));
        if (HasType(receipt, "DrivingLibraryRecording") && path.is_absolute() && item.path() == ReceiptPath(datasets, path))
          manifests.insert(fs::weakly_canonical(path));
      }
    } catch (const std::exception& problem) { catalog.problems.push_back(problem.what()); }
  }
  const auto current = active ? fs::weakly_canonical(active->manifest) : fs::path{};
  if (active) manifests.insert(current);
  for (const auto& manifest : manifests) {
    try {
      auto session = manifest == current ? active : std::make_shared<PreparedSession>(ReadPreparedSession(manifest));
      for (auto& scene : IndexDrivingRecording(std::move(session))) catalog.scenes.push_back(std::move(scene));
    } catch (const std::exception& problem) {
      catalog.problems.push_back(manifest.u8string() + " · " + problem.what());
    }
  }
  std::stable_sort(catalog.scenes.begin(), catalog.scenes.end(), [](const auto& a, const auto& b) {
    return std::tie(a.dataset, a.split, a.title) < std::tie(b.dataset, b.split, b.title);
  });
  IndexDatasetEntries(catalog);
  return catalog;
}

PreparedSession OpenLocalDrivingRecording(const fs::path& datasets, LidarInput input)
{
  if (datasets.empty()) throw std::runtime_error("The datasets folder is unavailable.");
  const auto source = fs::canonical(input.path);
  input.path = source;
  if (source.extension() == ".jsonl" || IsFile(source / "frames.jsonl")) return ReadPreparedSession(source);
  const auto* example = lidar_viewer::FindExampleAtPath(source);
  const auto title = example ? std::string(example->title) : source.filename().u8string();
  auto frames = ResolveNativeLidarInput(input);
  const Json descriptor{{"path", source.u8string()}, {"points_topic", input.points_topic},
                       {"imu_topic", input.imu_topic}, {"inspect_samples", input.inspect_samples}};
  std::string contents;
  const auto stamp_domain = !input.points_topic.empty() ? "rosbag_receipt" : "lidar_capture";
  for (std::size_t index = 0; index < frames.size(); ++index) {
    const auto& frame = frames[index];
    Json row{{"dataset", "local-lidar"}, {"scene", title},
             {"frame", std::to_string(index + 1)}, {"lidar", fs::absolute(frame.path).u8string()}, {"cameras", Json::array()}};
    row["lidar_capture_index"] = index;
    row["lidar_input"] = descriptor;
    const auto timestamp = LidarInputStamp(frame);
    if (timestamp > 0) {
      row["timestamp_ns"] = timestamp;
      row["timestamp_domain"] = stamp_domain;
    }
    contents += row.dump() + '\n';
  }
  if (contents.empty()) throw std::runtime_error("No supported point cloud files were found.");
  const auto key = input.points_topic.empty() && !input.inspect_samples ? RecordingKey(source.u8string()) :
                                                                        RecordingKey(descriptor.dump());
  const auto directory = datasets / "local-point-clouds" / key;
  fs::create_directories(directory);
  const auto manifest = directory / "frames.jsonl";
  lidar_viewer::settings::AtomicWriteText(manifest, contents);
  auto session = ReadPreparedSession(manifest);
  if (const auto& capture = session.frames.front().capture)
    std::call_once(capture->indexed, [&] { capture->scans = std::move(frames); });
  return session;
}

void RegisterDrivingRecording(const fs::path& datasets, const fs::path& manifest)
{
  if (datasets.empty()) throw std::runtime_error("The datasets folder is unavailable.");
  const auto path = fs::canonical(manifest);
  const auto target = ReceiptPath(datasets, path);
  if (IsFile(target)) return;
  fs::create_directories(target.parent_path());
  const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
  const auto pending = target.parent_path() / (target.stem().u8string() + "-" + std::to_string(stamp) + ".pending");
  try {
    std::ofstream stream(pending, std::ios::binary | std::ios::trunc);
    stream.exceptions(std::ios::failbit | std::ios::badbit);
    stream << Json{{"type", "DrivingLibraryRecording"}, {"schema_version", 1}, {"manifest", path.u8string()}}.dump(2) << '\n';
    stream.close();
    fs::rename(pending, target);
  } catch (...) {
    std::error_code cleanup;
    fs::remove(pending, cleanup);
    if (!IsFile(target)) throw;
  }
}

bool IsRegisteredDrivingRecording(const fs::path& datasets, const fs::path& manifest)
{
  return !datasets.empty() && IsFile(ReceiptPath(datasets, manifest));
}

void UnregisterDrivingRecording(const fs::path& datasets, const fs::path& manifest)
{
  if (!datasets.empty()) fs::remove(ReceiptPath(datasets, manifest));
}
}
