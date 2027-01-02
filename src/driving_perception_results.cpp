#include "driving_perception_results.hpp"
#include "driving_road_review.hpp"
#include "track_review.hpp"

#include "perception/runtime_paths.hpp"

#include <Eigen/Geometry>
#include <lidar_viewer/config.hpp>
#include <lidar_viewer/platform.hpp>
#include <lidar_viewer/settings_io.hpp>
#include <openssl/evp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <memory>
#include <set>
#include <stdexcept>

namespace perception {
namespace {
namespace fs = std::filesystem;
using Json = nlohmann::json;

fs::path FrameFile(const fs::path& root, std::size_t index)
{
  return root / "frames" / (std::to_string(index) + ".json");
}

bool IsFile(const fs::path& file)
{
  std::error_code status;
  return fs::is_regular_file(file, status);
}

Json ReadFile(const fs::path& file, std::uintmax_t limit)
{
  if (!IsFile(file) || fs::file_size(file) > limit) throw std::runtime_error("Invalid driving perception result.");
  std::ifstream input(file, std::ios::binary);
  return Json::parse(input);
}

std::string Fingerprint(const fs::path& manifest, std::string_view suffix = {})
{
  std::ifstream input(manifest, std::ios::binary);
  auto digest = std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)>(EVP_MD_CTX_new(), EVP_MD_CTX_free);
  if (!input || !digest || EVP_DigestInit_ex(digest.get(), EVP_sha256(), nullptr) != 1)
    throw std::runtime_error("Unable to read the driving recording.");
  std::array<char, 32 * 1024> buffer{};
  while (input.read(buffer.data(), buffer.size()) || input.gcount() > 0) {
    if (EVP_DigestUpdate(digest.get(), buffer.data(), static_cast<std::size_t>(input.gcount())) != 1)
      throw std::runtime_error("Unable to check the driving recording.");
  }
  if (input.bad() || (!suffix.empty() && EVP_DigestUpdate(digest.get(), suffix.data(), suffix.size()) != 1))
    throw std::runtime_error("Unable to check the driving recording.");
  std::array<unsigned char, 32> bytes{};
  if (EVP_DigestFinal_ex(digest.get(), bytes.data(), nullptr) != 1)
    throw std::runtime_error("Unable to check the driving recording.");
  std::string text;
  constexpr std::string_view hex = "0123456789abcdef";
  for (auto byte : bytes) { text += hex[byte >> 4]; text += hex[byte & 15]; }
  return text;
}

std::string InputSignature(const DrivingSceneData& scene, DrivingCameraModel model)
{
  std::string signature = scene.scene;
  const auto append = [&](const fs::path& path) {
    std::error_code time_status, size_status;
    const auto size = fs::file_size(path, size_status);
    const auto stamp = fs::last_write_time(path, time_status).time_since_epoch().count();
    signature.push_back('\0');
    signature += path.u8string();
    signature.push_back('\0');
    if (!size_status && !time_status) signature += std::to_string(size) + "/" + std::to_string(stamp);
  };
  for (const auto index : scene.frames) {
    const auto& frame = scene.recording->frames.at(index);
    append(frame.scan);
    for (const auto& camera : frame.cameras) append(camera.image);
  }
  // Detector inference remains reusable when only association or motion changes.
  for (const auto* source : {"driving_perception.py", "driving_models.py", "fusion_association.py", "surround_filter.py"})
    append(ToolsDirectory() / source);
  if (PipelineFor(model).camera == CameraDetector::Off)
    append(ToolsDirectory() / "driving_lidar_geometry.py");
  if (PipelineFor(model).vision != VisionTracking::Motion3D) {
    for (const auto* source : {"driving_visual_tracking.py", "surround_relink.py", "camera_confirmation.py"})
      append(ToolsDirectory() / source);
  }
  const bool offline = OfflineOnly(model);
  const bool mini = model == DrivingCameraModel::AdaptiveMini || model == DrivingCameraModel::VehicleMini || offline;
  if (UsesTwoSweeps(model)) {
    if (model == DrivingCameraModel::DetailMini) {
      append(ToolsDirectory() / "fusion_detail.py");
      append(ToolsDirectory() / "fusion_detail_links.py");
      append(ToolsDirectory() / "fusion_crowd.py");
    }
    append(ToolsDirectory() / "fusion_sweeps.py");
    append(ToolsDirectory() / "fusion_static.py");
    append(ToolsDirectory() / "fusion_surface.py");
    append(ToolsDirectory() / "fusion_gaps.py");
    append(ToolsDirectory() / "fusion_temporal.py");
    append(ToolsDirectory() / "fusion_vehicle_review.py");
    append(ToolsDirectory() / "fusion_vehicle_shape.py");
    append(ToolsDirectory() / "fusion_vehicle_motion.py");
    append(ToolsDirectory() / "fusion_pedestrian_motion.py");
    append(ToolsDirectory() / "fusion_standing.py");
    append(ToolsDirectory() / "fusion_parked.py");
    append(ToolsDirectory() / "fusion_vehicle_overlap.py");
    append(ToolsDirectory() / "fusion_heading.py");
    append(ToolsDirectory() / "fusion_vehicle_face.py");
    append(ToolsDirectory() / "fusion_vehicle_face.json");
    append(scene.recording->manifest.parent_path() / "import.json");
  }
  if (offline) append(ToolsDirectory() / "fusion_offline.py");
  if (model == DrivingCameraModel::Frustum || model == DrivingCameraModel::MaskFrustum || mini) {
    for (const auto* source : {"driving_frustum.py", "surround_depth.py"})
      append(ToolsDirectory() / source);
  }
  if (model == DrivingCameraModel::MaskFrustum) append(ToolsDirectory() / "driving_frustum_mask.py");
  if (PipelineFor(model).fusion == FusionMethod::Temporal) {
    append(ToolsDirectory() / "driving_temporal.py");
    append(ToolsDirectory() / "driving_verification.py");
    append(ToolsDirectory() / "fusion_visibility.py");
  }
  if (model == DrivingCameraModel::PedestrianSweeps || PipelineFor(model).fusion == FusionMethod::Temporal) {
    for (const auto* source : {"driving_pedestrian_sweeps.py", "driving_frustum.py", "surround_depth.py"})
      append(ToolsDirectory() / source);
  }
  if (model == DrivingCameraModel::PedestrianMasks) {
    for (const auto* source : {"driving_mask_fusion.py", "driving_rfdetr.py", "pedestrian_mask_detection.py",
                               "pedestrian_depth_detection.py", "pedestrian_sparse_depth.py", "pedestrian_label_recovery.py",
                               "fusion_sweeps.py", "fusion_visibility.py", "fusion_alignment.py", "driving_frustum.py", "surround_depth.py",
                               "nuscenes_detection.py", "surround_appearance.py", "surround_relink.py"})
      append(ToolsDirectory() / source);
    append(scene.recording->manifest.parent_path() / "import.json");
  }
  if (model == DrivingCameraModel::VehicleMini) {
    append(ToolsDirectory() / "fusion_vehicle_links.py");
    append(ToolsDirectory() / "fusion_vehicle_signature.py");
    append(ToolsDirectory() / "surround_relink.py");
  }
  if (mini) {
    for (const auto* source : {"driving_adaptive.py", "fusion_tracker.py", "fusion_routing.py", "fusion_stationary.py",
                               "fusion_recovery.py", "fusion_scores.py", "fusion_visibility.py", "fusion_alignment.py",
                               "fusion_motion_mini.json",
                               "fusion_scores.json", "fusion_routing.json", "camera_cuboid_projection.py"})
      append(ToolsDirectory() / source);
  }
  const bool transfusion = UsesTransFusion(model);
  const auto model_key = transfusion ? "transfusion_model_dir" : "model_dir";
  std::ifstream config(lidar_viewer::UserConfigurationDirectory() / "detector.cfg");
  for (std::string line; std::getline(config, line);) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    const auto equal = line.find('=');
    if (equal == std::string::npos) continue;
    const auto key = line.substr(0, equal);
    if (key != "python" && key != model_key && key != "provider" && key != "managed_runtime") continue;
    signature.push_back('\0');
    signature += line;
    if (key == model_key) {
      const auto model_dir = fs::u8path(line.substr(equal + 1));
      if (transfusion) append(model_dir / "transfusion.onnx");
      else {
        append(model_dir / "pts_voxel_encoder.onnx");
        append(model_dir / "pts_backbone_neck_head.onnx");
      }
    }
  }
  return signature;
}

bool FittingRect(const std::array<double,4>& bounds, const SessionCamera& camera)
{
  if (!camera.geometry) return false;
  const auto [width, height] = camera.geometry->image_size;
  return bounds[0] >= 0 && bounds[1] >= 0 && bounds[0] < bounds[2] && bounds[1] < bounds[3] &&
         bounds[2] <= width && bounds[3] <= height;
}

double Number(const Json& object, const char* key, double low, double high)
{
  const auto value = object.at(key).get<double>();
  if (!std::isfinite(value) || value < low || value > high) throw std::runtime_error("Invalid perception measurement.");
  return value;
}

std::string LastLine(std::string log)
{
  const auto end = log.find_last_not_of("\n\r ");
  if (end == std::string::npos) return {};
  log.resize(end + 1);
  const auto begin = log.find_last_of("\n\r");
  return begin == std::string::npos ? log : log.substr(begin + 1);
}
}

const char* DrivingLidarModelID(DrivingCameraModel model)
{
  return UsesTransFusion(model) ? "transfusion" : "tiny";
}

bool SupportsDrivingModel(const DrivingSceneData& scene, DrivingCameraModel model)
{
  if (UsesTwoSweeps(model))
    return SupportsDrivingModel(scene, DrivingCameraModel::OfflineMini) && scene.frames.size() > 1 &&
           IsFile(scene.recording->manifest.parent_path() / "import.json");
  if (model == DrivingCameraModel::AdaptiveMini || model == DrivingCameraModel::VehicleMini ||
      model == DrivingCameraModel::OfflineMini)
    return scene.recording && !scene.frames.empty() && scene.recording->frames.at(scene.frames.front()).dataset == "nuscenes";
  if (!UsesTransFusion(model)) return true;
  if (!scene.recording || scene.frames.empty()) return false;
  const auto& dataset = scene.recording->frames.at(scene.frames.front()).dataset;
  return dataset == "argoverse2" || dataset == "nuscenes";
}

void DrivingPerceptionRun::Select(const DrivingSceneData& scene, const fs::path& root, DrivingCameraModel model,
                                  const fs::path& exact_run)
{
  if (Running()) throw std::runtime_error("Stop the current analysis before changing recordings or models.");
  if (root.empty()) throw std::runtime_error("The perception results folder is unavailable.");
  manifest_ = scene.recording->manifest;
  fingerprint_ = Fingerprint(manifest_);
  scene_ = scene.scene;
  model_ = model;
  indexes_ = scene.frames;
  cache_ = root / "v2" / (Fingerprint(manifest_, InputSignature(scene, model)).substr(0, 32) + "-" + DrivingCameraModelID(model));
  inference_cache_ = root.parent_path() / "driving-inference";
  ready_ = 0;
  complete_ = false;
  status_.clear();
  output_.clear();
  playback_permits_.clear();
  std::error_code status;
  std::vector<fs::path> runs;
  if (!exact_run.empty()) {
    if (!fs::equivalent(exact_run.parent_path().parent_path(), cache_, status))
      throw std::runtime_error("The evaluated run uses older recording assets or a different model configuration.");
    runs.push_back(exact_run);
  } else {
    for (const auto& entry : fs::directory_iterator(cache_, status)) runs.push_back(entry.path() / "result");
  }
  std::sort(runs.rbegin(), runs.rend());
  for (const auto& run : runs) {
    if (!VerifyCompletion(run)) continue;
    output_ = run;
    AdvanceCount();
    if (ready_ == indexes_.size()) { complete_ = true; return; }
    output_.clear();
    ready_ = 0;
  }
  if (!exact_run.empty()) throw std::runtime_error("The exact evaluated run is incomplete.");
}

void DrivingPerceptionRun::Start(const DrivingSceneData& scene, bool use_inference_cache)
{
  if (Running() || scene.scene != scene_ || scene.recording->manifest != manifest_ || cache_.empty())
    throw std::runtime_error("Select a driving recording before starting analysis.");
  const auto current = Fingerprint(manifest_, InputSignature(scene, model_)).substr(0, 32) + "-" + DrivingCameraModelID(model_);
  if (Fingerprint(manifest_) != fingerprint_ || cache_.filename().u8string() != current)
    throw std::runtime_error("The recording or model setup changed. Reopen the scene before analyzing it.");
  Launch(cache_, use_inference_cache);
}

void DrivingPerceptionRun::StartLive(const DrivingSceneData& scene, const fs::path& root, DrivingCameraModel model,
                                    std::size_t position, bool korean_road, bool access_lane)
{
  if (Running() || root.empty() || !scene.recording || position >= scene.frames.size())
    throw std::runtime_error("Choose a recording frame before starting live inference.");
  if (OfflineOnly(model))
    throw std::runtime_error("This model requires offline track refinement.");
  manifest_ = scene.recording->manifest;
  fingerprint_ = Fingerprint(manifest_);
  scene_ = scene.scene;
  model_ = model;
  indexes_.assign(scene.frames.begin() + position, scene.frames.end());
  Launch(root, false, position, korean_road, access_lane);
}

void DrivingPerceptionRun::Launch(const fs::path& root, bool use_inference_cache, std::optional<std::size_t> playback_start, bool korean_road, bool access_lane)
{
  fs::create_directories(root);
  const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
  const auto job = root / (std::to_string(stamp) + "-" + std::to_string(lidar_viewer::ProcessId()));
  if (!fs::create_directory(job)) throw std::runtime_error("Unable to create an analysis folder.");
  const auto result = job / "result";
  const auto script = ToolsDirectory() / "driving_perception.py";
  const auto lidar_python = lidar_viewer::ProjectResourcePath("python");
  std::vector<std::string> command{PythonExecutable().u8string(), "-u", script.u8string(), manifest_.u8string(),
      "--scene", scene_, "--output", result.u8string(), "--python-root", lidar_python.u8string(),
      "--detector-config", (lidar_viewer::UserConfigurationDirectory() / "detector.cfg").u8string(),
      "--native-dir", lidar_viewer::ExecutablePath().parent_path().u8string(), "--camera-model", DrivingCameraModelID(model_),
      "--lidar-threads", playback_start ? "0" : "1", "--camera-workers", "3"};
  if (use_inference_cache) command.insert(command.end(), {"--inference-cache", inference_cache_.u8string()});
  fs::path permits;
  if (playback_start) {
    if (PipelineFor(model_).camera != CameraDetector::Off) {
      command.insert(command.end(), {"--road-models", (root.parent_path() / "road-models").u8string()});
      if (korean_road) command.emplace_back("--korean-road");
      if (access_lane) command.emplace_back("--access-lane");
    }
    permits = job / "playback";
    fs::create_directories(permits / std::to_string(*playback_start));
    command.insert(command.end(), {"--playback-permits", permits.u8string(), "--playback-start",
                                   std::to_string(*playback_start), "--limit", std::to_string(indexes_.size())});
  }
  worker_.StartCommand(command, job / "run.log");
  output_ = result;
  playback_permits_ = std::move(permits);
  permitted_ = playback_start.value_or(0);
  complete_ = false;
  ready_ = 0;
  status_ = "Starting camera and LiDAR models…";
}

void DrivingPerceptionRun::AllowFrame(std::size_t position)
{
  if (!Running() || worker_.Stopping() || playback_permits_.empty() || position <= permitted_) return;
  fs::create_directory(playback_permits_ / std::to_string(position));
  permitted_ = position;
}

bool DrivingPerceptionRun::VerifyCompletion(const fs::path& folder) const
{
  const auto path = folder / "report.json";
  if (!IsFile(path)) return false;
  try {
    const auto report = ReadFile(path, 1024 * 1024);
    if (UsesTwoSweeps(model_) || model_ == DrivingCameraModel::PedestrianMasks) {
      const bool mask = model_ == DrivingCameraModel::PedestrianMasks;
      const auto& sources = report.at(mask ? "mask_scan_inputs" : "scan_pairs");
      if (!sources.is_array() || (mask ? sources.size() > 4 * indexes_.size()
                                       : sources.empty() || sources.size() >= indexes_.size())) return false;
      if (!sources.empty()) {
        const auto metadata = ReadFile(manifest_.parent_path() / "import.json", 1024 * 1024);
        const auto root = fs::canonical(fs::u8path(metadata.at("source").at("dataset").get<std::string>()));
        for (const auto& source : sources) {
          const auto scan = fs::canonical(fs::u8path(source.at("path").get<std::string>()));
          const auto relative = scan.lexically_relative(root);
          if (relative.empty() || *relative.begin() == ".." || scan.extension() != ".bin" || !IsFile(scan) ||
              fs::file_size(scan) > 80'000'000 || source.at("size") != fs::file_size(scan) ||
              source.at("sha256") != Fingerprint(scan)) return false;
        }
      }
    }
    return report.at("type") == "DrivingPerception" && report.at("schema_version") == 1 &&
           report.value("live_inference", false) == !playback_permits_.empty() &&
           report.at("scene") == scene_ && report.at("manifest_sha256") == fingerprint_ &&
           report.at("camera_model") == DrivingCameraModelID(model_) && report.at("frames") == indexes_.size();
  } catch (const std::exception&) { return false; }
}

void DrivingPerceptionRun::AdvanceCount()
{
  while (ready_ < indexes_.size() && HasFrame(indexes_[ready_])) ++ready_;
}

void DrivingPerceptionRun::Poll()
{
  if (!Running()) return;
  const bool cancelled = worker_.Stopping();
  worker_.Poll();
  AdvanceCount();
  if (worker_.Running()) {
    if (!cancelled && !ready_ && OfflineOnly(model_)) {
      const auto message = LastLine(worker_.LogTail(300));
      if (message.rfind("Perception ", 0) == 0 || message.rfind("Refining ", 0) == 0 ||
          message.rfind("Pedestrian crops ", 0) == 0) status_ = message;
    }
    return;
  }
  complete_ = !cancelled && ready_ == indexes_.size() && worker_.ExitCode().value_or(1) == 0 && VerifyCompletion(output_);
  if (complete_) status_.clear();
  else if (cancelled) status_ = "Analysis stopped";
  else {
    status_ = LastLine(worker_.LogTail(1600));
    if (status_.empty()) status_ = "The perception helper stopped before completing the scene.";
  }
}

void DrivingPerceptionRun::Cancel()
{
  if (Running()) {
    worker_.Cancel();
    status_ = "Stopping analysis…";
  }
}

bool DrivingPerceptionRun::HasFrame(std::size_t index) const
{
  return !output_.empty() && IsFile(FrameFile(output_, index));
}

static DrivingFrameResult ReadResult(const fs::path& folder, const std::string& scene,
                                     const SessionFrame& frame, std::size_t index, bool live = false)
{
  const auto data = ReadFile(FrameFile(folder, index), 8 * 1024 * 1024);
  if (data.at("type") != "DrivingPerceptionFrame" || data.at("schema_version") != 1 ||
      data.at("scene") != frame.scene || data.at("scene") != scene || data.at("frame") != frame.token ||
      !frame.timestamp_ns || data.at("timestamp_ns") != *frame.timestamp_ns || data.at("frame_index") != index ||
      !data.at("objects").is_array()) throw std::runtime_error("Perception result does not match the selected sensor frame.");
  DrivingFrameResult result;
  result.lidar_points = data.at("lidar_points").get<std::size_t>();
  result.camera_views = data.at("camera_views").get<std::size_t>();
  result.camera_cache_hits = data.value("camera_cache_hits", std::size_t{0});
  result.camera_views_skipped = data.value("camera_views_skipped", std::size_t{0});
  result.lidar_cached = data.value("lidar_cached", false);
  if (live && (!data.value("live_inference", false) || result.lidar_cached || result.camera_cache_hits ||
               data.value("pair_cached", false)))
    throw std::runtime_error("Live inference must return freshly computed sensor detections.");
  if (live) {
    const auto model_list = [&](const char* key, std::string& text) {
      const auto models = data.find(key);
      if (models == data.end() || !models->is_array()) return;
      for (const auto& name : *models) {
        const auto* label = name == "yolox_s" ? "YOLOX-s" : name == "centerpoint" ? "CenterPoint" :
                            name == "lane" ? "YOLOP" : name == "access_lane" ? "ACCESS Lab" :
                            name == "cone" ? "Cones" : nullptr;
        if (!label) continue;
        if (!text.empty()) text += ", ";
        text += label;
      }
    };
    model_list("gpu_models", result.gpu_models);
    model_list("gpu_fallback", result.gpu_fallback);
    const auto backend = data.value("gpu_backend", "OpenVINO");
    if (backend == "TensorRT" || backend == "OpenVINO") result.gpu_backend = backend;
    const auto provider = data.value("lidar_provider", "");
    if (provider == "TensorRT") result.lidar_device = "TensorRT";
    else if (provider == "CPUExecutionProvider") result.lidar_device = "CPU";
    else if (provider == "CUDAExecutionProvider") result.lidar_device = "CUDA";
    else if (provider == "EmptyScan") result.lidar_device = "No pillars";
    if (const auto road = data.find("road"); road != data.end()) {
      try {
        result.road = std::make_shared<RoadObservation>(DecodeLiveRoad(*road, frame, index));
        if (road->value("lane_unavailable", false)) result.road_status = "ACCESS Lab unavailable · YOLOP lanes";
        if (road->value("ocr_unavailable", false)) {
          if (!result.road_status.empty()) result.road_status += " · ";
          result.road_status += "Sign OCR unavailable";
        }
      } catch (const std::exception&) {
        result.road_status = "Road data rejected";
      }
    } else result.road_status = data.value("road_status", "");
  }
  if (result.camera_cache_hits > result.camera_views) throw std::runtime_error("Invalid cached camera count.");
  if (const auto ages = data.find("mask_scan_ages_ns"); ages != data.end()) {
    if (!ages->is_array() || ages->size() > 4) throw std::runtime_error("Invalid mask sweep history.");
    std::int64_t previous{};
    for (const auto& age : *ages) {
      if (!age.is_number_unsigned() || age > 220'000'000 || age <= previous)
        throw std::runtime_error("Mask sweep history must use ordered earlier scans.");
      previous = age.get<std::int64_t>();
    }
  }
  result.lidar_ms = Number(data, "lidar_ms", 0, 1.e8);
  if (data.contains("previous_scan_ns")) {
    result.previous_scan_ms = Number(data, "previous_scan_ns", 1, 1.e8) / 1.e6;
    result.pair_cached = data.at("pair_cached").get<bool>();
  }
  result.processing_ms = Number(data, "processing_ms", 0, 1.e8);
  if (const auto timing = data.find("pipeline_timing"); timing != data.end()) {
    result.timing = DrivingPipelineTiming{Number(*timing, "sensor_ms", 0., result.processing_ms),
                                          Number(*timing, "camera_ms", 0., result.processing_ms),
                                          Number(*timing, "fusion_tracking_ms", 0., result.processing_ms),
                                          Number(*timing, "mask_max_ms", 0., result.processing_ms)};
    if (timing->contains("lidar_startup_ms"))
      result.timing->lidar_startup_ms = Number(*timing, "lidar_startup_ms", 0., result.timing->sensor_ms);
    if (timing->contains("road_wait_ms"))
      result.timing->road_wait_ms = Number(*timing, "road_wait_ms", 0., result.processing_ms);
  }
  if (data.contains("alignment")) {
    const auto& stats = data.at("alignment");
    result.review_alignment = stats.at("review").get<bool>();
    for (const auto& [channel, entry] : stats.at("views").items()) {
      DrivingCameraAlignment item;
      item.pairs = entry.at("pairs").get<std::size_t>();
      item.scans = entry.at("scans").get<std::size_t>();
      if (item.scans > 5 || item.scans > item.pairs || item.pairs > 5 * 4096 || (!!item.scans != !!item.pairs))
        throw std::runtime_error("Invalid calibration observation counts.");
      if (item.pairs) {
        item.horizontal = Number(entry, "horizontal_deg", -180., 180.);
        item.vertical = Number(entry, "vertical_deg", -180., 180.);
        item.iou = Number(entry, "iou", 0., 1.);
        if (entry.contains("camera_shift_deg")) item.camera_shift = Number(entry, "camera_shift_deg", -180., 180.);
      }
      result.alignment.emplace(channel, item);
    }
  }
  const auto camera_hit = [&](const Json& evidence) {
    const auto channel = evidence.at("camera").get<std::string>();
    const auto found = std::find_if(frame.cameras.begin(), frame.cameras.end(), [&](const auto& camera) {
      return camera.channel == channel;
    });
    const auto bounds = evidence.at("bounds").get<std::array<double,4>>();
    if (found == frame.cameras.end() || !FittingRect(bounds, *found))
      throw std::runtime_error("Invalid supporting camera detection.");
    return FusionCameraEvidence{channel, bounds, Number(evidence, "iou", 0, 1), Number(evidence, "score", 0, 1)};
  };
  const auto count_returns = [&](const Json& count) {
    if (!count.is_number_unsigned() || count < 1 || count > result.lidar_points)
      throw std::runtime_error("Invalid pedestrian return count.");
    return count.get<std::size_t>();
  };
  if (data.contains("untracked_pedestrians")) {
    const auto& rows = data.at("untracked_pedestrians");
    if (!rows.is_array()) throw std::runtime_error("Invalid pedestrian detections.");
    for (const auto& row : rows) {
      const auto xy = row.at("ego_xy").get<std::array<double,2>>();
      if (!(std::hypot(xy[0], xy[1]) <= 31.)) throw std::runtime_error("Invalid pedestrian distance.");
      PedestrianDetection detection{camera_hit(row.at("evidence")), xy, count_returns(row.at("returns")), 0., {}, 0};
      if (row.contains("pair_separation_m") || row.contains("partner")) {
        detection.pair_separation = Number(row, "pair_separation_m", .4, 1.55);
        detection.partner = camera_hit(row.at("partner"));
        detection.partner_returns = count_returns(row.at("partner").at("lidar_returns"));
        if (detection.partner->channel != detection.evidence.channel || detection.partner_returns < 3 ||
            detection.returns < 3 || detection.partner_returns + detection.returns > result.lidar_points)
          throw std::runtime_error("Invalid pedestrian pair evidence.");
      }
      result.pedestrians.push_back(std::move(detection));
    }
  }
  std::set<std::string> ids;
  const auto decode = [&](const Json& row, bool filtered) {
    DrivingObject track;
    track.box.id = row.at("id").get<std::string>();
    track.box.label = row.at("class_name").get<std::string>();
    track.box.center = row.at("center").get<std::array<double,3>>();
    track.box.size = row.at("size").get<std::array<double,3>>();
    track.box.source_rotation = row.at("orientation_xyzw").get<std::array<double,4>>();
    const auto& q = track.box.source_rotation;
    const Eigen::Quaterniond orientation(q[3], q[0], q[1], q[2]);
    if (!std::isfinite(orientation.norm()) || std::abs(orientation.norm() - 1.) > 1.e-5)
      throw std::runtime_error("Invalid object orientation in perception result.");
    const auto direction = orientation * Eigen::Vector3d::UnitX();
    track.box.yaw_deg = std::atan2(direction.y(), direction.x()) * 57.29577951308232;
    track.ego_xy = row.at("ego_xy").get<std::array<double,2>>();
    track.distance = Number(row, "range_m", 0, 200);
    track.confidence = Number(row, "confidence", 0, 1);
    track.heading = Number(row, "heading_rad", -3.15, 3.15);
    track.coasting = row.at("coasting").get<bool>();
    track.interpolated = row.value("interpolated", false);
    track.backfilled = row.value("backfilled", false);
    track.velocity_refined = row.value("velocity_refined", false);
    track.previous_sweep = row.value("previous_sweep", false);
    track.temporal_update = row.contains("temporal_track") && !track.coasting;
    if (track.temporal_update && row.at("temporal_track") != track.box.id)
      throw std::runtime_error("Temporal update belongs to a different track.");
    if ((track.interpolated && !track.coasting) || (track.backfilled && track.coasting))
      throw std::runtime_error("Inconsistent offline tracking evidence.");
    track.recovered = row.at("camera_recovered").get<bool>();
    if (row.contains("rider_track")) {
      track.rider_track = row.at("rider_track").get<std::string>();
      if (track.box.label != "bicycle" || track.rider_track.empty() || track.rider_track.size() > 20 ||
          track.rider_track == track.box.id || track.rider_track.find_first_not_of("0123456789") != std::string::npos)
        throw std::runtime_error("Invalid rider track for bicycle.");
    }
    if (row.contains("input_id")) {
      const auto input = row.at("input_id").get<std::string>();
      if (input.rfind("track-", 0) != 0 || input.size() <= 6 || input.size() > 26 ||
          input.find_first_not_of("0123456789", 6) != std::string::npos)
        throw std::runtime_error("Invalid original track ID.");
      if (input.substr(6) != track.box.id) track.joined_from = input.substr(6);
    }
    if (row.contains("repair_returns")) {
      const auto& hits = row.at("repair_returns");
      if (!hits.is_number_unsigned() || hits < 3 || hits > result.lidar_points ||
          filtered || !track.interpolated || track.recovered ||
          !(track.box.label == "car" || track.box.label == "truck" || track.box.label == "bus"))
        throw std::runtime_error("Invalid evidence for the adjusted vehicle position.");
      track.repair_returns = hits.get<std::size_t>();
    }
    if (row.contains("identity_repair")) {
      const auto& info = row.at("identity_repair");
      if (filtered || track.joined_from.empty() ||
          !(track.box.label == "car" || track.box.label == "truck" || track.box.label == "bus"))
        throw std::runtime_error("Invalid vehicle identity repair.");
      track.identity_repair = DrivingIdentityRepair{Number(info, "step_m", 2., 100.),
                                                   Number(info, "overlap", .5, 1.)};
    }
    if (row.contains("parked_link")) {
      const auto& link = row.at("parked_link");
      const auto count = [&](const char* name) {
        const auto& value = link.at(name);
        if (!value.is_number_unsigned() || value > index)
          throw std::runtime_error("Invalid parked vehicle scan count.");
        return value.get<std::size_t>();
      };
      const DrivingParkedLink info{count("blocked"), count("surface"), count("scans")};
      const auto covered = info.blocked + info.surface;
      if (filtered || track.joined_from.empty() || info.scans < 3 || covered > info.scans ||
          3 * covered < 2 * info.scans ||
          !(track.box.label == "car" || track.box.label == "truck" || track.box.label == "bus"))
        throw std::runtime_error("Invalid parked vehicle association.");
      track.parked_link = info;
    }
    if (row.contains("vehicle_shape")) {
      const auto& shape = row.at("vehicle_shape");
      const auto& observations = shape.at("observed");
      const auto stationary = shape.at("stationary").get<bool>();
      if (!observations.is_number_unsigned() || observations < 4 ||
          !(track.box.label == "car" || track.box.label == "truck" || track.box.label == "bus"))
        throw std::runtime_error("Invalid vehicle size evidence.");
      track.vehicle_shape = DrivingVehicleShape{observations.get<std::size_t>(),
                                                Number(shape, "shift_m", 0., stationary ? 1. : .251), stationary};
    }
    track.heading_uncertain = row.value("heading_uncertain", false);
    if (track.heading_uncertain && row.contains("heading_review"))
      throw std::runtime_error("Inconsistent vehicle heading evidence.");
    if (row.contains("heading_review")) {
      const auto& info = row.at("heading_review");
      const auto source = info.at("source").get<std::string>();
      const auto correction = Number(info, "correction_deg", -180., 180.);
      const auto& count = info.at("observed");
      if (!(source == "image" || source == "shape" || source == "motion" || source == "consensus") ||
          !(track.box.label == "car" || track.box.label == "truck" || track.box.label == "bus") ||
          !count.is_number_unsigned() || count < 3 || std::abs(correction) <= 90.)
        throw std::runtime_error("Invalid heading correction.");
      track.heading_review = DrivingHeadingReview{source, count.get<std::size_t>(), correction};
    }
    if (row.contains("vehicle_review")) {
      const auto& info = row.at("vehicle_review");
      const auto& votes = info.at("support");
      const auto& scans = info.at("observed");
      if (!votes.is_number_unsigned() || !scans.is_number_unsigned() || votes < 4 ||
          votes > scans || votes.get<std::uint64_t>() < scans.get<std::uint64_t>() - votes.get<std::uint64_t>() ||
          info.at("original") != "car" || track.box.label != "truck" || filtered)
        throw std::runtime_error("Invalid vehicle class review.");
      track.vehicle_review = DrivingVehicleReview{votes.get<std::size_t>(), scans.get<std::size_t>(),
                                                  Number(info, "share", .70, 1.)};
    }
    if (row.contains("temporal_support")) {
      const auto& info = row.at("temporal_support");
      const auto& count = info.at("observations");
      const double score = Number(info, "measurement", 0., 1.);
      if (!count.is_number_unsigned() || count.get<std::uint64_t>() < 2 || score >= .35 ||
          track.coasting || filtered || track.box.label != "pedestrian")
        throw std::runtime_error("Invalid temporal detection evidence.");
      track.temporal_support = DrivingTemporalSupport{count.get<std::size_t>(), score, Number(info, "mean", .5, 1.)};
    }
    if (row.contains("gap_support")) {
      track.gap_support = row.at("gap_support").get<std::string>();
      const bool pedestrian = track.box.label == "pedestrian" &&
          (track.gap_support == "camera" || track.gap_support == "lidar" || track.gap_support == "occluded");
      const bool vehicle = track.gap_support == "vehicle" &&
          (track.box.label == "car" || track.box.label == "truck" || track.box.label == "bus");
      if (!track.interpolated || filtered || track.recovered || !(pedestrian || vehicle))
        throw std::runtime_error("Invalid gap evidence.");
    }
    track.frustum = row.value("frustum", false);
    track.frustum_returns = row.value("lidar_returns", std::size_t{0});
    if (!track.coasting && row.value("depth_hypothesis", false) && row.contains("depth_review")) {
      const auto& depth = row.at("depth_review");
      const auto current = count_returns(depth.at("current_returns"));
      const auto& aligned = depth.at("aligned_returns");
      const auto& scans = depth.at("sweeps");
      const auto& surface = depth.at("surface_rays");
      const auto& through = depth.at("through_rays");
      if (!track.frustum || !track.recovered || track.box.label != "pedestrian" || !scans.is_number_unsigned() ||
          scans < 1 || scans > 5 || !aligned.is_number_unsigned() || aligned < current || aligned > 20'000'000 ||
          !surface.is_number_unsigned() || surface > result.lidar_points ||
          !through.is_number_unsigned() || through > result.lidar_points)
        throw std::runtime_error("Invalid mask depth evidence.");
      track.mask_depth = DrivingMaskDepthEvidence{current, aligned.get<std::size_t>() - current,
          scans.get<std::size_t>() - 1, surface.get<std::size_t>(), through.get<std::size_t>()};
    }
    if (row.contains("sweep_support")) {
      const auto& sweeps = row.at("sweep_support");
      if (filtered || track.coasting || !track.frustum || !track.recovered || track.box.label != "pedestrian" ||
          !sweeps.is_array() || sweeps.size() < 3 || sweeps.size() > 4)
        throw std::runtime_error("Invalid pedestrian sweep evidence.");
      const bool aligned = row.value("motion_aligned", false);
      const double max_age = aligned ? 1150.001 : 360.001;
      std::set<std::size_t> sources;
      for (const auto& layer : sweeps) {
        const auto& source = layer.at("frame_index");
        const auto& stamp = layer.at("timestamp_ns");
        const auto& count = layer.at("point_count");
        const auto& points = layer.at("points");
        if (!source.is_number_unsigned() || !stamp.is_number_unsigned() || !count.is_number_unsigned() ||
            stamp > *frame.timestamp_ns || source > index || count < 1 || count > 4'000'000 ||
            !points.is_array() || points.size() != std::min(count.get<std::size_t>(), std::size_t{24}))
          throw std::runtime_error("Invalid source scan in pedestrian evidence.");
        const double age = static_cast<double>(*frame.timestamp_ns - stamp.get<std::int64_t>()) * 1.e-6;
        const bool current = track.sweep_evidence.empty();
        if (!sources.insert(source.get<std::size_t>()).second || current != (source == index) ||
            current != (age == 0.) || age > max_age ||
            (current && (count != track.frustum_returns || (!aligned && count > 6) || count > result.lidar_points)))
          throw std::runtime_error("Pedestrian sweep evidence does not match the current frame.");
        auto samples = points.get<std::vector<std::array<double, 3>>>();
        for (const auto& p : samples)
          if (std::any_of(p.begin(), p.end(), [](double coordinate) {
                return !std::isfinite(coordinate) || std::abs(coordinate) > 250.;
              })) throw std::runtime_error("Invalid pedestrian sweep return coordinates.");
        track.sweep_evidence.push_back({age, count.get<std::size_t>(), std::move(samples)});
      }
    }
    if (row.contains("sparse_probability") && !track.coasting)
      track.sparse_probability = Number(row, "sparse_probability", 0., 1.);
    if (row.contains("ray_support")) {
      const auto& rays = row.at("ray_support");
      auto remaining = result.lidar_points;
      const auto count = [&](const char* key) {
        const auto& value = rays.at(key);
        if (!value.is_number_unsigned() || value.get<std::uint64_t>() > remaining)
          throw std::runtime_error("Invalid number of LiDAR rays in perception result.");
        const auto amount = value.get<std::size_t>();
        remaining -= amount;
        return amount;
      };
      track.rays = DrivingRaySupport{count("surface"), count("blocked"), count("through")};
    }
    if (!row.at("velocity_ego").is_null()) track.velocity = row.at("velocity_ego").get<std::array<double,2>>();
    if (row.contains("vehicle_motion")) {
      const auto& model = row.at("vehicle_motion");
      const auto& count = model.at("observed");
      if (!count.is_number_unsigned() || count < 2 || track.coasting || !track.velocity ||
          track.velocity_refined || filtered || track.frustum ||
          !(track.box.label == "car" || track.box.label == "truck" || track.box.label == "bus") ||
          (count == 2) != model.at("residual_m").is_null())
        throw std::runtime_error("Invalid vehicle velocity evidence.");
      DrivingVehicleMotion motion{count.get<std::size_t>(), Number(model, "span_s", .32, 3.200001), {}};
      if (motion.observed > 2) motion.residual = Number(model, "residual_m", 0., 100.);
      track.vehicle_motion = motion;
    }
    if (row.contains("pedestrian_motion")) {
      const auto& info = row.at("pedestrian_motion");
      const auto& count = info.at("observed");
      const bool speed = info.at("velocity").get<bool>();
      if (!count.is_number_unsigned() || count < 4 || filtered || track.box.label != "pedestrian" ||
          (speed && (!track.velocity || track.velocity_refined)))
        throw std::runtime_error("Invalid pedestrian motion evidence.");
      track.pedestrian_motion = DrivingPedestrianMotion{count.get<std::size_t>(), Number(info, "residual", 0., .301),
                                                         Number(info, "shift", 0., .801), speed};
    }
    if (row.contains("standing_link")) {
      const auto& info = row.at("standing_link");
      const auto prior = info.at("previous").get<std::string>();
      if (track.box.label != "pedestrian" || filtered || track.coasting || prior.rfind("track-", 0) != 0 ||
          prior.size() <= 6 || prior.size() > 26 || prior.find_first_not_of("0123456789", 6) != std::string::npos ||
          prior.substr(6) == track.box.id)
        throw std::runtime_error("Invalid pedestrian ID transition.");
      track.standing_link = StandingTransition{prior.substr(6), Number(info, "step_m", 0., 100.),
                                            Number(info, "linked_m", 0., 1.601), info.at("repeated").get<bool>()};
    }
    if (row.contains("standing_speed")) {
      const auto& count = row.at("standing_speed");
      if (!count.is_number_unsigned() || count < 3 || count > 1000 || track.box.label != "pedestrian" || filtered ||
          !track.velocity || track.velocity_refined || (track.pedestrian_motion && track.pedestrian_motion->velocity))
        throw std::runtime_error("Invalid pedestrian velocity after ID correction.");
      track.standing_speed = count.get<std::size_t>();
    }
    if (row.contains("position_covariance_ego")) {
      const auto covariance = row.at("position_covariance_ego").get<std::array<double,3>>();
      const auto& [xx, xy, yy] = covariance;
      if (!std::isfinite(xx) || !std::isfinite(xy) || !std::isfinite(yy) || xx < 0. || yy < 0. || xx > 1.e5 || yy > 1.e5 ||
          std::abs(xy) > std::sqrt(xx * yy) + 1.e-8)
        throw std::runtime_error("Invalid track position covariance.");
      track.position_covariance = covariance;
    }
    track.trail = row.at("trail_ego").get<std::vector<std::array<double,2>>>();
    if (!ValidReviewBox(track.box) || !ids.insert(track.box.id).second || track.trail.size() > 10 ||
        !std::isfinite(track.ego_xy[0]) || !std::isfinite(track.ego_xy[1]))
      throw std::runtime_error("Invalid object in perception result.");
    for (const auto& evidence : row.at("camera_evidence")) {
      if (track.coasting) throw std::runtime_error("Unexpected camera detection on a predicted track.");
      track.evidence.push_back(camera_hit(evidence));
      if (!evidence.contains("frustum_points")) continue;
      const auto& hit = track.evidence.back();
      const auto& support = evidence.at("frustum_points");
      const auto method = support.at("method").get<std::string>();
      const auto& used = support.at("selected_count");
      const auto& excluded = support.at("rejected_count");
      const bool sparse_mask = method == "sparse_mask" && track.box.label == "pedestrian" &&
                               row.value("depth_route", "") == "sparse";
      if (!track.frustum || filtered || (method != "mask" && method != "box" && method != "box_fallback" && !sparse_mask) ||
          !used.is_number_unsigned() || used < 1 || used > result.lidar_points ||
          !excluded.is_number_unsigned() || excluded > result.lidar_points - used.get<std::size_t>())
        throw std::runtime_error("Invalid frustum return counts.");
      const auto samples = [&](const char* key, std::size_t count) {
        const auto& list = support.at(key);
        if (!list.is_array() || list.size() != std::min(count, std::size_t{96}))
          throw std::runtime_error("Invalid frustum return samples.");
        auto points = list.get<std::vector<std::array<double, 2>>>();
        const auto& [l, t, r, b] = hit.bounds;
        for (const auto& [u, v] : points)
          if (!std::isfinite(u) || !std::isfinite(v) || u < l - .01 || u > r + .01 || v < t - .01 || v > b + .01)
            throw std::runtime_error("Invalid frustum return projection.");
        return points;
      };
      const auto selected = used.get<std::size_t>(), rejected = excluded.get<std::size_t>();
      track.frustum_evidence.push_back({hit.channel, method, selected, rejected,
                                        samples("selected", selected), samples("rejected", rejected)});
    }
    if (row.contains("vehicle_relink")) {
      const auto& link = row.at("vehicle_relink");
      const auto channel = link.at("camera").get<std::string>();
      if (track.coasting || track.frustum || track.recovered || filtered || track.box.label != "car")
        throw std::runtime_error("Invalid camera evidence for a recovered vehicle identity.");
      std::optional<DrivingProjectedVehicleCrop> projected;
      if (const auto crop = link.find("projected_crop"); crop != link.end()) {
        const auto camera = std::find_if(frame.cameras.begin(), frame.cameras.end(), [&](const auto& stream) {
          return stream.channel == channel;
        });
        const auto bounds = crop->at("bounds").get<std::array<double, 4>>();
        const auto& returns = crop->at("returns");
        if (camera == frame.cameras.end() || !FittingRect(bounds, *camera) ||
            bounds[2] - bounds[0] < 32. || bounds[3] - bounds[1] < 28. ||
            !returns.is_number_unsigned() || returns < 8 || returns > result.lidar_points)
          throw std::runtime_error("Invalid LiDAR-projected crop for a recovered vehicle identity.");
        projected = DrivingProjectedVehicleCrop{bounds, returns.get<std::size_t>()};
      } else if (std::none_of(track.evidence.begin(), track.evidence.end(), [&](const auto& hit) {
                   return hit.channel == channel;
                 })) {
        throw std::runtime_error("Invalid camera evidence for a recovered vehicle identity.");
      }
      track.vehicle_relink = DrivingVehicleRelink{channel, Number(link, "similarity", .85, 1.),
          Number(link, "gap_s", 1.1, 4.800001), Number(link, "residual_m", 0., 5.341), projected};
    }
    if (row.contains("stationary_relink")) {
      const auto& link = row.at("stationary_relink");
      const auto& label = track.box.label;
      if (track.coasting || track.frustum || filtered || (label != "car" && label != "truck" && label != "bus"))
        throw std::runtime_error("Invalid stationary vehicle recovery.");
      const bool occluded = link.value("occlusion_supported", false);
      std::optional<DrivingRelinkHeight> height;
      std::optional<DrivingRelinkWeakReturn> weak;
      if (const auto support = link.find("height_support"); support != link.end()) {
        const auto& returns = support->at("shared_returns");
        if (occluded || !returns.is_number_unsigned() || returns < 4 || returns > result.lidar_points)
          throw std::runtime_error("Invalid stationary height evidence.");
        height = DrivingRelinkHeight{Number(*support, "shift_m", .48, .650001), returns.get<std::size_t>()};
      }
      if (const auto support = link.find("weak_support"); support != link.end()) {
        const auto& returns = support->at("shared_returns");
        if (occluded || height || !returns.is_number_unsigned() || returns < 8 || returns > result.lidar_points)
          throw std::runtime_error("Invalid evidence for a weak stationary vehicle return.");
        weak = DrivingRelinkWeakReturn{Number(*support, "score", .22, .35), returns.get<std::size_t>()};
      }
      const double max_residual = height ? .550001 : (occluded ? 1.300001 : 1.050001);
      track.stationary_relink = DrivingStationaryRelink{Number(link, "gap_s", weak ? 1.6 : 1.5, occluded ? 2.500001 : 6.000001),
                                                       Number(link, "residual_m", 0., max_residual), occluded, height, weak};
    }
    if (const auto relink = row.find("vehicle_shape_relink"); relink != row.end()) {
      const bool camera_history = relink->at("camera_history").get<bool>();
      const auto& pairs = relink->at("pairs");
      const double gap = Number(*relink, "gap_s", 1.1, camera_history ? 4.800001 : 2.550001);
      if (track.coasting || track.frustum || track.recovered || filtered || track.box.label != "car" ||
          track.vehicle_relink || track.stationary_relink ||
          !pairs.is_number_unsigned() || pairs < 14 || pairs > 640 || pairs > result.lidar_points)
        throw std::runtime_error("Invalid LiDAR body evidence for a recovered vehicle identity.");
      std::optional<DrivingShapeVelocity> velocity;
      if (const auto update = relink->find("velocity_update"); update != relink->end()) {
        const double before = Number(*update, "before_mps", 0., 100.);
        if (gap > 2.800001) throw std::runtime_error("Invalid LiDAR shape velocity update gap.");
        velocity = DrivingShapeVelocity{Number(*update, "displacement_m", 0., .520001),
            Number(*update, "prior_speed_mps", 0., .700001), before,
            Number(*update, "after_mps", 0., before + .000001)};
      }
      track.vehicle_shape_relink = DrivingVehicleShapeRelink{gap, Number(*relink, "residual_m", 0., 1.500001 + .8 * gap),
          Number(*relink, "span_m", .1, 20.), Number(*relink, "roof_error_m", 0., camera_history ? .190001 : .140001),
          pairs.get<std::size_t>(), camera_history, velocity};
    }
    if (const auto surface = row.find("vehicle_surface"); surface != row.end()) {
      const auto channel = surface->at("camera").get<std::string>();
      const auto& returns = surface->at("returns");
      if (track.coasting || track.frustum || track.recovered || filtered || track.box.label != "car" ||
          !returns.is_number_unsigned() || returns < 5 || returns > result.lidar_points ||
          std::none_of(track.evidence.begin(), track.evidence.end(), [&](const auto& hit) { return hit.channel == channel; }))
        throw std::runtime_error("Invalid vehicle range evidence.");
      std::optional<double> point_age;
      if (surface->contains("point_age_ms")) point_age = Number(*surface, "point_age_ms", 0., 50.001);
      track.vehicle_surface = DrivingVehicleSurface{channel, returns.get<std::size_t>(),
          Number(*surface, "residual_m", point_age ? -.50 : -.40, point_age ? .50 : .62),
          Number(*surface, "span_m", .65, 71.), Number(*surface, "camera_age_ms", 0., point_age ? 54. : 75.), point_age};
    }
    if (const auto score = row.find("occlusion_confidence"); score != row.end()) {
      const auto& label = track.box.label;
      const double before = Number(*score, "before", 0., 1.);
      const double prior = Number(*score, "prior", before, track.confidence);
      if (filtered || (label != "car" && label != "truck" && label != "bus") || prior <= before)
        throw std::runtime_error("Invalid occlusion confidence evidence.");
      track.occlusion_confidence = DrivingOcclusionConfidence{Number(*score, "coverage_s", 0., 6.000001), before, prior};
    }
    if (row.contains("detail_returns")) {
      if (filtered || track.box.label != "pedestrian" || track.evidence.empty())
        throw std::runtime_error("Invalid pedestrian detail evidence.");
      track.detail_returns = count_returns(row.at("detail_returns"));
    }
    if (row.contains("pair_separation_m")) {
      if (track.detail_returns < 3 || track.coasting) throw std::runtime_error("Invalid pedestrian pair support.");
      track.pair_separation = Number(row,"pair_separation_m",.4,1.55);
    }
    if (row.contains("detail_link")) {
      const auto& link = row.at("detail_link");
      const auto& count = link.at("observations");
      if (!track.detail_returns || track.coasting || !count.is_number_unsigned() || count < 3)
        throw std::runtime_error("Invalid pedestrian link evidence.");
      track.detail_link = PedestrianLink{Number(link, "gap_s", .000001, 2.1), count.get<std::size_t>()};
    }
    if (row.contains("detail_extension")) {
      const auto& extension = row.at("detail_extension");
      const auto& count = extension.at("observations");
      const double offset = Number(extension, "offset_s", -1.55, 1.55);
      const auto source = extension.at("source").get<std::string>();
      if ((source != "crop" && source != "full" && source != "pair") ||
          (source == "pair") != (track.pair_separation > 0.) ||
          !track.detail_returns || track.coasting || track.detail_link || !count.is_number_unsigned() ||
          count < 3 || offset == 0.)
        throw std::runtime_error("Invalid pedestrian endpoint evidence.");
      track.detail_extension = PedestrianExtension{
        offset, Number(extension, "residual_m", 0., .24 + .10 * std::abs(offset)), count.get<std::size_t>(), source};
    }
    if (row.contains("surface_review") != filtered)
      throw std::runtime_error("Filtered tracks must be separate from evaluated objects.");
    if (filtered) {
      const auto& values = row.at("surface_review");
      const auto count = [&](const char* name) {
        const auto& value = values.at(name);
        if (!value.is_number_unsigned() || value.get<std::uint64_t>() > 64)
          throw std::runtime_error("Invalid surface review count.");
        return value.get<std::size_t>();
      };
      const DrivingSurfaceReview review{count("observed"), count("visible"), count("repeated"), count("camera_support")};
      if (track.box.label != "pedestrian" || !review.repeated || review.repeated > review.visible ||
          review.visible > review.observed || review.camera_support > review.observed)
        throw std::runtime_error("Inconsistent surface review evidence.");
      track.surface_review = review;
    }
    return track;
  };
  for (const auto& row : data.at("objects")) result.objects.push_back(decode(row, false));
  if (data.contains("review_candidates")) {
    const auto& candidates = data.at("review_candidates");
    if (!candidates.is_array()) throw std::runtime_error("Invalid surface review list.");
    for (const auto& row : candidates) result.review_candidates.push_back(decode(row, true));
  }
  return result;
}

std::optional<DrivingFrameResult> ReadDrivingFrameResult(const fs::path& run, const SessionFrame& frame,
                                                        std::size_t index, bool live)
{
  if (!IsFile(FrameFile(run, index))) return {};
  return ReadResult(run, frame.scene, frame, index, live);
}

std::array<fs::path, 2> FindDrivingSweepRuns(const fs::path& root, const DrivingSceneData& scene, DrivingCameraModel candidate)
{
  const auto digest = Fingerprint(scene.recording->manifest);
  std::array<fs::path, 2> runs;
  std::array<fs::file_time_type, 2> stamps;
  std::error_code status;
  for (const auto& entry : fs::directory_iterator(root, status)) {
    const auto run = entry.path() / "result";
    const auto receipt_file = run / "report.json";
    const auto modified = fs::last_write_time(receipt_file, status);
    if (status) continue;
    try {
      const auto receipt = ReadFile(receipt_file, 1024 * 1024);
      if (receipt.at("type") != "DrivingPerception" || receipt.at("schema_version") != 1 ||
          receipt.at("scene") != scene.scene || receipt.at("manifest_sha256") != digest ||
          receipt.at("frames") != scene.frames.size() || receipt.at("live_inference") != true) continue;
      const auto& model = receipt.at("camera_model");
      if (model != "yolox_s" && model != DrivingCameraModelID(candidate)) continue;
      const auto index = model == "yolox_s" ? 0u : 1u;
      if (runs[index].empty() || modified > stamps[index]) {
        runs[index] = run;
        stamps[index] = modified;
      }
    } catch (const std::exception&) {
      // A stopped run or one using an older receipt cannot be used in the pair.
    }
  }
  return runs;
}

nlohmann::json ReadDrivingSweepComparison(const fs::path& path, const DrivingSceneData& scene)
{
  auto report = ReadFile(path, 16 * 1024 * 1024);
  const auto digest = Fingerprint(scene.recording->manifest);
  const auto candidate = report.at("candidate_model").get<std::string>();
  const bool masks = candidate == "rfdetr_causal";
  if (report.at("type") != "DrivingFusionComparison" || report.at("schema_version") != 1 ||
      report.at("scene") != scene.scene || report.at("manifest_sha256") != digest ||
      report.at("baseline_model") != "yolox_s" || (!masks && candidate != "temporal_yolox_s") ||
      !report.at("changes").is_array())
    throw std::runtime_error("Choose a pedestrian comparison for the open recording and calibration.");
  for (const auto* model : {"yolox_s", candidate.c_str()}) {
    auto& entry = report.at("models").at(model);
    const auto run = fs::canonical(fs::u8path(entry.at("directory").get<std::string>()));
    const auto receipt = ReadFile(run / "report.json", 1024 * 1024);
    if (receipt.at("type") != "DrivingPerception" || receipt.at("schema_version") != 1 ||
        receipt.at("scene") != scene.scene || receipt.at("manifest_sha256") != digest ||
        receipt.at("camera_model") != model || receipt.at("frames") != scene.frames.size() ||
        !receipt.at("live_inference").get<bool>() || receipt.at("lidar_weights_sha256") != report.at("lidar_weights_sha256"))
      throw std::runtime_error("The comparison does not contain two causal runs from this recording.");
    entry["directory"] = run.u8string();
  }
  const auto check_changes = [&](const nlohmann::json& changes) {
    if (!changes.is_array()) throw std::runtime_error("Invalid detection changes in the sweep comparison.");
    for (const auto& row : changes) {
      const auto event = row.value("event", "detection");
      if (!row.at("scene_frame").is_number_unsigned() || row.at("scene_frame") < 1 ||
          row.at("scene_frame") > scene.frames.size() || !row.at("kind").is_string() ||
          (event != "detection" && event != "false_positive" && event != "id_switch") ||
          (row.at("outcome") != "single_only" && row.at("outcome") != (masks ? "masks_only" : "sweeps_only")) ||
          (row.contains("coasting") && !row.at("coasting").is_boolean()) ||
          (!row.at("lidar_points").is_null() && !row.at("lidar_points").is_number_unsigned()))
        throw std::runtime_error("Invalid detection change in the sweep comparison.");
      if (row.contains("unscored_label")) {
        const auto& label = row.at("unscored_label");
        if (event != "false_positive" || !label.at("id").is_string() || !label.at("class_name").is_string() ||
            !label.at("distance_m").is_number() || label.at("distance_m") < 0. || label.at("distance_m") > .5)
          throw std::runtime_error("Invalid nearby label in the sweep comparison.");
      }
    }
  };
  check_changes(report.at("changes"));
  if (report.contains("measured_changes")) check_changes(report.at("measured_changes"));
  return report;
}

std::optional<DrivingFrameResult> DrivingPerceptionRun::Frame(const SessionFrame& frame, std::size_t index) const
{
  if (!HasFrame(index)) return {};
  // A saved check can also come from a run without cache hits. Only frames
  // requested by the active playback worker belong to the live display.
  const bool playback = !playback_permits_.empty();
  auto result = ReadResult(output_, scene_, frame, index, playback);
  result.current_playback = playback;
  return result;
}

std::vector<DrivingPedestrianLabelGap> ReadDrivingPedestrianLabelGaps(const fs::path& run, const DrivingSceneData& scene)
{
  if (!scene.recording) throw std::runtime_error("Choose a driving recording.");
  const auto report = ReadFile(run / "report.json", 1024 * 1024);
  const auto list = ReadFile(run / kPedestrianLabelGaps, 64 * 1024 * 1024);
  const auto& session = *scene.recording;
  const auto& rows = list.at("rows");
  if (list.at("type") != "DrivingPedestrianLabelGaps" || list.at("schema_version") != 1 ||
      report.at("type") != "DrivingPerception" || report.at("schema_version") != 1 ||
      report.at("frames") != scene.frames.size() || report.at("scene") != scene.scene ||
      list.at("scene") != scene.scene || list.at("camera_model") != report.at("camera_model") ||
      list.at("manifest_sha256") != report.at("manifest_sha256") ||
      list.at("manifest_sha256") != Fingerprint(session.manifest) || !rows.is_array()) {
    throw std::runtime_error("Pedestrian candidates do not match this completed analysis.");
  }
  std::vector<DrivingPedestrianLabelGap> result;
  std::optional<std::size_t> previous;
  for (const auto& row : rows) {
    const auto index = row.at("frame_index").get<std::size_t>();
    const auto at = std::lower_bound(scene.frames.begin(), scene.frames.end(), index);
    if (at == scene.frames.end() || *at != index || (previous && index <= *previous))
      throw std::runtime_error("A pedestrian candidate references an invalid or repeated frame.");
    previous = index;
    const auto& frame = session.frames.at(index);
    const auto& detections = row.at("detections");
    if (frame.scene != scene.scene || row.at("frame") != frame.token || !frame.timestamp_ns ||
        row.at("timestamp_ns") != *frame.timestamp_ns || !detections.is_array()) {
      throw std::runtime_error("A pedestrian candidate does not match its LiDAR capture.");
    }
    const auto position = static_cast<std::size_t>(at - scene.frames.begin());
    std::set<std::pair<std::string, std::array<double, 4>>> seen;
    for (const auto& detection : detections) {
      const auto channel = detection.at("camera").get<std::string>();
      const auto bounds = detection.at("bounds").get<std::array<double, 4>>();
      const auto camera = std::find_if(frame.cameras.begin(), frame.cameras.end(), [&](const auto& view) {
        return view.channel == channel;
      });
      if (camera == frame.cameras.end() || !camera->timestamp_ns || camera->timestamp_domain != frame.timestamp_domain ||
          detection.at("camera_timestamp_ns") != *camera->timestamp_ns || !FittingRect(bounds, *camera) ||
          !seen.emplace(channel, bounds).second) {
        throw std::runtime_error("A pedestrian candidate does not match a unique calibrated camera box.");
      }
      result.push_back({position, channel, bounds, Number(detection, "score", .50, 1.)});
    }
  }
  return result;
}

namespace {
void VerifyPedestrianProposal(const Json& result, const DrivingSceneData& scene, DrivingCameraModel model,
                              std::size_t index, const DrivingPedestrianLabelGap& gap)
{
  const auto& frame = scene.recording->frames.at(scene.frames.at(gap.position));
  if (result.at("type") != "DrivingPedestrianProposal" || result.at("schema_version") != 1 ||
      result.at("scene") != frame.scene || result.at("frame") != frame.token || !frame.timestamp_ns ||
      result.at("timestamp_ns") != *frame.timestamp_ns || result.at("camera_model") != DrivingCameraModelID(model) ||
      result.at("candidate_index") != index || result.at("camera") != gap.camera || result.at("bounds") != gap.bounds ||
      result.at("manifest_sha256") != Fingerprint(scene.recording->manifest))
    throw std::runtime_error("The 3D proposal belongs to a different camera candidate.");
}

std::optional<DrivingPedestrianProposal> DecodePedestrianProposal(const Json& row, std::size_t index,
                                                                  const DrivingPedestrianLabelGap& gap)
{
  if (row.is_null()) return {};
  ReviewBox box;
  box.id = "pedestrian-draft-" + std::to_string(index);
  box.label = row.at("class_name").get<std::string>();
  box.center = row.at("center").get<std::array<double, 3>>();
  box.size = row.at("size").get<std::array<double, 3>>();
  box.source_rotation = row.at("orientation_xyzw").get<std::array<double, 4>>();
  const auto& q = box.source_rotation;
  const Eigen::Quaterniond orientation(q[3], q[0], q[1], q[2]);
  const auto heading = orientation * Eigen::Vector3d::UnitX();
  box.yaw_deg = std::atan2(heading.y(), heading.x()) * 57.29577951308232;
  if (box.label != "pedestrian" || !ValidReviewBox(box) || !std::isfinite(orientation.norm()) ||
      std::abs(orientation.norm() - 1.) > 1.e-5) throw std::runtime_error("Invalid 3D pedestrian geometry.");
  const auto mode = row.at("mode").get<std::string>();
  const auto& support = row.at("support");
  const bool temporal = mode == "subject_aligned" || mode == "ego_aligned_multi_sweep";
  if (!support.is_array() || support.empty() || support.size() > (temporal ? 4 : (mode == "single_scan" ? 1 : 2)) ||
      (temporal && support.size() < 3) || (!temporal && mode != "single_scan" && mode != "ego_aligned_pair"))
    throw std::runtime_error("Invalid pedestrian sweep support.");
  std::size_t returns{};
  double previous_age = -1.;
  for (const auto& sweep : support) {
    const auto age = Number(sweep, "age_ms", 0., temporal ? 220. : (mode == "single_scan" ? 0. : 100.));
    const auto& count = sweep.at("returns");
    if (age <= previous_age || !count.is_number_unsigned() || count < 1 || count > 4'000'000)
      throw std::runtime_error("Invalid pedestrian return count or sweep timestamp.");
    returns += count.get<std::size_t>();
    previous_age = age;
  }
  const auto score = Number(row, "confidence", .50, 1.);
  const auto iou = Number(row, "reprojection_iou", .35, 1.);
  if (returns < 4 || returns != row.at("lidar_returns") || score != gap.score || score * iou < .349999)
    throw std::runtime_error("Insufficient measured pedestrian proposal evidence.");
  std::optional<double> speed;
  if (temporal) speed = Number(row, "speed_mps", 0., 3.500001);
  return DrivingPedestrianProposal{box, mode, returns, support.size(), iou, score, speed};
}

bool DirectLabelEvidence(const DrivingObject& object)
{
  return !(object.frustum || object.recovered || object.previous_sweep || object.vehicle_surface ||
      object.sparse_probability || object.temporal_support || (object.stationary_relink && object.stationary_relink->weak_support));
}

std::size_t LabelReturnCount(const DrivingObject& object)
{
  return std::max({object.frustum_returns, object.detail_returns, object.rays ? object.rays->surface : 0});
}

Json MeasuredLabelObservation(const SessionFrame& frame, const DrivingObject& object, bool direct)
{
  const auto& box = object.box;
  auto cameras = Json::array();
  for (const auto& hit : object.evidence) cameras.push_back(hit.channel);
  Json row{{"frame", frame.token}, {"timestamp_ns", *frame.timestamp_ns}, {"timestamp_domain", frame.timestamp_domain},
      {"class_name", box.label}, {"evidence", direct ? "observed" : "camera_assisted"},
      {"source_track_id", object.joined_from.empty() ? box.id : object.joined_from},
      {"confidence", object.confidence}, {"camera_support", std::move(cameras)},
      {"box_lidar", {{"center_m", box.center}, {"size_m", box.size}, {"orientation_xyzw", ReviewBoxOrientation(box)}}}};
  if (!direct) row["lidar_support"] = LabelReturnCount(object);
  return row;
}

Json PedestrianObservation(const SessionFrame& frame, const DrivingPedestrianProposal& proposal,
                           const std::vector<std::string>& cameras)
{
  const auto& box = proposal.box;
  Json recovery{{"method", proposal.mode}, {"sweeps", proposal.sweeps}, {"reprojection_iou", proposal.reprojection_iou}};
  if (proposal.speed) recovery["speed_mps"] = *proposal.speed;
  return Json{{"frame", frame.token}, {"timestamp_ns", *frame.timestamp_ns},
      {"timestamp_domain", frame.timestamp_domain}, {"class_name", "pedestrian"}, {"evidence", "camera_assisted"},
      {"confidence", proposal.score}, {"camera_support", cameras}, {"lidar_support", proposal.returns},
      {"recovery", std::move(recovery)}, {"box_lidar", {{"center_m", box.center}, {"size_m", box.size},
                                {"orientation_xyzw", ReviewBoxOrientation(box)}}}};
}

void WritePedestrianDraft(const fs::path& path, const fs::path& tracklets, std::string_view id, std::string_view scene,
                          DrivingCameraModel model, Json observations)
{
  const Json track{{"scene", scene}, {"profile", DrivingCameraModelID(model)}, {"track_id", id},
                   {"source", "driving_perception"}, {"observations", std::move(observations)}};
  const auto content = track.dump() + '\n';
  if (fs::file_size(tracklets) == 0) lidar_viewer::settings::AtomicWriteText(tracklets, content);
  lidar_viewer::settings::AtomicWriteText(path, content);
}
}

std::optional<DrivingPedestrianProposal> ReadDrivingPedestrianProposal(const fs::path& file, const DrivingSceneData& scene,
    DrivingCameraModel model, std::size_t index, const DrivingPedestrianLabelGap& gap)
{
  const auto result = ReadFile(file, 64 * 1024);
  VerifyPedestrianProposal(result, scene, model, index, gap);
  return DecodePedestrianProposal(result.at("proposal"), index, gap);
}

fs::path PrepareDrivingPedestrianDraft(const fs::path& tracklets, const SessionFrame& frame, DrivingCameraModel model,
    const DrivingPedestrianLabelGap& gap, const DrivingPedestrianProposal& proposal)
{
  const auto draft = tracklets.parent_path() / (proposal.box.id + ".jsonl");
  if (!IsFile(draft)) WritePedestrianDraft(draft, tracklets, proposal.box.id, frame.scene, model,
      Json::array({PedestrianObservation(frame, proposal, {gap.camera})}));
  return draft;
}

DrivingPedestrianClip ReadDrivingPedestrianClip(const fs::path& file, const fs::path& run,
    const DrivingSceneData& scene, DrivingCameraModel model, std::size_t index,
    const std::vector<DrivingPedestrianLabelGap>& gaps)
{
  const auto result = ReadFile(file, 256 * 1024);
  const auto& anchor_gap = gaps.at(index);
  VerifyPedestrianProposal(result, scene, model, index, anchor_gap);
  const auto& session = *scene.recording;
  const auto anchor_time = *session.frames.at(scene.frames.at(anchor_gap.position)).timestamp_ns;
  const auto& clip = result.at("clip");
  const auto& rows = clip.at("frames");
  if (!rows.is_array()) throw std::runtime_error("Invalid pedestrian clip.");
  DrivingPedestrianClip decoded;
  auto& focus = decoded.focus;
  focus.appearance = clip.at("appearance").get<bool>();
  focus.linked_id = clip.at("linked_track_id").get<std::string>();
  std::size_t cursor{};
  for (std::size_t position = 0; position < scene.frames.size(); ++position) {
    const auto frame_index = scene.frames[position];
    const auto& frame = session.frames.at(frame_index);
    if (!frame.timestamp_ns || std::abs(*frame.timestamp_ns - anchor_time) > 1'050'000'000) continue;
    const auto& row = rows.at(cursor++);
    if (row.at("timestamp_ns") != *frame.timestamp_ns || row.at("frame") != frame.token)
      throw std::runtime_error("The pedestrian clip references a different capture.");
    if (position == anchor_gap.position &&
        (row.at("candidate_index") != index || row.at("proposal") != result.at("proposal")))
      throw std::runtime_error("The pedestrian clip lost its selected proposal.");
    if (row.contains("proposal")) {
      const auto observation_index = row.at("candidate_index").get<std::size_t>();
      const auto& gap = gaps.at(observation_index);
      const auto box = DecodePedestrianProposal(row.at("proposal"), observation_index, gap);
      const auto cameras = row.at("cameras").get<std::vector<std::string>>();
      const std::set unique(cameras.begin(), cameras.end());
      if (gap.position != position || !box || !unique.count(gap.camera) || unique.size() != cameras.size() ||
          std::any_of(cameras.begin(), cameras.end(), [&](const auto& channel) {
            return std::none_of(gaps.begin(), gaps.end(), [&](const auto& candidate) {
              return candidate.position == position && candidate.camera == channel;
            });
          })) throw std::runtime_error("A clip proposal has inconsistent camera evidence.");
      focus.proposed_frames.push_back(frame_index);
      decoded.boxes.push_back({frame_index, *box, cameras});
    } else if (row.contains("track_id")) {
      const auto observed = ReadResult(run, scene.scene, frame, frame_index);
      const auto hit = std::find_if(observed.objects.begin(), observed.objects.end(), [&](const auto& object) {
        return object.box.id == focus.linked_id && object.box.label == "pedestrian" && !object.coasting &&
               !object.interpolated && !object.backfilled;
      });
      if (focus.linked_id.empty() || row.at("track_id") != focus.linked_id ||
          hit == observed.objects.end()) throw std::runtime_error("The linked pedestrian observation is unavailable.");
      if (!DirectLabelEvidence(*hit)) {
        if (hit->evidence.empty() || LabelReturnCount(*hit) < 3)
          throw std::runtime_error("The linked observation has insufficient camera and LiDAR evidence.");
        decoded.existing_assisted.push_back(MeasuredLabelObservation(frame, *hit, false));
      }
      focus.measured_frames.push_back(frame_index);
    } else {
      const auto reason = row.at("reason").get<std::string>();
      if (reason != "no_observation" && reason != "ambiguous_identity" &&
          reason != "existing_weak_box" && reason != "conflicting_track_ids")
        throw std::runtime_error("Invalid pedestrian clip review reason.");
      focus.flags.push_back({frame_index, reason});
    }
  }
  if (cursor != rows.size() || decoded.boxes.empty() || focus.linked_id.empty() != focus.measured_frames.empty())
    throw std::runtime_error("The pedestrian clip does not cover the selected scans.");
  return decoded;
}

fs::path PrepareDrivingPedestrianClip(const fs::path& tracklets, const PreparedSession& session, DrivingCameraModel model,
                                     const std::string& id, const DrivingPedestrianClip& clip)
{
  const auto draft = tracklets.parent_path() / (id + "-clip.jsonl");
  auto observations = Json::array();
  for (const auto& box : clip.boxes) {
    auto row = PedestrianObservation(session.frames.at(box.frame), box.proposal, box.cameras);
    row["recovery"]["association"] = clip.focus.appearance ? "motion_and_appearance" : "motion";
    observations.push_back(std::move(row));
  }
  for (const auto& row : clip.existing_assisted) observations.push_back(row);
  WritePedestrianDraft(draft, tracklets, id, session.frames.at(clip.boxes.front().frame).scene, model, std::move(observations));
  return draft;
}

// Use the recording export's evidence rules even for a single paused prediction.
static bool LabelCandidate(const DrivingObject& object)
{
  if (object.coasting || object.interpolated || object.backfilled) return false;
  return DirectLabelEvidence(object) ||
         (object.box.label == "pedestrian" && !object.evidence.empty() && LabelReturnCount(object) >= 3);
}

fs::path PrepareDrivingFrameLabels(const fs::path& run, const SessionFrame& frame, std::size_t index,
                                   DrivingCameraModel model, bool live)
{
  if (run.empty() || frame.timestamp_domain.empty()) throw std::runtime_error("Missing frame source or capture clock.");
  const auto result = ReadResult(run, frame.scene, frame, index, live);
  const auto path = run / "auto-labels" / ("frame-" + std::to_string(index)) / "tracklets.jsonl";
  std::string lines;
  for (const auto& object : result.objects) {
    if (!LabelCandidate(object)) continue;
    const auto point = MeasuredLabelObservation(frame, object, DirectLabelEvidence(object));
    lines += Json{{"scene", frame.scene}, {"profile", DrivingCameraModelID(model)},
                  {"track_id", object.box.id}, {"source", "driving_perception"},
                  {"source_track_ids", Json::array({point.at("source_track_id")})},
                  {"observations", Json::array({point})}}.dump() + '\n';
  }
  if (lines.empty()) throw std::runtime_error("No measured boxes on this frame. Choose another frame.");
  fs::create_directories(path.parent_path());
  if (!IsFile(path)) lidar_viewer::settings::AtomicWriteText(path, lines);
  else {
    std::ifstream input(path, std::ios::binary);
    const std::string existing{std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
    if (existing != lines) throw std::runtime_error("The detections changed. Run inference again to start a new revision.");
  }
  return path;
}

fs::path PrepareDrivingLabelCandidates(const fs::path& run, const DrivingSceneData& scene, bool allow_empty)
{
  if (!scene.recording || scene.frames.empty()) throw std::runtime_error("Choose a driving recording.");
  const auto report_file = run / "report.json";
  const auto report = ReadFile(report_file, 1024 * 1024);
  const auto& session = *scene.recording;
  const auto manifest_hash = Fingerprint(session.manifest);
  const auto profile = report.at("camera_model").get<std::string>();
  if (report.at("type") != "DrivingPerception" || report.at("schema_version") != 1 ||
      report.at("scene") != scene.scene || report.at("manifest_sha256") != manifest_hash ||
      report.at("frames") != scene.frames.size() || profile.empty()) {
    throw std::runtime_error("Choose a completed analysis for this recording.");
  }
  const auto destination = run / "auto-labels" / "tracklets.jsonl";
  const auto supplemental = destination.parent_path() / kCameraAssistedTracklets;
  if (IsFile(destination) && IsFile(supplemental)) return destination;
  std::map<std::string, Json> tracks, assisted;
  for (const auto index : scene.frames) {
    const auto& frame = session.frames.at(index);
    if (frame.timestamp_domain.empty()) throw std::runtime_error("The capture clock is missing.");
    const auto result = ReadResult(run, scene.scene, frame, index);
    for (const auto& object : result.objects) {
      if (!LabelCandidate(object)) continue;
      const bool direct = DirectLabelEvidence(object);
      (direct ? tracks : assisted)[object.box.id].push_back(MeasuredLabelObservation(frame, object, direct));
    }
  }
  if (tracks.empty() && assisted.empty() && !allow_empty)
    throw std::runtime_error("No LiDAR-backed label candidates were found.");
  if (Fingerprint(session.manifest) != manifest_hash || ReadFile(report_file, 1024 * 1024) != report)
    throw std::runtime_error("The recording or analysis changed while preparing labels.");
  const auto serialize = [&](const std::map<std::string, Json>& observations_by_id) {
    std::string contents;
    for (const auto& [id, observations] : observations_by_id) {
      std::set<std::string> source_ids;
      for (const auto& row : observations) source_ids.insert(row.at("source_track_id").get<std::string>());
      contents += Json{{"scene", scene.scene}, {"profile", profile}, {"track_id", id},
                       {"source", "driving_perception"}, {"source_track_ids", source_ids},
                       {"observations", observations}}.dump() + '\n';
    }
    return contents;
  };
  fs::create_directories(destination.parent_path());
  if (!IsFile(destination)) lidar_viewer::settings::AtomicWriteText(destination, serialize(tracks.empty() ? assisted : tracks));
  if (!IsFile(supplemental)) lidar_viewer::settings::AtomicWriteText(supplemental, tracks.empty() ? "" : serialize(assisted));
  return destination;
}

void DrivingTrackReader::Clear()
{
  if (cancel_) cancel_->store(true);
  tracks_.clear();
  directory_.clear();
}

const DrivingTrackHistory* DrivingTrackReader::Find(const fs::path& run, const DrivingSceneData& scene,
                                                     const std::string& id)
{
  if (directory_ != run) Clear();
  if (reading_.valid()) {
    if (reading_.wait_for(std::chrono::seconds(0)) != std::future_status::ready) return nullptr;
    if (cancel_->load()) reading_ = {};
    else tracks_ = reading_.get();
  }
  if (run.empty() || id.empty()) return nullptr;
  if (directory_ != run) {
    // Decode once per complete run, off the playback thread. Never read from
    // the currently selected session through the UI state in this worker.
    directory_ = run;
    cancel_ = std::make_shared<std::atomic_bool>(false);
    reading_ = std::async(std::launch::async, [run, scene, cancel = cancel_] {
      DrivingTrackIndex index;
      for (std::size_t i = 0; i < scene.frames.size(); ++i) {
        if (cancel->load()) return DrivingTrackIndex{};
        const auto source = scene.frames[i];
        const auto data = ReadResult(run, scene.scene, scene.recording->frames.at(source), source);
        const auto record = [&](const DrivingObject& object) {
          const auto sample = object.coasting || object.interpolated ? TrackSample::Predicted :
                              object.evidence.empty() ? TrackSample::Lidar : TrackSample::Fused;
          index[object.box.id].Append(i, sample);
        };
        for (const auto& object : data.objects) record(object);
        for (const auto& object : data.review_candidates) record(object);
      }
      return index;
    });
    return nullptr;
  }
  const auto found = tracks_.find(id);
  return found == tracks_.end() ? nullptr : &found->second;
}
}
