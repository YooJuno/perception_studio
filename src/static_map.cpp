#include "static_map.hpp"
#include "perception/lidar_session.hpp"

#include <Eigen/Geometry>
#include <lidar_viewer/platform.hpp>
#include <lidar_viewer/training_job.hpp>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>

namespace perception {
namespace {
namespace fs = std::filesystem;
namespace mapping = lidar_viewer::mapping;
using nlohmann::json;
using Key = std::pair<std::string, std::string>;

fs::path Python()
{
#ifdef _WIN32
  const auto* configured = _wgetenv(L"VISION_STUDIO_PYTHON");
#else
  const auto* configured = std::getenv("VISION_STUDIO_PYTHON");
#endif
  return configured && *configured ? fs::path(configured) : fs::u8path(PERCEPTION_PYTHON);
}

std::size_t Count(const json& document, const char* name)
{
  const auto& field = document.at(name);
  if (!field.is_number_integer() || field.get<std::int64_t>() < 0) {
    throw std::runtime_error("Invalid counts in the static scene report");
  }
  return field.get<std::size_t>();
}

Eigen::Isometry3d ReadPose(const json& matrix)
{
  if (!matrix.is_array() || matrix.size() != 4) throw std::runtime_error("Invalid scan pose in the static scene");
  Eigen::Matrix4d transform;
  for (int y = 0; y < 4; ++y) {
    if (!matrix[y].is_array() || matrix[y].size() != 4) throw std::runtime_error("Invalid scan pose row");
    for (int x = 0; x < 4; ++x) transform(y, x) = matrix[y][x].get<double>();
  }
  const auto rotation = transform.topLeftCorner<3, 3>();
  if (!transform.allFinite() || !(transform.row(3).isApprox(Eigen::RowVector4d{0., 0., 0., 1.}, 1e-6)) ||
      !(rotation.transpose() * rotation).isApprox(Eigen::Matrix3d::Identity(), 1e-6) ||
      std::abs(rotation.determinant() - 1.) > 1e-6) {
    throw std::runtime_error("Expected a rigid LiDAR pose in the static scene");
  }
  return Eigen::Isometry3d(transform);
}

using IndexedFrames = std::map<Key, const SessionFrame*>;

IndexedFrames Index(const PreparedSession& session)
{
  IndexedFrames index;
  for (const auto& frame : session.frames) index.emplace(Key{frame.scene, frame.token}, &frame);
  return index;
}
}

bool CanCleanStaticScene(const SessionFrame& frame)
{
  return frame.scan.extension() == ".bin" &&
    (frame.dataset == "kitti-raw" || frame.dataset == "boreas-objects-v1" ||
     frame.dataset == "nuscenes" || frame.dataset == "argoverse2");
}

bool HasNuScenesStaticScans(const PreparedSession& session, std::string_view scene)
{
  return std::any_of(session.frames.begin(), session.frames.end(), [&](const SessionFrame& frame) {
    return frame.scene == scene && frame.dataset == "nuscenes";
  });
}

bool StaticMotionSettings::Valid() const
{
  return std::isfinite(stationary_m_s) && std::isfinite(moving_m_s) && std::isfinite(padding_m) &&
         stationary_m_s >= 0. && moving_m_s > stationary_m_s && padding_m >= 0.;
}

fs::path NuScenesSweepDetectionRun(const fs::path& tracklets)
{
  const auto review = tracklets.parent_path();
  if (tracklets.filename() != "tracklets.jsonl" || review.filename() != "track-review") return {};
  const auto run = review.parent_path();
  for (const auto* file : {"summary.json", "scans.tsv", "native/tracks.tsv", "native/tracking-timings.tsv"}) {
    std::error_code status;
    if (!fs::is_regular_file(run / file, status)) return {};
  }
  return run;
}

fs::path StartStaticScene(lidar_viewer::TrainingJob& job, const PreparedSession& session, std::string_view scene,
                          const fs::path& tracks, std::string_view profile, bool approved_only, const fs::path& runs,
                          const StaticMotionSettings& motion, bool accumulate_objects, float object_voxel,
                          float object_inset, bool remove_object_ground)
{
  if (job.Running() || runs.empty() || profile.empty() || !fs::is_regular_file(tracks)) {
    throw std::runtime_error("Choose a track file, tracker profile and output folder");
  }
  if (!motion.Valid()) throw std::runtime_error("Set increasing nonnegative speeds and nonnegative box padding");
  fs::path sweep_run;
  if (motion.use_nuscenes_sweeps) {
    sweep_run = NuScenesSweepDetectionRun(tracks);
    if (sweep_run.empty() || approved_only) throw std::runtime_error("Choose the unedited tracklets.jsonl from a nuScenes detection run");
  }
  fs::path ground_runner;
  if (remove_object_ground) {
    if (!accumulate_objects || approved_only || tracks.extension() != ".json" || !HasNuScenesStaticScans(session, scene))
      throw std::runtime_error("Road point removal requires unreviewed vehicle crops from a nuScenes recording");
    ground_runner = lidar_viewer::ExecutablePath();
    if (!fs::is_regular_file(ground_runner)) throw std::runtime_error("Cannot locate the native ground segmentation runner");
  }
  fs::create_directories(runs);
  std::size_t index = 1;
  auto run = fs::absolute(runs) / "run1";
  while (!fs::create_directory(run)) run.replace_filename("run" + std::to_string(++index));
  const auto filtered = run / "filtered";
  std::vector<std::string> args{Python().u8string(), "-u",
    (fs::u8path(PERCEPTION_TOOLS) / "static_scene.py").u8string(), session.manifest.u8string(),
    fs::absolute(tracks).u8string(), "--scene=" + std::string(scene), "--profile=" + std::string(profile),
    "--stationary-speed", std::to_string(motion.stationary_m_s), "--moving-speed", std::to_string(motion.moving_m_s),
    "--padding-m", std::to_string(motion.padding_m),
    "--output", filtered.u8string()};
  if (approved_only) args.emplace_back("--approved-only");
  if (!sweep_run.empty()) args.insert(args.end(), {"--nuscenes-sweep-motion", fs::absolute(sweep_run).u8string()});
  if (accumulate_objects) {
    args.insert(args.end(), {"--object-voxel", std::to_string(object_voxel),
                            "--object-inset", std::to_string(object_inset)});
    if (!ground_runner.empty()) args.insert(args.end(), {"--object-ground-runner", ground_runner.u8string()});
  }
  job.StartCommand(args, run / "worker.log");
  return filtered;
}

StaticSceneSummary ReadStaticSceneSummary(const fs::path& filtered)
{
  std::ifstream input(filtered / "summary.json");
  if (!input) throw std::runtime_error("Cannot open the static scene report");
  const auto report = json::parse(input);
  if (report.value("type", "") != "StaticScene" || report.value("schema_version", 0) != 1) {
    throw std::runtime_error("Choose a filtered recording created by Static map and objects");
  }
  StaticSceneSummary summary{Count(report, "frames"), Count(report, "posed_frames"), Count(report, "changed_scans"),
    Count(report, "removed_points"), report.contains("stationary_observations") ? Count(report, "stationary_observations") : 0,
    fs::u8path(report.at("source_recording").get<std::string>()),
    report.contains("missing_geometry_or_pose") ? Count(report, "missing_geometry_or_pose") : 0};
  if (report.contains("motion_estimation")) {
    const auto& motion = report.at("motion_estimation");
    if (motion.value("source", "") == "nuscenes_confirmed_measured_sweeps") {
      summary.motion_support_sweeps = Count(motion, "support_sweeps");
    }
  }
  if (summary.original.empty() || summary.frames == 0 || summary.posed_frames > summary.frames ||
      summary.changed_scans > summary.frames || summary.changed_scans > summary.removed_points) {
    throw std::runtime_error("Invalid static scene frame counts");
  }
  return summary;
}

fs::path StartStaticAnnotationAudit(lidar_viewer::TrainingJob& job, const fs::path& filtered,
                                  const fs::path& dataset, const std::string& release)
{
  if (job.Running() || !fs::is_directory(dataset)) throw std::runtime_error("Choose the original nuScenes dataset folder");
  const auto root = filtered / "annotation-audit";
  fs::create_directories(root);
  for (unsigned index = 1; index < 100000; ++index) {
    const auto run = root / ("run-" + std::to_string(index));
    if (!fs::create_directory(run)) continue;
    const auto output = run / "result";
    std::vector<std::string> args{Python().u8string(), "-u",
      (fs::u8path(PERCEPTION_TOOLS) / "static_map_annotation_audit.py").u8string(),
      fs::absolute(dataset).u8string(), fs::absolute(filtered).u8string(), "--output", output.u8string()};
    if (!release.empty()) args.insert(args.end(), {"--version", release});
    if (fs::is_regular_file(filtered / "objects/index.json"))
      args.insert(args.end(), {"--alignment-runner", lidar_viewer::ExecutablePath().u8string()});
    job.StartCommand(args, run / "worker.log");
    return output / "report.json";
  }
  throw std::runtime_error("Choose a new static background result folder");
}

MapPair CompareStaticMaps(const fs::path& filtered, float voxel, mapping::Progress& progress)
{
  if (!(voxel >= .2f && voxel <= 2.f)) throw std::runtime_error("Use a voxel size between 0.20 and 2 m");
  const auto summary = ReadStaticSceneSummary(filtered);
  if (summary.posed_frames < 2) throw std::runtime_error("At least two scans with reference poses are required");
  const auto original = ReadPreparedSession(summary.original);
  const auto cleaned = ReadPreparedSession(filtered);
  if (cleaned.frames.size() != summary.frames) throw std::runtime_error("Static scene frame count has changed");
  const auto before = Index(original);
  const auto after = Index(cleaned);
  std::ifstream pose_file(filtered / "map-poses.jsonl");
  if (!pose_file) throw std::runtime_error("Cannot read the shared static scene poses");
  MapPair result;
  // The map container uses the native fusion renderer. Reference poses are supplied below.
  result.maps[0].method = result.maps[1].method = mapping::Method::Gicp;
  std::array<std::vector<const SessionFrame*>, 2> scans;
  std::optional<Eigen::Vector3d> origin;
  std::string line, scene;
  while (std::getline(pose_file, line)) {
    if (progress.cancel.load()) return {};
    const auto row = json::parse(line);
    const Key key{row.at("scene").get<std::string>(), row.at("frame").get<std::string>()};
    const auto raw = before.find(key), clean = after.find(key);
    const auto& stamp = row.at("timestamp_ns");
    const auto domain = row.at("timestamp_domain").get<std::string>();
    if (scene.empty()) scene = key.first;
    if (scene != key.first || raw == before.end() || clean == after.end() || !stamp.is_number_integer() ||
        raw->second->timestamp_ns != stamp.get<std::int64_t>() || clean->second->timestamp_ns != raw->second->timestamp_ns ||
        raw->second->timestamp_domain != domain || clean->second->timestamp_domain != domain) {
      throw std::runtime_error("Original and filtered scans must share the same scene, clock and capture time");
    }
    const auto pose = ReadPose(row.at("world_from_lidar"));
    if (!origin) origin = pose.translation();
    const Eigen::Vector3d relative = pose.translation() - *origin;
    if (relative.cwiseAbs().maxCoeff() > 1e7) throw std::runtime_error("Reference pose is outside the mapping range");
    const Eigen::Quaternionf rotation(pose.linear().cast<float>());
    result.maps[0].scans.push_back({scans[0].size(), raw->second->timestamp_ns, mapping::Status::Registered,
      mapping::Pose{{float(relative.x()), float(relative.y()), float(relative.z())},
                    {rotation.x(), rotation.y(), rotation.z(), rotation.w()}}});
    scans[0].push_back(raw->second);
    scans[1].push_back(clean->second);
  }
  if (pose_file.bad() || scans[0].size() != summary.posed_frames) {
    throw std::runtime_error("Shared scan poses do not match the static scene report");
  }
  result.maps[1].scans = result.maps[0].scans;
  mapping::Options settings;
  settings.voxel_m = voxel;
  for (std::size_t i = 0; i < scans.size(); ++i) {
    auto& map = result.maps[i];
    mapping::FuseTrajectoryMap(map, MakeLidarFrames(scans[i], 0, scans[i].size()), settings, &map, progress);
    if (progress.cancel.load()) return {};
    if (map.map.empty()) throw std::runtime_error("The source scans produced an empty map");
  }
  result.directory = SaveMapPair(filtered, result, {"original.pcd", "filtered.pcd"},
    {{"type", "StaticMapComparison"}, {"schema_version", 1}, {"voxel_m", voxel},
     {"source_recording", summary.original.u8string()}, {"filtered_recording", (filtered / "frames.jsonl").u8string()},
     {"shared_poses", summary.posed_frames}, {"removed_points", summary.removed_points}});
  return result;
}

int CompareStaticMapsCommand(const std::vector<std::string>& args)
{
  if (args.size() != 3 && (args.size() != 5 || args[3] != "--voxel")) {
    throw std::runtime_error("Use --compare-static-maps FILTERED [--voxel M]");
  }
  float voxel = .4f;
  if (args.size() == 5) {
    std::size_t parsed{};
    voxel = std::stof(args[4], &parsed);
    if (parsed != args[4].size()) throw std::runtime_error("Provide the voxel size in metres");
  }
  mapping::Progress progress;
  const auto result = CompareStaticMaps(fs::absolute(fs::u8path(args[2])), voxel, progress);
  std::cout << result.directory.u8string() << '\n';
  return 0;
}
}
