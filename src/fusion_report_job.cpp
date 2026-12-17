#include "fusion_report_job.hpp"
#include "perception/runtime_paths.hpp"

#include <lidar_viewer/config.hpp>
#include <lidar_viewer/platform.hpp>

#include <chrono>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace perception {
namespace fs = std::filesystem;

void FusionReportJob::Start(const fs::path& manifest, const fs::path& reports_root, const fs::path& lcf3d_run)
{
  std::vector<std::string> options;
  if (!lcf3d_run.empty()) options = {"--lcf3d-run", lcf3d_run.u8string()};
  StartReport(manifest, reports_root, options);
}

void FusionReportJob::StartSubmission(const fs::path& manifest, const fs::path& reports_root,
                                      const fs::path& submission, const fs::path& comparison, const fs::path& current_report)
{
  std::vector<std::string> options{"--submission", submission.u8string()};
  if (!comparison.empty()) options.insert(options.end(), {"--submission", comparison.u8string()});
  if (!current_report.empty()) options.insert(options.end(), {"--retain-scores-from", current_report.u8string()});
  StartReport(manifest, reports_root, options);
}

void FusionReportJob::StartEvaluation(const fs::path& manifest, const fs::path& reports_root,
                                       const fs::path& current_report, const fs::path& evaluation_directory)
{
  StartReport(manifest, reports_root, {"--existing-report", current_report.u8string(),
                                      "--official-evaluation", evaluation_directory.u8string()});
}

void FusionReportJob::StartRoadLabels(const fs::path& manifest, const fs::path& reports_root,
                                      const fs::path& cache, const std::string& scene)
{
  StartReport(manifest, reports_root, {"--cache", cache.u8string(), "--scene", scene}, "nuscenes_road_labels.py");
}

void FusionReportJob::StartVectorMapReview(const fs::path& manifest, const fs::path& reports_root,
                                           const fs::path& predictions, const fs::path& reference, const std::string& model)
{
  StartReport(manifest, reports_root, {"--predictions", predictions.u8string(), "--reference", reference.u8string(),
    "--model", model, "--cache", (reports_root / "upstream").u8string()}, "vector_map_review.py");
}

std::string FusionReportJob::SurroundProgress() const
{
  auto log = worker_.LogTail(192);
  auto scan = log.rfind("Alignment frames ");
  if (scan != std::string::npos)
    return "Scanning " + log.substr(scan+17,log.find_first_not_of("0123456789/",scan+17)-scan-17);
  const auto files = log.rfind("ParkOcc files ");
  if (files != std::string::npos)
    return "ParkOcc files " + log.substr(files+14,log.find_first_not_of("0123456789/",files+14)-files-14);
  const auto registered = log.rfind("Registered frames ");
  if (registered != std::string::npos)
    return "Registering " + log.substr(registered+18,log.find_first_not_of("0123456789/",registered+18)-registered-18);
  const auto bundles = log.rfind("Point-label frames ");
  if (bundles != std::string::npos)
    return "Exporting " + log.substr(bundles+19, log.find_first_not_of("0123456789/",bundles+19)-bundles-19);
  const std::string_view captures = "Camera-LiDAR frames ";
  const auto capture = log.rfind(captures);
  if (capture != std::string::npos) {
    const auto start = capture + captures.size();
    return "Exporting frames " + log.substr(start,log.find_first_not_of("0123456789/",start)-start);
  }
  const auto tracks = log.rfind("OccTrack360 ");
  if (tracks != std::string::npos)
    return log.substr(tracks, log.find_first_of("\r\n", tracks)-tracks);
  for (const auto* label : {"Camera confirmation ", "Camera + LiDAR recovery ", "Tracking 3D detections "}) {
    const auto confirmation = log.rfind(label);
    if (confirmation != std::string::npos)
      return log.substr(confirmation,log.find_first_of("\r\n",confirmation)-confirmation);
  }
  const auto argoverse = log.rfind("Argoverse 2 ");
  const auto detector = log.rfind(" · Processed ");
  if (detector != std::string::npos && (argoverse == std::string::npos || detector > argoverse)) {
    const auto newline = log.rfind('\n',detector);
    const auto line = newline == std::string::npos ? 0 : newline + 1;
    return log.substr(line,log.find_first_of("\r\n",detector)-line);
  }
  if (argoverse != std::string::npos)
    return log.substr(argoverse, log.find_first_of("\r\n",argoverse)-argoverse);
  auto pos = log.rfind("Linking ");
  if (pos != std::string::npos) return "Tracking " + log.substr(pos+8,log.find_first_not_of("0123456789/",pos+8)-pos-8);
  pos = log.rfind("Camera files ");
  if (pos != std::string::npos) return "Camera files " + log.substr(pos+13,log.find_first_not_of("0123456789/",pos+13)-pos-13);
  pos = log.rfind("Profiling ");
  if (pos != std::string::npos) return "Profiling " + log.substr(pos+10,log.find_first_not_of("0123456789/",pos+10)-pos-10);
  pos = log.rfind("Scoring ");
  if (pos != std::string::npos) return "Scoring " + log.substr(pos+8,log.find_first_not_of("0123456789/",pos+8)-pos-8);
  pos = log.rfind("Parking ");
  if (pos == std::string::npos) return {};
  const auto start = pos+8;
  return log.substr(start,log.find_first_not_of("0123456789/",start)-start);
}

void FusionReportJob::StartParking(const fs::path& home, ParkingSet samples, bool vps)
{
  const auto root = home / "parking-vision";
  std::vector<std::string> options{"--task","parking"};
  if (samples == ParkingSet::Quick) options.emplace_back("--quick");
  if (samples == ParkingSet::Slanted) options.emplace_back("--slanted");
  if (vps) options.emplace_back("--vps");
  const auto folder = samples == ParkingSet::Full ? (vps ? "vps-runs" : "runs") : "samples";
  StartReport(root, root / folder, options, "surround_runtime.py");
}

void FusionReportJob::StartGapReconstruction(const fs::path& folder, bool verify)
{
  const auto root = folder / "objects/reconstruction";
  std::vector<std::string> options;
  if (verify) options = {"--verify", (root / "cache").u8string()};
  StartReport(folder, root / "runs", options, "object_gap_reconstruction.py");
}

void FusionReportJob::StartReverseTracking(const fs::path& home, bool surround)
{
  std::vector<std::string> options;
  if (surround) options.emplace_back("--surround");
  StartReport(home, home / "reverse-tracking" / (surround ? "surround" : "runs"), options, "reverse_tracking.py");
}

void FusionReportJob::StartReverseManeuvers(const fs::path& home, bool surround, const fs::path& report,
                                             float wheelbase, float steering_ratio)
{
  StartReport(home, home / "reverse-tracking" / (surround ? "surround" : "runs"),
              {"--existing-report", report.u8string(), "--wheelbase", std::to_string(wheelbase),
               "--steering-ratio", std::to_string(steering_ratio)}, "reverse_tracking.py");
}

void FusionReportJob::StartParkingGaps(const fs::path& home)
{
  const auto root = home / "parking-gaps";
  StartReport(root, root / "runs", {}, "parking_gaps.py");
}

void FusionReportJob::StartParkingSequence(const fs::path& home, bool quick, bool firstRecording)
{
  std::vector<std::string> args{"--task","sequence","--recording",firstRecording ? "data1" : "data3"};
  const auto folder = home / (firstRecording ? "parking-sequences/data1" : "parking-sequences");
  if (quick) args.emplace_back("--quick");
  StartReport(home, folder / (quick ? "samples" : "runs"), args, "surround_runtime.py");
}

void FusionReportJob::StartVehicleQuality(const fs::path& effort, const std::string& draft_digest,
                                          const fs::path& dataset)
{
  const auto root = effort.parent_path() / "quality";
  if (fs::is_symlink(root)) throw std::runtime_error("Invalid study quality folder");
  std::vector<std::string> options{"--runner", lidar_viewer::ExecutablePath().u8string(),
                                   "--draft-sha256", draft_digest};
  if (!dataset.empty()) options.insert(options.end(), {"--dataset", dataset.u8string()});
  StartReport(effort, root, options, "vehicle_study_quality.py");
}

void FusionReportJob::StartParkingClip(const fs::path& home, const fs::path& folder)
{
  StartReport(home, home / "parking-sequences/local/runs", {"--task", "sequence", "--clip", folder.u8string()},
              "surround_runtime.py");
}

void FusionReportJob::StartParkingAvm(const fs::path& home, const fs::path& source, int frame)
{
  std::vector<std::string> options{"--frame", std::to_string(frame)};
  if (!source.empty()) options.insert(options.end(), {"--source", source.u8string()});
  StartReport(home, home / "avm-alignment" / "runs", options, "parking_avm_alignment.py");
}

void FusionReportJob::StartParkOccAvm(const fs::path& home)
{
  StartReport(home, home / "avm-alignment" / "runs", {"--parkocc"}, "parking_avm_alignment.py");
}

void FusionReportJob::StartParkOccOdometry(const fs::path& home, const fs::path& runs)
{
  StartReport(home, runs, {"--runner", lidar_viewer::ExecutablePath().u8string()}, "parkocc_odometry.py");
}

void FusionReportJob::StartOccTrack360(const fs::path& home, const fs::path& runs, int drive)
{
  StartReport(home,runs,{"--drive",std::to_string(drive)},"occtrack360_sequence.py");
}

void FusionReportJob::StartOccTrack360Odometry(const fs::path& home, const fs::path& runs)
{
  StartReport(home,runs,{"--runner",lidar_viewer::ExecutablePath().u8string()},"occtrack360_odometry.py");
}

void FusionReportJob::StartOccTrack360StaticMap(const fs::path& source, const fs::path& runs)
{
  StartReport(source,runs,{},"occtrack360_static_map.py");
}

void FusionReportJob::StartOccTrack360GroundMap(const fs::path& source, const fs::path& runs,
                                               const std::array<float,2>& height)
{
  StartReport(source,runs,{"--height",std::to_string(height[0]),std::to_string(height[1])},"occtrack360_ground_map.py");
}

void FusionReportJob::StartOccTrack360Sensors(const fs::path& home, int drive, int frame, std::uint32_t track)
{
  StartReport(home, home / "occtrack360/sensor-runs", {"--drive",std::to_string(drive),"--frame",std::to_string(frame),"--track",std::to_string(track)},
              "occtrack360_sensors.py");
}

void FusionReportJob::StartOccTrack360ImageExport(const fs::path& home, const fs::path& destination, int drive, int frame)
{
  StartReport(home,home / "occtrack360/image-export-runs",
              {"--destination",destination.u8string(),"--drive",std::to_string(drive),"--frame",std::to_string(frame)},
              "occtrack360_image_labels.py");
}

void FusionReportJob::StartOccTrack360PointExport(const fs::path& home, const fs::path& source, const fs::path& destination,
                                                 const std::array<int,3>& range, bool adjacent)
{
  std::vector<std::string> options{"--home",home.u8string(),"--destination",destination.u8string(),"--range",
                                    std::to_string(range[0]),std::to_string(range[1]),std::to_string(range[2])};
  if (adjacent) options.emplace_back("--adjacent-static");
  StartReport(source,home / "occtrack360/label-export-runs",options,"occtrack360_point_labels.py");
}

void FusionReportJob::StartOccTrack360TrainingExport(const fs::path& home, const fs::path& source,
                                                    const fs::path& destination, const std::array<int,3>& range)
{
  StartReport(source,home / "occtrack360/training-export-runs",
              {"--home",home.u8string(),"--destination",destination.u8string(),"--range",
               std::to_string(range[0]),std::to_string(range[1]),std::to_string(range[2])},
              "occtrack360_training_set.py");
}

void FusionReportJob::StartArgoverse2Import(const fs::path& datasets, const std::string& scene)
{
  StartReport(datasets,datasets / "argoverse2/runs",{"--scene",scene},"av2_import.py");
}

void FusionReportJob::StartArgoverse2RoadLabels(const fs::path& manifest, const fs::path& datasets,
                                             const fs::path& reports_root, const std::string& scene)
{
  StartReport(manifest,reports_root,{"--dataset-root",(datasets / "argoverse2").u8string(),"--scene",scene},
              "av2_road_labels.py");
}

void FusionReportJob::StartArgoverse2Detection(const fs::path& manifest, const fs::path& reports_root,
                                              const char* model, const char* comparison, float score)
{
  std::vector<std::string> options{"--runner",lidar_viewer::ExecutablePath().u8string(),
    "--python-root",lidar_viewer::ProjectResourcePath("python").u8string(),
    "--model",model,"--score",std::to_string(score)};
  if (comparison) options.insert(options.end(),{"--model",comparison});
  StartReport(manifest,reports_root,options,"av2_detection_review.py");
}

void FusionReportJob::StartArgoverse2Rescore(const fs::path& manifest, const fs::path& reports_root,
                                           const fs::path& saved, float score)
{
  StartReport(manifest,reports_root,{"--reuse-report",saved.u8string(),"--score",std::to_string(score)},
              "av2_detection_review.py");
}

void FusionReportJob::StartParkOccCameraProjection(const fs::path& home, const fs::path& manifest,
                                                  int frame, const std::string& digest)
{
  StartReport(manifest, home / "avm-alignment/camera-projection", {"--home", home.u8string(), "--frame",
              std::to_string(frame), "--digest", digest}, "parkocc_camera_projection.py");
}

void FusionReportJob::StartParkOccLabelExport(const fs::path& home, const fs::path& manifest,
                                             const fs::path& destination, const std::array<int, 3>& range,
                                             const std::string& digest)
{
  StartReport(manifest, home / "avm-alignment/point-label-exports", {"--home", home.u8string(), "--destination",
              destination.u8string(), "--digest", digest, "--first", std::to_string(range[0]), "--last",
              std::to_string(range[1]), "--step", std::to_string(range[2])}, "parkocc_export_sequence.py");
}

void FusionReportJob::StartParkOccOccupancy(const fs::path& home, const fs::path& manifest,
                                           int frame, const std::string& digest, const std::array<float, 2>& heights,
                                           bool adjacent)
{
  std::vector<std::string> args{"--home", home.u8string(), "--frame", std::to_string(frame),
                               "--digest", digest, "--heights", std::to_string(heights[0]), std::to_string(heights[1])};
  if (adjacent) args.emplace_back("--adjacent-scans");
  StartReport(manifest, home / "avm-alignment/occupancy", args, "parkocc_occupancy.py");
}

std::string FusionReportJob::ParkOccOdometryProgress() const
{
  const auto log = worker_.LogTail(768);
  constexpr std::string_view marker = "ParkOcc odometry ";
  const auto offset = log.rfind(marker);
  if (offset == std::string::npos) return SurroundProgress();
  const auto end = log.find_first_of("\r\n", offset);
  const auto step = log.substr(offset + marker.size(), end - offset - marker.size());
  return step == "scoring" ? "Evaluating the matched trajectory frames…" : "Running " + step;
}

void FusionReportJob::StartParkOccRegisteredMap(const fs::path& manifest, const fs::path& runs,
                                                const std::array<int,3>& range, std::optional<float> center,
                                                float half_width, const std::array<float,2>& heights, int votes)
{
  std::vector<std::string> args{"--range",std::to_string(range[0]),std::to_string(range[1]),std::to_string(range[2]),
                                "--half-width",std::to_string(half_width),"--height",std::to_string(heights[0]),
                                std::to_string(heights[1]),"--votes",std::to_string(votes)};
  if (center) args.insert(args.end(),{"--center",std::to_string(*center)});
  StartReport(manifest,runs,args,"parkocc_registered_map.py");
}

void FusionReportJob::StartParkingAvmScan(const fs::path& home, const fs::path& source, const fs::path& scans,
                                          const std::array<int,3>& range, const std::string& manifest_digest)
{
  StartReport(home, scans, {"--source",source.u8string(),"--scan",std::to_string(range[0]),std::to_string(range[1]),
                          std::to_string(range[2]),"--manifest-sha256",manifest_digest}, "parking_avm_alignment.py");
}

void FusionReportJob::StartMotion(const fs::path& home, const std::array<float,4>& geometry, bool tracking)
{
  std::vector<std::string> args{"--geometry"};
  for (auto number : geometry) args.push_back(std::to_string(number));
  StartReport(home, home / (tracking ? "surround-pose-tracking" : "vehicle-motion") / "runs", args,
              tracking ? "surround_pose_tracking.py" : "surround_motion.py");
}

void FusionReportJob::StartAxes(const fs::path& home, const fs::path& source)
{
  StartReport(home, source.parent_path().parent_path() / "axes", {"--source", source.u8string()}, "surround_axes.py");
}

void FusionReportJob::StartProfile(const fs::path& home, bool parallel)
{
  const auto mode = parallel ? "auto" : "serial";
  StartReport(home, home / "surround-profile" / mode, {"--mode", mode}, "surround_profile.py");
}

void FusionReportJob::StartLabelScores(const fs::path& home, bool full)
{
  StartReport(home, home / "surround-semantics" / (full ? "scores-all" : "scores-scenes"),
              {"--evaluate", full ? "all" : "scenes", "--task", "semantics"}, "surround_runtime.py");
}

void FusionReportJob::StartSemantics(const fs::path& home, const std::string& sample)
{
  StartReport(home, home / "surround-semantics" / "runs", {"--sample", sample, "--task", "semantics"}, "surround_runtime.py");
}

void FusionReportJob::StartSurroundOverlap(const fs::path& home, const fs::path& source)
{
  StartReport(home, source.parent_path().parent_path() / "overlap",
              {"--source", source.u8string()}, "surround_overlap.py");
}

void FusionReportJob::StartSurroundTracking(const fs::path& home)
{
  if (home.empty()) throw std::runtime_error("Perception Studio data directory unavailable.");
  StartReport(home, home / "surround-tracking" / "runs", {}, "surround_tracking.py");
}

void FusionReportJob::StartSurroundDetectionTracking(const fs::path& home, const fs::path& report)
{
  if (home.empty()) throw std::runtime_error("Perception Studio data directory unavailable.");
  StartReport(report.parent_path() / "frames.jsonl", home / "surround-detection-tracking" / "runs",
              {"--report", report.u8string(), "--dataset-root", (home / "datasets/nuscenes-mini/raw").u8string(),
               "--runtime-root", (home / "tracking-evaluations").u8string()},
              "surround_detection_tracking.py");
}

void FusionReportJob::StartCameraConfirmation(const fs::path& manifest, const fs::path& reports_root,
                                              const fs::path& report, bool av2, bool recover)
{
  const auto* folder = recover ? "camera-lidar-recovery" : av2 ? "av2-camera-confirmation" : "camera-confirmation";
  std::vector<std::string> options{"--report", report.u8string()};
  if (recover) options.emplace_back("--recover-low-score");
  StartReport(manifest, reports_root / folder, options, "camera_confirmation.py");
}

void FusionReportJob::StartCameraFrameExport(const fs::path& manifest, const fs::path& reports_root,
                                             const std::string& scene, const std::string& frame,
                                             const std::string& camera, const fs::path& comparison, bool all_cameras,
                                             const std::string& last_frame)
{
  std::vector<std::string> options{"--scene",scene,"--frame",frame,"--camera",camera};
  if (!comparison.empty()) options.insert(options.end(),{"--comparison",comparison.u8string()});
  if (all_cameras) options.emplace_back("--all-cameras");
  if (!last_frame.empty()) options.insert(options.end(),{"--last-frame",last_frame});
  StartReport(manifest,reports_root / (last_frame.empty() ? "frame-exports" : "clip-exports"),options,
              "camera_lidar_frame_export.py");
}

void FusionReportJob::StartSensorFeedback(const fs::path& manifest, const fs::path& reports_root,
                                          const fs::path& comparison, bool neural, const fs::path& cuda_environment)
{
  std::vector<std::string> options{"--comparison", comparison.u8string(), "--waymax",
                                   (reports_root.parent_path() / "waymax").u8string()};
  if (neural) options.emplace_back("--neural");
  if (neural && !cuda_environment.empty())
    options.insert(options.end(), {"--cuda-environment", cuda_environment.u8string()});
  StartReport(manifest, reports_root, options, "planner_feedback.py");
}

void FusionReportJob::StartSensorReview(const fs::path& manifest, const fs::path& reports_root,
                                        const fs::path& kitti_root, bool filter_poses)
{
  std::vector<std::string> options{"--sensor-ablation"};
  if (!kitti_root.empty()) options.insert(options.end(), {"--kitti-root", kitti_root.u8string()});
  if (!kitti_root.empty() && filter_poses) options.push_back("--filter-poses");
  StartReport(manifest, reports_root, options, "planner_review.py");
}

void FusionReportJob::StartAlpamayoReview(const fs::path& manifest, const fs::path& reports_root,
                                          const fs::path& associations, int trajectory_set, int sample)
{
  StartReport(manifest, reports_root, {"--vla-manifest", associations.u8string(),
    "--trajectory-set", std::to_string(trajectory_set), "--sample", std::to_string(sample)}, "planner_review.py");
}

void FusionReportJob::StartOccupancyForecast(const fs::path& manifest, const fs::path& reports_root,
                                             const fs::path& labels, const std::string& scene,
                                             const std::vector<fs::path>& tracks)
{
  std::vector<std::string> options{"--labels", labels.u8string()};
  if (!scene.empty()) options.insert(options.end(), {"--scene", scene});
  for (const auto& file : tracks) options.insert(options.end(), {"--tracks", file.u8string()});
  StartReport(manifest, reports_root, options, "occupancy_forecast.py");
}

void FusionReportJob::StartDriveMa(const fs::path& cache, const fs::path& predictions, int repeat)
{
  if (cache.empty()) throw std::runtime_error("The Perception Studio data directory is unavailable.");
  std::vector<std::string> options;
  if (!predictions.empty()) options = {"--predictions", predictions.u8string(), "--repeat", std::to_string(repeat)};
  StartReport(cache, cache / "runs", options, "drivema_review.py");
}

void FusionReportJob::StartOccupancyStress(const fs::path& manifest, const fs::path& reports_root,
                                           const fs::path& labels, const std::string& scene)
{
  StartReport(manifest, reports_root, {"--labels", labels.u8string(), "--scene", scene,
                                     "--cache", (reports_root / "occstress").u8string()}, "occupancy_stress.py");
}

void FusionReportJob::StartLoWorld(const fs::path& manifest, const fs::path& reports_root,
                                  const fs::path& labels, const std::string& scene)
{
  StartReport(manifest, reports_root, {"--labels", labels.u8string(), "--scene", scene,
                                     "--cache", (reports_root / "lo-world").u8string()}, "lo_world_review.py");
}

void FusionReportJob::RunDriveMa(const fs::path& cache, const fs::path& images, const fs::path& checkpoint, int captures)
{
  if (cache.empty()) throw std::runtime_error("The Perception Studio data directory is unavailable.");
  std::vector<std::string> options{"--images", images.u8string(), "--limit", std::to_string(captures)};
  if (!checkpoint.empty()) options.insert(options.end(), {"--checkpoint", checkpoint.u8string()});
  StartReport(cache, cache / "runs", options, "drivema_inference.py");
}

void FusionReportJob::StartGraspReview(const fs::path& cache, const fs::path& dataset, int instance)
{
  if (cache.empty()) throw std::runtime_error("The Perception Studio data directory is unavailable.");
  std::vector<std::string> options;
  if (!dataset.empty()) {
    options = {"--dataset", dataset.u8string()};
    if (instance == -1) options.push_back("--all-instances");
    else options.insert(options.end(), {"--instance", std::to_string(instance)});
  }
  StartReport(cache, cache / "runs", options, "grasp_review.py");
}

void FusionReportJob::StartGraspReach(const fs::path& cache, const fs::path& report,
                                      const std::array<float, 5>& fixture, const std::vector<std::array<float, 6>>& equipment)
{
  if (cache.empty()) throw std::runtime_error("The Perception Studio data directory is unavailable.");
  std::vector<std::string> options{"--input", report.u8string(), "--fixture"};
  for (float v : fixture) options.push_back(std::to_string(v));
  for (const auto& box : equipment) {
    options.push_back("--equipment");
    for (float v : box) options.push_back(std::to_string(v));
  }
  StartReport(cache, cache / "runs", options, "grasp_reachability.py");
}

void FusionReportJob::StartReport(const fs::path& manifest, const fs::path& reports_root,
                                  const std::vector<std::string>& options, const char* script_name)
{
  if (Active()) throw std::runtime_error("A report is already being created.");
  const auto script = perception::ToolsDirectory() / script_name;
  if (!fs::is_regular_file(script)) throw std::runtime_error("The report helper is missing from this build.");
  const auto python = perception::PythonExecutable();
  if (reports_root.empty()) throw std::runtime_error("The Perception Studio data directory is unavailable.");
  fs::create_directories(reports_root);
  const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
  const auto job = reports_root / (std::to_string(stamp) + "-" + std::to_string(lidar_viewer::ProcessId()));
  if (!fs::create_directory(job)) throw std::runtime_error("Cannot create a separate report directory.");
  auto output = job / "result";
  std::vector<std::string> command{python.u8string(), "-u", script.u8string(), manifest.u8string(),
                                   "--output", output.u8string()};
  command.insert(command.end(), options.begin(), options.end());
  worker_.StartCommand(command, job / "run.log");
  output_ = std::move(output);
}

bool FusionReportJob::Active() const
{
  return !output_.empty();
}

std::optional<fs::path> FusionReportJob::Poll()
{
  if (!Active()) return std::nullopt;
  const bool cancelled = worker_.Stopping();
  worker_.Poll();
  if (worker_.Running()) return std::nullopt;
  const auto report = std::exchange(output_, {}) / "report.json";
  if (cancelled) return std::nullopt;
  if (worker_.ExitCode().value_or(1) == 0 && fs::is_regular_file(report)) return report;

  auto log = worker_.LogTail(1500);
  if (const auto last = log.find_last_not_of("\r\n "); last != std::string::npos) {
    log.resize(last + 1);
    if (const auto newline = log.find_last_of("\r\n"); newline != std::string::npos) log.erase(0, newline + 1);
    throw std::runtime_error(log);
  }
  throw std::runtime_error("The helper did not publish a report.");
}

void FusionReportJob::Cancel()
{
  worker_.Cancel();
}
}
