#include "product_name.hpp"
#include "perception/workspace.hpp"
#include "perception/industrial.hpp"
#include "perception/loop_review.hpp"
#include "perception/mapping_review.hpp"
#include "static_map.hpp"
#include "static_map_ui.hpp"
#include "object_alignment.hpp"
#include "vehicle_revision.hpp"
#include "dynamic_map_review_ui.hpp"
#include "driving_studio_ui.hpp"
#include "driving_data_catalog.hpp"
#include "perception/session.hpp"
#include "perception/session_quality.hpp"
#include "loop_maps.hpp"
#include "loop_maps_ui.hpp"
#include "navsim_review_ui.hpp"
#include "navsim_training_ui.hpp"
#include "waymax_review_ui.hpp"
#include "stride_review_ui.hpp"
#include "drivema_review_ui.hpp"
#include "grasp_review_ui.hpp"
#include "occupancy_review_ui.hpp"
#include "occupancy_forecast_ui.hpp"
#include "vector_map_review_ui.hpp"
#include "nuscenes_import_ui.hpp"
#include "session_review_bundle.hpp"

#ifdef __linux__
#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>
#endif

#include <algorithm>
#include <csignal>
#include <charconv>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#include <shellapi.h>
#endif

int RunVisionWorkspace(int argc, char** argv);
int RunLidarWorkspace(int argc, char** argv);

namespace {
using perception::Workspace;

void InsertSessionInput(std::vector<std::string>& args, Workspace workspace)
{
  auto input = perception::WorkspaceSessionInput(workspace);
  args.insert(args.begin() + 1, input.begin(), input.end());
}

void OpenSessionArgument(std::vector<std::string>& args, Workspace workspace, bool driving_recording)
{
  if (args.size() < 2 || args[1] != "--session") return;
  if (args.size() < 3) throw std::runtime_error("--session needs a prepared recording directory or frames.jsonl");

  std::optional<std::size_t> frame;
  std::optional<perception::SessionReview> session_review;
  bool open_scene = false;
  std::filesystem::path review_root;
  std::filesystem::path mapping_report;
  std::filesystem::path road_labels;
  std::filesystem::path track_coverage;
  std::size_t consumed = 3;
  while (consumed < args.size()) {
    const auto& option = args[consumed];
    if (option == "--session-scene") {
      if (workspace != Workspace::Lidar) throw std::runtime_error("Use --session-scene with the LiDAR workspace");
      open_scene = true;
      ++consumed;
      continue;
    }
    if (option != "--session-frame" && option != "--session-labels" && option != "--session-report" &&
        option != "--session-review" && option != "--session-road-labels" && option != "--session-track-coverage") break;
    if (consumed + 1 >= args.size()) throw std::runtime_error("Missing value for " + option);
    const auto& value = args[consumed + 1];
    if (option == "--session-frame") {
      const auto end = value.data() + value.size();
      std::size_t number{};
      const auto result = std::from_chars(value.data(), end, number);
      if (result.ec != std::errc{} || result.ptr != end || number == 0) {
        throw std::runtime_error("--session-frame needs a positive frame number");
      }
      frame = number;
    } else if (option == "--session-report") {
      if (value.empty()) throw std::runtime_error("--session-report needs a mapping summary JSON");
      mapping_report = std::filesystem::u8path(value);
    } else if (option == "--session-road-labels") {
      if (workspace != Workspace::Vision || value.empty())
        throw std::runtime_error("--session-road-labels needs the Vision workspace and a road-label report JSON");
      road_labels = std::filesystem::u8path(value);
    } else if (option == "--session-track-coverage") {
      if (value.empty()) throw std::runtime_error("--session-track-coverage needs a saved detector run");
      track_coverage = std::filesystem::u8path(value);
    } else if (option == "--session-review") {
      if (value == "labels") session_review = perception::SessionReview::Labels;
      else if (value == "dataset-tracks") session_review = perception::SessionReview::DatasetTracks;
      else if (value == "detection") session_review = perception::SessionReview::SceneDetection;
      else if (value == "revisits") session_review = perception::SessionReview::Revisits;
      else if (value == "camera-lidar" && workspace == Workspace::Vision)
        session_review = perception::SessionReview::CameraLidar;
      else throw std::runtime_error("--session-review needs labels, dataset-tracks, detection, revisits or camera-lidar (Vision)");
    } else {
      review_root = std::filesystem::absolute(std::filesystem::u8path(value));
    }
    consumed += 2;
  }
  auto session = perception::ReadPreparedSession(std::filesystem::u8path(args[2]));
  // A direct Scene launch only needs a playable sensor. Workspace-specific
  // review arguments still go through their own input and label validation.
  if (driving_recording && !open_scene && review_root.empty() && mapping_report.empty() &&
      !session_review && road_labels.empty() && track_coverage.empty()) {
    const auto index = frame.value_or(1) - 1;
    if (index >= session.frames.size() || session.frames.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
      throw std::runtime_error("Session frame is outside the frame list");
    const auto& current = session.frames[index];
    if (!perception::HasDrivingScan(current) &&
        std::none_of(current.cameras.begin(), current.cameras.end(), perception::HasDrivingCameraImage))
      throw std::runtime_error("No camera image or LiDAR scan is available for frame " + current.token);
    perception::SelectSessionToolContext(std::make_shared<perception::PreparedSession>(std::move(session)), index, {});
    args.erase(args.begin() + 1, args.begin() + consumed);
    return;
  }
  if (review_root.empty()) review_root = perception::LocalSessionLabels(session);
  if (!mapping_report.empty()) {
    if (frame) throw std::runtime_error("Use --session-report or --session-frame to select a frame");
    const auto report = perception::ReadMappingReview(mapping_report, session);
    double highest_error = -1;
    for (const auto& method : report.methods) {
      for (const auto& row : method.frames) {
        if (row.position_error_m > highest_error) {
          highest_error = row.position_error_m;
          frame = row.index + 1;
        }
      }
    }
  }
  const int reviews = session_review.has_value() + !road_labels.empty() + !track_coverage.empty();
  if (reviews > 1) throw std::runtime_error("Choose a single startup review");
  perception::SetPreparedSession(std::move(session), frame.value_or(1) - 1, workspace, std::move(review_root), open_scene);
  if (session_review) perception::OpenPreparedSessionReview(*session_review);
  if (!road_labels.empty()) perception::OpenPreparedRoadLabels(road_labels);
  if (!track_coverage.empty()) perception::OpenPreparedTrackCoverage(track_coverage);
  args.erase(args.begin() + 1, args.begin() + consumed);
  InsertSessionInput(args, workspace);
}

void SetVisionStateDirectory()
{
#ifdef _WIN32
  if (_wgetenv(L"VISION_STUDIO_STATE_DIR")) return;
  if (const auto* path = _wgetenv(L"LOCALAPPDATA")) {
    const auto state = std::filesystem::path(path) / L"Vision Studio";
    _wputenv_s(L"VISION_STUDIO_STATE_DIR", state.c_str());
  }
#else
  if (std::getenv("VISION_STUDIO_STATE_DIR")) return;
  if (const auto* path = std::getenv("HOME")) {
#ifdef __APPLE__
    const auto state = std::filesystem::path(path) / "Library/Application Support/Vision Studio";
#else
    const auto* base = std::getenv("XDG_DATA_HOME");
    const auto state = base && std::filesystem::path(base).is_absolute()
      ? std::filesystem::path(base) / "vision-studio"
      : std::filesystem::path(path) / ".local/share/vision-studio";
#endif
    setenv("VISION_STUDIO_STATE_DIR", state.c_str(), 0);
  }
#endif
}

int Run(std::vector<std::string> args)
{
#ifndef _WIN32
  std::signal(SIGPIPE, SIG_IGN);
#endif
  if (const auto status = perception::industrial::RunCommand(args)) return *status;
  if (args.size() > 1 && args[1] == "--draft-vehicle-alignment") {
    if (args.size() != 4) throw std::runtime_error("--draft-vehicle-alignment needs RESULT PICKS.json");
    return perception::DraftVehicleCommand(std::filesystem::u8path(args[2]), std::filesystem::u8path(args[3]));
  }
  if (args.size() > 1 && args[1] == "--check-object-alignment") {
    if (args.size() != 3) throw std::runtime_error("--check-object-alignment needs a static background result folder");
    return perception::CheckObjectAlignment(std::filesystem::u8path(args[2]));
  }
  if (args.size() > 1 && args[1] == "--session-quality") return perception::PrintSessionQuality(args);
  if (args.size() > 1 && args[1] == "--export-reviewed-scene") return perception::ExportReviewedSceneCommand(args);
  const bool driving_option = args.size() > 1 && args[1] == "--driving-perception";
  if (driving_option) args.erase(args.begin() + 1);
  const bool driving_studio = driving_option || args.size() == 1;
  const bool driving_recording = driving_studio && args.size() > 1 && args[1] == "--session";
  auto workspace = Workspace::Vision;
  if (args.size() > 1) {
    const std::string_view mode = args[1];
    if (mode == "--help" || mode == "-h") {
      std::cout << perception::ProductName << " " PERCEPTION_VERSION "\n"
                << "Usage: perception_studio [vision|lidar] [workspace options]\n"
                << "       perception_studio --driving-perception [--session PATH --session-frame N]\n"
                << "       perception_studio [vision|lidar] --session PATH [--session-frame N | --session-report FILE] [--session-labels DIR]\n"
                << "       perception_studio vision --session PATH --session-review labels|dataset-tracks|detection|camera-lidar|revisits [--session-frame N]\n"
                << "       perception_studio vision --session PATH --session-road-labels REPORT [--session-frame N]\n"
                << "       perception_studio vision --session PATH --session-track-coverage RUN [--session-frame N]\n"
                << "       perception_studio vision --import-nuscenes DIRECTORY [--release VERSION] [--scene NAME ...]\n"
                << "       perception_studio lidar --session PATH --session-scene [--session-frame N]\n"
                << "       perception_studio lidar --map-session PATH --output DIR [--scene NAME] [--first N] [--last N] [--method ICP|GICP|NDT|KISS-ICP|RKO-LIO]\n"
                << "       perception_studio lidar --inspect-loop FILE\n"
                << "       perception_studio lidar --rebuild-loop-maps GRAPH [--voxel M] [--output DIRECTORY]\n"
                << "       perception_studio lidar --compare-static-maps FILTERED [--voxel M]\n"
                << "       perception_studio lidar --dynamic-map-review REPORT.json\n"
                << "       perception_studio --session-quality PATH [--max-skew-ms MS]\n"
                << "       perception_studio --export-reviewed-scene PATH --labels DIR --scene NAME --output DIR [--frame TOKEN ...] [--track-revision FILE] [--road-labels REPORT] [--allow-empty]\n"
                << "       perception_studio vision --occupancy | --occupancy-review DIRECTORY\n"
                << "       perception_studio vision --navsim-training\n"
                << "       perception_studio vision --navsim-review DIRECTORY\n"
                << "       perception_studio vision --waymax-review REPORT.json\n"
                << "       perception_studio vision --vmax-example RUNTIME_DIRECTORY\n"
                << "       perception_studio vision --stride-review REPORT.json\n"
                << "       perception_studio vision --stride-example RUNTIME_DIRECTORY\n"
                << "       perception_studio vision --drivema-review REPORT.json\n"
                << "       perception_studio vision --grasp-review REPORT.json\n"
                << "       perception_studio vision --occupancy-forecast REPORT.json\n"
                << "       perception_studio vision --vector-map-review DIRECTORY|REPORT.json [--session PATH]\n"
                << "       perception_studio vision --trajectory-review DIRECTORY|REPORT.json\n"
                << "       perception_studio --industrial-job FILE [--output REPORT]\n"
                << "       perception_studio --industrial-export REPORT --output DIRECTORY\n"
                << "       perception_studio --bop FOLDER [--view N --image ID --instance N] [--output REPORT]\n"
                << "       perception_studio --bop FOLDER --image ID --segmentation depth|efficient-sam|sam2.1-tiny|sam2.1-meta-tiny [--compare | --candidate N --model N]\n"
                << "       perception_studio --bop FOLDER --image ID --pose-csv FILE [--view N --instance N --rank N]\n"
                << "       perception_studio --bop FOLDER --image ID --foundationpose [--view N --instance N] [--foundationpose-backend onnx-cpu|nvidia-cuda]\n"
                << "       perception_studio --bop FOLDER --image ID --foundationpose --segmentation METHOD --model N (--candidate N | --target-pixel X,Y) [--view N --instance N]\n"
                << "       perception_studio --bop FOLDER --image ID --segmentation sam2.1-tiny|sam2.1-meta-tiny --prompt-pixel X,Y [--model N] [--foundationpose --instance N]\n"
                << "       perception_studio --check-object-alignment RESULT\n"
                << "       perception_studio --draft-vehicle-alignment RESULT PICKS.json\n"
                << "       perception_studio vision --vehicle-draft FILE\n"
                << "       perception_studio vision --object-clouds RESULT [--gap TRACK FRAME | --align TRACK]\n"
                << "       perception_studio vision --mini-download\n"
                << "Run either workspace with --help to list its options.\n";
      return 0;
    }
    if (mode == "--version") {
      std::cout << perception::ProductName << " " PERCEPTION_VERSION "\n";
      return 0;
    }
    if (mode == "lidar" || mode == "--benchmark-backend") workspace = Workspace::Lidar;
    else if (mode != "vision" && mode != "--session" && mode != "--import-nuscenes") {
      std::cerr << "Unknown workspace. Use vision or lidar.\n";
      return 2;
    }
    if (mode == "vision" || mode == "lidar") args.erase(args.begin() + 1);
  }
  if (args.size() > 1 && args[1] == "--import-nuscenes") {
    if (args.size() < 3) throw std::runtime_error("--import-nuscenes needs an extracted dataset directory");
    const auto source = std::filesystem::u8path(args[2]);
    std::string release;
    std::vector<std::string> scenes;
    std::size_t end = 3;
    while (end < args.size() && (args[end] == "--release" || args[end] == "--scene")) {
      if (end + 1 >= args.size()) throw std::runtime_error("Missing value for " + args[end]);
      if (args[end] == "--release") release = args[end + 1];
      else scenes.push_back(args[end + 1]);
      end += 2;
    }
    perception::OpenNuScenesImport(source, true, release, scenes);
    args.erase(args.begin() + 1, args.begin() + end);
  }
  if (args.size() > 1 && args[1] == "--vehicle-draft") {
    if (args.size() < 3) throw std::runtime_error("--vehicle-draft needs a draft tracks.json");
    perception::OpenVehicleDraft(std::filesystem::absolute(std::filesystem::u8path(args[2])));
    args.erase(args.begin() + 1, args.begin() + 3);
  }
  if (args.size() > 1 && args[1] == "--object-clouds") {
    if (args.size() < 3) throw std::runtime_error("--object-clouds needs a static background result folder");
    if (args.size() > 3 && args[3] == "--align") {
      if (args.size() < 5 || args[4].empty()) throw std::runtime_error("--align needs a vehicle track ID");
      perception::OpenStaticResult(std::filesystem::u8path(args[2]), args[4]);
      args.erase(args.begin() + 1, args.begin() + 5);
    } else if (args.size() > 3 && args[3] == "--gap") {
      if (args.size() < 6) throw std::runtime_error("--gap needs a track ID and frame token");
      perception::OpenStaticResult(std::filesystem::u8path(args[2]), args[4], args[5]);
      args.erase(args.begin() + 1, args.begin() + 6);
    } else {
      perception::OpenStaticResult(std::filesystem::u8path(args[2]));
      args.erase(args.begin() + 1, args.begin() + 3);
    }
  }
  if (args.size() > 1 && args[1] == "--loop-review") {
    if (args.size() < 3) throw std::runtime_error("--loop-review needs a saved loop or scan alignment report");
    perception::OpenLoopReview(std::filesystem::u8path(args[2]));
    args.erase(args.begin() + 1, args.begin() + 3);
  }
  if (args.size() > 1 && args[1] == "--open-loop-maps") {
    if (args.size() < 3) throw std::runtime_error("--open-loop-maps needs a saved comparison.json");
    perception::OpenSavedLoopMaps(std::filesystem::u8path(args[2]));
    args.erase(args.begin() + 1, args.begin() + 3);
  }
  if (args.size() > 1 && args[1] == "--update-loop-maps") {
    if (args.size() < 3) throw std::runtime_error("--update-loop-maps needs a pose graph summary.json");
    perception::OpenLoopMapUpdate(std::filesystem::u8path(args[2]));
    args.erase(args.begin() + 1, args.begin() + 3);
  }
  if (args.size() > 1 && args[1] == "--mini-download") {
    perception::OpenNuScenesMiniDownload();
    args.erase(args.begin() + 1);
  }
  if (args.size() > 1 && args[1] == "--industrial-open") {
    if (args.size() < 3) throw std::runtime_error("--industrial-open needs a job file or BOP dataset directory");
    const auto path = std::filesystem::u8path(args[2]);
    if (args.size() > 3 && args[3] == "--industrial-segmentation") {
      if (args.size() < 5) throw std::runtime_error("--industrial-segmentation needs a method");
      perception::industrial::OpenAutomaticDataset(path, args[4]);
      args.erase(args.begin() + 1, args.begin() + 5);
    } else {
      if (std::filesystem::is_directory(path)) perception::industrial::OpenDataset(path, true);
      else perception::industrial::OpenJob(path);
      args.erase(args.begin() + 1, args.begin() + 3);
    }
  }
  if (workspace == Workspace::Vision && args.size() > 1 && args[1] == "--navsim-training") {
    perception::OpenNavsimTraining();
    args.erase(args.begin() + 1);
  }
  if (workspace == Workspace::Vision && args.size() > 1 &&
      (args[1] == "--navsim-review" || args[1] == "--trajectory-review")) {
    if (args.size() < 3) throw std::runtime_error("Trajectory analysis needs a review directory or score report");
    perception::OpenNavsimReview(std::filesystem::u8path(args[2]));
    args.erase(args.begin() + 1, args.begin() + 3);
  }

  if (workspace == Workspace::Vision && args.size() > 1 && args[1] == "--occupancy") {
    perception::OpenOccupancySetup();
    args.erase(args.begin() + 1);
  }
  if (workspace == Workspace::Vision && args.size() > 1 && args[1] == "--occupancy-review") {
    if (args.size() < 3) throw std::runtime_error("--occupancy-review needs an exported review folder");
    perception::OpenOccupancyReview(std::filesystem::u8path(args[2]));
    args.erase(args.begin() + 1, args.begin() + 3);
  }
  if (workspace == Workspace::Vision && args.size() > 1 && args[1] == "--occupancy-forecast") {
    if (args.size() < 3) throw std::runtime_error("--occupancy-forecast needs an exported forecast report");
    perception::OpenOccupancyForecast(std::filesystem::u8path(args[2]));
    args.erase(args.begin() + 1, args.begin() + 3);
  }
  if (workspace == Workspace::Vision && args.size() > 1 && args[1] == "--grasp-review") {
    if (args.size() < 3) throw std::runtime_error("Grasp review needs a saved report");
    perception::OpenGraspReport(std::filesystem::u8path(args[2]));
    args.erase(args.begin() + 1, args.begin() + 3);
  }
  if (workspace == Workspace::Vision && args.size() > 1 && args[1] == "--waymax-review") {
    if (args.size() < 3) throw std::runtime_error("--waymax-review needs a closed-loop report");
    perception::OpenWaymaxReview(std::filesystem::u8path(args[2]));
    args.erase(args.begin() + 1, args.begin() + 3);
  }
  if (workspace == Workspace::Vision && args.size() > 1 &&
      (args[1] == "--waymax-example" || args[1] == "--vmax-example")) {
    if (args.size() < 3) throw std::runtime_error("Closed-loop examples need a prepared runtime directory");
    perception::OpenWaymaxExample(std::filesystem::u8path(args[2]), args[1] == "--vmax-example");
    args.erase(args.begin() + 1, args.begin() + 3);
  }
  if (workspace == Workspace::Vision && args.size() > 1 && args[1] == "--vector-map-review") {
    if (args.size() < 3) throw std::runtime_error("--vector-map-review needs an exported review report");
    perception::OpenVectorMapReview(std::filesystem::u8path(args[2]));
    args.erase(args.begin() + 1, args.begin() + 3);
  }
  if (workspace == Workspace::Vision && args.size() > 1 && args[1] == "--stride-review") {
    if (args.size() < 3) throw std::runtime_error("--stride-review needs a STRIDE-QA report");
    perception::OpenStrideReview(std::filesystem::u8path(args[2]));
    args.erase(args.begin() + 1, args.begin() + 3);
  }
  if (workspace == Workspace::Vision && args.size() > 1 &&
      (args[1] == "--drivema-review" || args[1] == "--drivema-example")) {
    if (args.size() < 3) throw std::runtime_error("DriveMA needs a saved report or example directory");
    const auto target = std::filesystem::u8path(args[2]);
    if (args[1] == "--drivema-example") perception::OpenDriveMaExample(target);
    else perception::OpenDriveMaReview(target);
    args.erase(args.begin() + 1, args.begin() + 3);
  }
  if (workspace == Workspace::Vision && args.size() > 1 && args[1] == "--stride-example") {
    if (args.size() < 3) throw std::runtime_error("--stride-example needs a prepared runtime directory");
    perception::OpenStrideExample(std::filesystem::u8path(args[2]));
    args.erase(args.begin() + 1, args.begin() + 3);
  }
  if (args.size() > 1 && args[1] == "--dynamic-map-review") {
    if (args.size() < 3) throw std::runtime_error("--dynamic-map-review needs a KTH benchmark report");
    perception::OpenDynamicMapReview(std::filesystem::u8path(args[2]));
    args.erase(args.begin() + 1, args.begin() + 3);
  }
  if (workspace == Workspace::Lidar && args.size() > 1 && args[1] == "--map-session") {
    return perception::MapPreparedSession(args);
  }
  if (workspace == Workspace::Lidar && args.size() > 1 && args[1] == "--rebuild-loop-maps") {
    return perception::RebuildLoopMapsCommand(args);
  }
  if (workspace == Workspace::Lidar && args.size() > 1 && args[1] == "--loop-map-inputs") {
    return perception::ListLoopMapInputsCommand(args);
  }
  if (workspace == Workspace::Lidar && args.size() > 1 && args[1] == "--inspect-loop-maps") {
    if (args.size() != 3) throw std::runtime_error("--inspect-loop-maps needs a saved comparison.json");
    const auto result = perception::ReadLoopMaps(std::filesystem::u8path(args[2]));
    std::cout << "Saved maps: " << result.maps[0].map.size() << " initial / "
              << result.maps[1].map.size() << " optimized points | " << result.voxel_m << " m voxels";
    if (!result.maps[0].scans.empty()) {
      const auto& scans = result.maps[0].scans;
      std::cout << " | " << std::count_if(scans.begin(), scans.end(), [](const auto& scan) { return scan.pose.has_value(); })
                << " saved poses";
    }
    std::cout << '\n';
    return 0;
  }
  if (workspace == Workspace::Lidar && args.size() > 1 && args[1] == "--compare-static-maps") {
    return perception::CompareStaticMapsCommand(args);
  }
  if (workspace == Workspace::Lidar && args.size() > 1 && args[1] == "--inspect-loop") {
    if (args.size() != 3) throw std::runtime_error("--inspect-loop needs a loop review JSON report");
    const auto review = perception::ReadLoopDecisions(std::filesystem::u8path(args[2]));
    const auto& candidates = review.candidates;
    std::cout << (review.kiss_matcher ? "KISS-Matcher alignments: " : review.map_closures ? "MapClosures candidates: " : "Loop candidates: ")
              << candidates.size() << '\n';
    if (review.search) {
      const auto& run = *review.search;
      if (!run.examples.empty()) {
        const auto example = perception::BuildLoopOverlay(run.examples.front().pair);
        std::cout << "Reference pairs for inspection: " << run.examples.size()
                  << " | First pair points: " << example.anchor.points.size() << " / " << example.query.points.size() << '\n';
      }
      std::cout << "InLiER best per scan: " << run.best_pairs.size() << '\n'
                << "Returned with matching pose: " << run.matches << " / " << run.positives << '\n'
                << "Candidates on non-revisit scans: " << run.alerts << " / " << run.negatives << '\n';
    }
    if (!candidates.empty()) {
      const auto& first = candidates.at(review.search ? review.search->best_pairs.front() : 0);
      const auto scan = perception::BuildLoopOverlay(first);
      std::cout << "Anchor " << first.anchor.label << " | " << scan.anchor.points.size() << " points\n"
                << "Query " << first.query.label << " | " << scan.query.points.size() << " points\n"
                << "Query in anchor coordinates: " << scan.query.origin.x << ' ' << scan.query.origin.y << ' '
                << scan.query.origin.z << " m\n";
      if (first.reference_status == perception::LoopReference::Measured) {
        std::cout << "Alignment error: " << *first.translation_error_m << " m / " << *first.rotation_error_deg << " deg\n";
      }
    }
    return 0;
  }
  OpenSessionArgument(args, workspace, driving_recording);
  if (driving_studio) perception::OpenDrivingStudio(driving_recording);
  SetVisionStateDirectory();
#if defined(__linux__) && defined(GLFW_PLATFORM_X11)
  const auto* session_type = std::getenv("XDG_SESSION_TYPE");
  const auto* display = std::getenv("DISPLAY");
  // The Linux GLEW loader uses GLX. Use XWayland when the desktop provides it.
  if (session_type && std::string_view(session_type) == "wayland" && display && *display &&
      glfwPlatformSupported(GLFW_PLATFORM_X11)) glfwInitHint(GLFW_PLATFORM, GLFW_PLATFORM_X11);
#endif
  struct StudioLifetime { ~StudioLifetime() { perception::FinishStudioWindow(); } } lifetime;
  std::vector<char*> argv;
  for (auto& arg : args) argv.push_back(arg.data());
  argv.push_back(nullptr);
  const auto entry = workspace == Workspace::Vision ? RunVisionWorkspace : RunLidarWorkspace;
  return entry(static_cast<int>(args.size()), argv.data());
}
}

int main(int argc, char** argv) try
{
#ifdef _WIN32
  int count = 0;
  auto** wide = CommandLineToArgvW(GetCommandLineW(), &count);
  if (!wide) return 1;
  std::vector<std::string> args;
  for (int i = 0; i < count; ++i) args.push_back(std::filesystem::path(wide[i]).u8string());
  LocalFree(wide);
  return Run(std::move(args));
#else
  return Run(std::vector<std::string>(argv, argv + argc));
#endif
}
catch (const std::exception& error) {
  std::cerr << perception::ProductName << ": " << error.what() << '\n';
  return 1;
}
