#include "product_name.hpp"
#include "driving_studio_ui.hpp"
#include "driving_scene_controls.hpp"
#include "driving_download_queue.hpp"
#include "driving_dataset_preview.hpp"
#include "driving_dataset_tools.hpp"
#include "workspace_commands.hpp"
#include "driving_run_differences.hpp"
#include "driving_scene_labels.hpp"

#include "perception/alpamayo_plan.hpp"
#include "perception/ego_path.hpp"
#include "camera_lidar_preview.hpp"
#include "sensor_fault_ab_ui.hpp"
#include "driving_calibration_ui.hpp"
#include "driving_data_catalog.hpp"
#include "driving_perception_results.hpp"
#include "driving_pane_divider.hpp"
#include "driving_sensor_view.hpp"
#include "driving_lidar_library.hpp"
#include "failure_review.hpp"
#include "driving_road_review.hpp"
#include "driving_dashcam.hpp"
#include "track_review.hpp"
#include "perception/runtime_paths.hpp"
#include "perception/lidar_session.hpp"
#include "review_camera_selection.hpp"
#include "surround_review.hpp"

#include <imgui.h>
#include <lidar_viewer/benchmark_ui.hpp>
#include <lidar_viewer/config.hpp>
#include <lidar_viewer/dataset.hpp>
#include <lidar_viewer/detector_setup.hpp>
#include <lidar_viewer/file_dialog.hpp>
#include <lidar_viewer/learned_detector.hpp>
#include <lidar_viewer/mapping_ui.hpp>
#include <lidar_viewer/platform.hpp>
#include <lidar_viewer/settings_io.hpp>
#include <lidar_viewer/training_ui.hpp>
#include <lidar_viewer/ui_icons.hpp>
#include <algorithm>
#include <array>
#include <cctype>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <future>
#include <optional>
#include <map>
#include <set>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace perception {
namespace {
namespace fs = std::filesystem;
enum class Tab { Recordings, Scene };
enum class RecordingTool { Library, Training, Benchmark, ParkingImport };
enum class SceneShortcut { PointCloud, Fusion, Mapping, Labels };
enum class CheckTab { Failures, Labels, Compare, Road };
enum class DataFilter { All, Reference, Pose };
enum class ModelSetupGoal { Analyze, Compare, Differences, Live };
enum class ComparisonScope { All, Frustum, Vehicle, Temporal, Vision, LidarDetectors };

bool ExplicitComparison(ComparisonScope scope)
{
  return scope == ComparisonScope::Vision || scope == ComparisonScope::LidarDetectors;
}

bool InComparison(DrivingCameraModel model, ComparisonScope scope, DrivingCameraModel selected)
{
  if (scope == ComparisonScope::Vision) {
    const auto a = PipelineFor(model), b = PipelineFor(selected);
    return a.camera == b.camera && a.lidar == b.lidar && a.fusion == FusionMethod::Standard;
  }
  if (scope == ComparisonScope::LidarDetectors)
    return model == DrivingCameraModel::LidarOnly || model == DrivingCameraModel::TransFusionOnly;
  if (scope == ComparisonScope::Temporal)
    return model == DrivingCameraModel::LidarOnly || model == DrivingCameraModel::YoloX ||
           model == DrivingCameraModel::MobiusTemporal;
  if (scope == ComparisonScope::Frustum)
    return model == DrivingCameraModel::Frustum || model == DrivingCameraModel::MaskFrustum;
  if (scope == ComparisonScope::Vehicle)
    return model == DrivingCameraModel::AdaptiveMini || model == DrivingCameraModel::VehicleMini;
  return model == selected || PipelineFor(model).vision == VisionTracking::Motion3D;
}
struct RecentRecording { fs::path manifest; std::string scene; std::size_t frame{}; };

struct MaskFaultTest {
  lidar_viewer::TrainingJob worker;
  fs::path pending;
  nlohmann::json report;
  std::string error;
  int frames = 4;
  float yaw = 2.f;
  bool all_cameras = true;
};

struct PedestrianLabelGapReview {
  fs::path run;
  std::future<std::vector<DrivingPedestrianLabelGap>> reading;
  std::vector<DrivingPedestrianLabelGap> candidates;
  std::optional<std::size_t> selected;
  std::optional<DrivingPedestrianProposal> proposal;
  std::optional<DrivingPedestrianClip> clip;
  std::string proposal_status;
  std::string error;
  bool scroll_to_selection{};
};

struct PedestrianProposalJob {
  fs::path run, result;
  std::size_t index{};
  bool clip{};
};

struct DrivingAlignmentReview {
  std::filesystem::path file;
  std::vector<DrivingAlignmentLandmark> landmarks;
  std::vector<DrivingAlignmentResidual> residuals;
  DrivingAlignmentSummary summary;
  std::shared_ptr<const PreparedSession> scored_profile;
  std::optional<std::size_t> selected;
  std::optional<DrivingAlignmentLandmark> restore;
  std::string error;
  bool loaded{}, updated{};
};

struct SceneFindingSelection {
  std::string id;
  std::optional<FailureStatus> status;
  std::string error;
};

enum class DetectionCaseKind { All, FalsePositive, Missed, IdChange };

struct DetectionCase {
  std::size_t position;
  DetectionCaseKind kind;
  std::string label, reference, track, prior_track, previous_frame_track, next_frame_track;
};

struct DetectionIncident {
  std::vector<DetectionCase> frames;

  std::size_t First() const { return frames.front().position; }
  std::size_t Last() const { return frames.back().position; }
  bool IncludesContext(std::size_t position) const { return position + 1 >= First() && position <= Last() + 1; }
  const DetectionCase& At(std::size_t position) const { return frames[std::clamp(position, First(), Last()) - First()]; }
};

enum class FrameView { A, B, Overlay, Differences };

struct PinnedFrame {
  DrivingCameraModel model;
  DrivingFrameResult first;
  bool with_history{};
  FrameView view = FrameView::A;
  fs::path run;
  struct Differences {
    DrivingFrameResult a, b;
    struct Count { std::size_t a{}, paired{}, b{}; };
    std::map<std::string, Count> by_class;
  };
  std::optional<Differences> differences;

  void ClearSecond()
  {
    view = FrameView::A;
    differences.reset();
  }

  void Compare(const DrivingFrameResult& second)
  {
    const auto changes = CompareFrameBoxes(DrivingBoxCenters(first), DrivingBoxCenters(second));
    auto& diff = differences.emplace();
    diff.a.pinned = true;
    diff.b.current_playback = true;
    for (auto i : changes.only_a) diff.a.objects.push_back(first.objects[i]);
    for (auto j : changes.only_b) diff.b.objects.push_back(second.objects[j]);
    for (const auto& obj : first.objects) ++diff.by_class[obj.box.label].paired;
    for (const auto& obj : diff.a.objects) {
      auto& count = diff.by_class.at(obj.box.label);
      --count.paired;
      ++count.a;
    }
    for (const auto& obj : diff.b.objects) ++diff.by_class[obj.box.label].b;
    view = FrameView::Overlay;
  }
};

struct State {
  std::optional<PinnedFrame> pin;
  DrivingDataCatalog catalog;
  std::future<DrivingDataCatalog> scan;
  std::optional<DrivingSceneData> base_scene, scene;
  DrivingCalibrationEditor calibration;
  DrivingAlignmentReview alignment;
  DrivingPerceptionRun replay, comparison_replay, live;
  std::future<SceneTrackLabels> labels;
  std::optional<SceneTrackLabels> track_labels;
  DrivingCameraModel check_model = DrivingCameraModel::YoloX;
  std::future<FailureQueue> findings_request;
  std::optional<FailureQueue> findings;
  std::optional<SceneFindingSelection> selected_finding;
  std::string findings_error;
  MaskFaultTest mask_fault;
  bool reveal_findings{}, reveal_incident{}, sensor_fault_case{};
  CheckTab check_tab = CheckTab::Failures;
  bool show_sample_points{}, show_sample_boxes{};
  bool check_after_analysis{};
  PedestrianLabelGapReview pedestrian_labels;
  lidar_viewer::TrainingJob pedestrian_proposer;
  std::optional<PedestrianProposalJob> proposal_job;
  DrivingTrackReader history;
  DrivingRoadReview road;
  DrivingSensorView sensors, calibration_preview;
  std::optional<SceneShortcut> scene_shortcut;
  std::optional<std::tuple<fs::path, std::string, std::string>> calibration_preview_key;
  lidar_viewer::FileDialog picker;
  bool picking_samples{}, picking_camera{};
  DrivingLidarLibrary lidar_library;
  RecordingTool recording_tool{};
  bool parking_scene{}, parking_analysis{};
  std::unique_ptr<lidar_viewer::TrainingWorkspace> training;
  std::unique_ptr<lidar_viewer::BenchmarkWorkspace> benchmark;
  std::future<PreparedSession> opening_recording;
  std::unique_ptr<lidar_viewer::DetectorSetup> model_setup;
  std::optional<ModelSetupGoal> model_setup_goal;
  lidar_viewer::TrainingJob acquisition;
  lidar_viewer::TrainingJob evaluator;
  lidar_viewer::TrainingJob event_finder;
  lidar_viewer::TrainingJob detection_checks;
  lidar_viewer::TrainingJob sweep_comparison;
  lidar_viewer::FileDialog sweep_report_picker;
  fs::path sweep_output;
  nlohmann::json sweep_report;
  std::string sweep_reference;
  std::optional<DrivingFrameResult> sweep_baseline;
  int sweep_filter{};
  bool sweep_measured_only{};
  fs::path check_report, check_run, live_scene_manifest;
  std::string live_scene_id, check_status, case_status;
  std::optional<std::vector<DetectionIncident>> detection_incidents;
  int check_filter{};
  std::string check_class;
  std::set<std::string> check_classes;
  bool checking_live{};
  std::optional<std::size_t> selected_incident;
  std::optional<DrivingFrameResult> checked_result;
  lidar_viewer::TrainingJob alpamayo;
  fs::path alpamayo_output;
  std::optional<AlpamayoPlan> alpamayo_plan;
  std::string alpamayo_status;
  std::map<DrivingCameraModel, fs::path> completed_models;
  std::vector<DrivingCameraModel> comparison_queue;
  std::optional<DrivingCameraModel> model_before_comparison;
  std::optional<DrivingCameraModel> difference_choice;
  RunDifferences run_diff;
  bool preparing_differences{};
  ComparisonScope comparison_scope = ComparisonScope::All;
  fs::path public_report, evaluation_file, event_report, event_run;
  fs::path recent_file;
  std::optional<RecentRecording> recent;
  nlohmann::json comparison, events;
  std::string event_kind;
  int evaluation_range = 30;
  std::optional<DrivingFrameResult> result, comparison_result, live_result;
  std::optional<DrivingCameraModel> comparison_model;
  std::optional<std::vector<ReviewBox>> reference;
  DrivingCameraModel model = DrivingCameraModel::YoloX;
  std::optional<DrivingCameraModel> preferred_model;
  FusionMethod camera_fusion = FusionMethod::Standard;
  std::size_t cursor{};
  double next_frame_time{};
  float rate = 1.f;
  ImGuiTextFilter filter;
  std::string dataset_filter, split_filter, class_filter, selected, error;
  DataFilter capability = DataFilter::All;
  SensorGroup sensor_filter = SensorGroup::All;
  bool local_only{}, motion_only{}, focus_search{};
  std::optional<DatasetAction> dataset_action;
  DatasetDownloads downloads;
  DownloadQueueFile download_queue_file;
  double retry_queue_sync{};
  std::string reveal_download;
  bool show_transfer{};
  Tab tab = Tab::Scene;
  bool plan_requested{}, compact_header{}, status_in_header{}, sidebar_hidden{};
  bool show_road_mask{}, access_lane{};
  ScenePanels panels;
  bool entering_frame{}, focus_frame_input{};
  char frame_input[24]{};
  std::optional<float> side_panel_fraction, bottom_panel_fraction;
  std::unique_ptr<lidar_viewer::MappingWorkspace> mapping;
  std::vector<FrameHandle> mapping_frames;
  std::vector<std::size_t> mapping_positions;
  std::size_t mapping_revision{};
  bool open{}, use_active{}, playing{}, catalog_ready{}, refresh_queued{}, evaluation_fresh{}, analyze_on_play = true;
  bool cold_comparison{}, include_transfusion{}, model_checked{};
  bool preview_source_calibration{}, recent_loaded{}, open_initial_scene{}, video_review{};
  std::map<std::string_view, lidar_viewer::DetectorModelInstallation> model_installations;
  bool show_reference{}, reference_checked{}, reveal_road_review{};
  bool live_active{}, infer_once{};
  std::optional<std::size_t> processing_frame;
};

State state;

void LoadRecentRecording()
{
  if (state.recent_file.empty() || std::exchange(state.recent_loaded, true)) return;
  try {
    std::error_code status;
    if (fs::file_size(state.recent_file, status) > 16 * 1024 || status) return;
    std::ifstream file(state.recent_file);
    const auto value = nlohmann::json::parse(file);
    if (value.contains("layout")) state.sensors.RestoreLayout(SceneLayout::Load(value.at("layout")));
    const auto manifest = fs::u8path(value.at("manifest").get<std::string>());
    if (manifest.empty()) return;
    state.recent = RecentRecording{fs::weakly_canonical(manifest), value.at("scene").get<std::string>(),
                                  value.at("frame").get<std::size_t>()};
  } catch (const std::exception&) {
    state.recent.reset();
  }
}

const DrivingSceneData* RecentScene()
{
  LoadRecentRecording();
  if (!state.recent) return nullptr;
  const auto found = std::find_if(state.catalog.scenes.begin(), state.catalog.scenes.end(), [](const auto& scene) {
    return scene.recording->manifest == state.recent->manifest && scene.scene == state.recent->scene && scene.Playable();
  });
  return found == state.catalog.scenes.end() ? nullptr : &*found;
}

void SaveRecentRecording()
{
  if (state.recent_file.empty() || !state.base_scene) return;
  try {
    const auto& base = *state.base_scene;
    const nlohmann::json value{{"manifest", base.recording->manifest.u8string()}, {"scene", base.scene},
                               {"frame", state.cursor}, {"layout", state.sensors.Layout().Save()}};
    fs::create_directories(state.recent_file.parent_path());
    lidar_viewer::settings::AtomicWriteText(state.recent_file, value.dump(2) + "\n");
  } catch (const std::exception&) {
    // A recording remains usable when its recent-entry file cannot be updated.
  }
}

bool ModelInstalled(DrivingCameraModel model)
{
  if (!state.model_checked) {
    state.model_installations = lidar_viewer::LearnedDetector::ModelInstallations(lidar_viewer::ProjectResourcePath("python"));
    state.model_checked = true;
  }
  const auto found = state.model_installations.find(DrivingLidarModelID(model));
  return found != state.model_installations.end() && found->second != lidar_viewer::DetectorModelInstallation::Missing;
}

bool SettingUpModel()
{
  return state.model_setup && state.model_setup->Progress().Active();
}

void SetUpModel(DrivingCameraModel model, ModelSetupGoal goal)
{
  if (!state.model_setup) state.model_setup = std::make_unique<lidar_viewer::DetectorSetup>(PythonExecutable());
  const auto python_root = lidar_viewer::ProjectResourcePath("python");
  if (state.model_setup->Start(python_root, lidar_viewer::ProjectResourcePath("tools/setup_detector.py"), DrivingLidarModelID(model))) {
    state.model_setup_goal = goal;
    state.error.clear();
  }
}

const SessionFrame& FrameAt(std::size_t position)
{
  return state.scene->recording->frames.at(state.scene->frames.at(position));
}

void Refresh(const fs::path& datasets, std::shared_ptr<const PreparedSession> active)
{
  if (state.scan.valid()) { state.refresh_queued = true; return; }
  state.scan = std::async(std::launch::async, [datasets, active = std::move(active)] {
    return ReadDrivingDataCatalog(datasets, active);
  });
}

void StopLiveInference()
{
  state.run_diff.clip.reset();
  if (state.pin) state.pin->ClearSecond();
  state.live.Cancel();
  state.live_active = false;
  state.infer_once = false;
  state.processing_frame.reset();
  state.live_result.reset();
}

void ClearAlpamayo()
{
  state.alpamayo.Cancel();
  state.alpamayo_output.clear();
  state.alpamayo_plan.reset();
  state.alpamayo_status.clear();
}

void ClearDetectionCase()
{
  if (state.selected_incident || state.sweep_baseline) state.selected.clear();
  state.selected_incident.reset();
  state.reveal_incident = false;
  state.checked_result.reset();
  state.case_status.clear();
  state.sweep_reference.clear();
  state.sweep_baseline.reset();
  state.sensor_fault_case = false;
  state.sensors.ClearDetectionFocus();
}

void SetPosition(std::size_t cursor, std::string_view camera = {}, bool advancing = false)
{
  state.pin.reset();
  if (!advancing) state.run_diff.clip.reset();
  if (cursor != state.cursor) ClearAlpamayo();
  if (!advancing && (cursor != state.cursor || state.processing_frame)) StopLiveInference();
  state.cursor = cursor;
  state.result.reset();
  state.comparison_result.reset();
  state.live_result.reset();
  state.reference.reset();
  state.reference_checked = false;
  ClearDetectionCase();
  state.sensors.FocusReference();
  state.pedestrian_labels.selected.reset();
  state.pedestrian_labels.proposal.reset();
  state.pedestrian_labels.clip.reset();
  state.pedestrian_labels.proposal_status.clear();
  state.sensors.FocusPedestrianLabelGap();
  state.sensors.Select(FrameAt(cursor), camera);
}

void ClearDetectionChecks()
{
  state.run_diff.Clear();
  state.check_after_analysis = false;
  state.detection_checks.Cancel();
  state.check_report.clear();
  state.check_run.clear();
  state.check_status.clear();
  state.check_filter = 0;
  state.check_class.clear();
  state.check_classes.clear();
  ClearDetectionCase();
  state.detection_incidents.reset();
  state.sweep_comparison.Cancel();
  state.sweep_output.clear();
  state.sweep_report_picker.Cancel();
  state.sweep_report = nullptr;
}

std::optional<std::vector<ReviewBox>> ReadSceneReference(const SessionFrame& frame)
{
  if (!state.scene->official_labels) return {};
  const auto labels = LocalSessionLabels(*state.base_scene->recording);
  if (labels.empty() || !fs::is_regular_file(SessionLabelDirectory(frame, labels) / "scene.json")) return {};
  auto loaded = LoadLabelReview(frame, labels, false);
  if (loaded.original.value("source", "") != "ground_truth" || !loaded.original.contains("provenance") ||
      loaded.original.at("provenance").value("annotation_origin", "") != "dataset") return {};
  return std::move(loaded.boxes);
}

DrivingSceneData SceneWithCalibration(const DrivingSceneData& base, const std::optional<DrivingCalibrationProfile>& profile)
{
  if (!profile) return base;
  auto session = std::make_shared<PreparedSession>(ReadPreparedSession(profile->manifest));
  if (session->frames.size() != base.recording->frames.size()) throw std::runtime_error("Calibration profile changed the frame list.");
  for (const auto index : base.frames) {
    const auto& frame = session->frames.at(index);
    const auto& source = base.recording->frames.at(index);
    if (frame.dataset != source.dataset || frame.scene != source.scene || frame.token != source.token ||
        frame.timestamp_ns != source.timestamp_ns || frame.timestamp_domain != source.timestamp_domain ||
        frame.world_from_ego != source.world_from_ego || frame.world_from_lidar != source.world_from_lidar ||
        frame.detector_from_lidar != source.detector_from_lidar)
      throw std::runtime_error("Calibration profile changed the recording geometry or identity.");
  }
  auto scene = base;
  scene.recording = std::move(session);
  scene.synchronized_frames = std::count_if(scene.frames.begin(), scene.frames.end(), [&](std::size_t index) {
    return HasSynchronizedDrivingCamera(scene.recording->frames.at(index));
  });
  return scene;
}

bool HasLidarPerceptionInput(const DrivingSceneData& scene)
{
  return !scene.frames.empty() && scene.detector_ready == scene.frames.size();
}

bool HasLidarEvaluation(const DrivingSceneData& scene)
{
  return scene.official_labels && HasLidarPerceptionInput(scene) &&
         SupportsDrivingModel(scene, DrivingCameraModel::TransFusionOnly);
}

void UseScene(const DrivingSceneData& scene, const fs::path& datasets, std::size_t position = 0)
{
  state.parking_scene = false;
  StopLiveInference();
  ClearDetectionChecks();
  state.live_scene_manifest.clear();
  ClearAlpamayo();
  auto calibrated = scene;
  std::optional<DrivingCalibrationProfile> profile;
  std::string error;
  try {
    if (scene.paired_frames) profile = LoadDefaultDrivingCalibration(datasets.parent_path() / "driving-calibrations", scene);
    calibrated = SceneWithCalibration(scene, profile);
  } catch (const std::exception& problem) {
    profile.reset();
    error = std::string("Opened with source calibration. ") + problem.what();
  }
  state.playing = false;
  state.model = state.preferred_model.value_or(DrivingCameraModel::YoloX);
  if (HasLidarPerceptionInput(calibrated) && !calibrated.synchronized_frames &&
      (PipelineFor(state.model).camera != CameraDetector::Off || !SupportsDrivingModel(calibrated, state.model)))
    state.model = DrivingCameraModel::LidarOnly;
  state.replay.Select(calibrated, datasets.empty() ? fs::path{} : datasets.parent_path() / "driving-perception", state.model);
  state.road.Reset();
  state.scene = std::move(calibrated);
  state.base_scene = scene;
  state.check_tab = scene.official_labels ? CheckTab::Failures : CheckTab::Labels;
  state.selected_finding.reset();
  state.calibration.Reset(profile);
  state.alignment = {};
  state.calibration_preview.Reset();
  state.calibration_preview_key.reset();
  state.comparison = nullptr;
  state.comparison_model.reset();
  state.difference_choice.reset();
  state.completed_models.clear();
  state.evaluation_fresh = false;
  state.selected.clear();
  state.show_reference = false;
  state.show_sample_points = state.show_sample_boxes = false;
  state.panels = {};
  state.entering_frame = false;
  state.sidebar_hidden = false;
  state.mapping_frames.clear();
  state.mapping_positions.clear();
  ++state.mapping_revision;
  state.reveal_road_review = false;
  state.show_road_mask = false;
  state.error = std::move(error);
  state.sensors.Reset();
  state.sensors.SetSensors(scene.images != 0, scene.scans != 0);
  state.sensors.UseImuRecording(scene.recording->manifest);
  auto next = std::min(position, scene.frames.size() - 1);
  const auto playable = [](const SessionFrame& frame) {
    return HasDrivingScan(frame) || std::any_of(frame.cameras.begin(), frame.cameras.end(), HasDrivingCameraImage);
  };
  if (!playable(FrameAt(next))) {
    for (std::size_t offset = 1; offset < scene.frames.size(); ++offset) {
      const auto candidate = (next + offset) % scene.frames.size();
      if (playable(FrameAt(candidate))) { next = candidate; break; }
    }
  }
  SetPosition(next);
  state.tab = Tab::Scene;
}

void OpenInitialScene(const fs::path& datasets)
{
  if (state.acquisition.Running() || state.picker.Active() || !std::exchange(state.open_initial_scene, false)) return;
  if (const auto* recent = RecentScene()) {
    UseScene(*recent, datasets, state.recent->frame);
    return;
  }
  const auto priority = [](const DrivingSceneData& scene) {
    return std::tuple{scene.paired_frames > 1, scene.paired_frames > 0, scene.Playable()};
  };
  const auto& scenes = state.catalog.scenes;
  const auto initial = std::max_element(scenes.begin(), scenes.end(), [&](const auto& a, const auto& b) {
    return priority(a) < priority(b);
  });
  if (initial == scenes.end() || !initial->Playable()) return;

  const auto first_pair = std::find_if(initial->frames.begin(), initial->frames.end(), [&](std::size_t index) {
    const auto& frame = initial->recording->frames[index];
    return HasDrivingScan(frame) && std::any_of(frame.cameras.begin(), frame.cameras.end(), HasDrivingCameraImage);
  });
  const auto position = first_pair == initial->frames.end() ? 0 : static_cast<std::size_t>(first_pair - initial->frames.begin());
  UseScene(*initial, datasets, position);
}

void TogglePlayback(bool can_analyze);

std::string LastLine(std::string log)
{
  const auto end = log.find_last_not_of("\r\n ");
  if (end == std::string::npos) return {};
  log.resize(end + 1);
  const auto start = log.find_last_of("\r\n");
  return start == std::string::npos ? log : log.substr(start + 1);
}

void Acquire(const fs::path& datasets, const std::string& source, const fs::path& camera = {})
{
  if (datasets.empty()) throw std::runtime_error("The datasets folder is unavailable.");
  const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
  const auto job = datasets.parent_path() / "driving-imports" / (std::to_string(stamp) + "-" + std::to_string(lidar_viewer::ProcessId()));
  if (!fs::create_directories(job)) throw std::runtime_error("Unable to create a dataset import folder.");
  state.public_report = job / "report.json";
  std::vector<std::string> command{PythonExecutable().u8string(), "-u",
      (ToolsDirectory() / "driving_public_recording.py").u8string(), datasets.u8string(), source,
      "--report", state.public_report.u8string(), "--progress", (job / "progress.json").u8string()};
  if (!camera.empty()) command.insert(command.end(), {"--camera-path", camera.u8string()});
  state.acquisition.StartCommand(command, job / "run.log");
  state.error.clear();
}

bool Transferring()
{
  return state.downloads.Active() != nullptr;
}

bool BrowsingDatasets()
{
  return state.tab == Tab::Recordings && state.recording_tool == RecordingTool::Library &&
         !state.video_review && !state.lidar_library.ChoosingBag();
}

void OpenImportedScene(const fs::path& manifest, const fs::path& datasets)
{
  const auto scenes = IndexDrivingRecording(std::make_shared<PreparedSession>(ReadPreparedSession(manifest)));
  const auto first = std::find_if(scenes.begin(), scenes.end(), [](const auto& scene) { return scene.Playable(); });
  if (first == scenes.end()) throw std::runtime_error("No images or scans available in the recording.");
  UseScene(*first, datasets);
}

void FinishImport(const fs::path& manifest, const fs::path& datasets, const DrivingSceneData* local = nullptr)
{
  auto* transfer = state.downloads.Active();
  if (transfer && transfer->phase == DownloadPhase::Stopping) return;
  if (BrowsingDatasets() && !state.replay.Running() && !state.evaluator.Running() && !SettingUpModel() &&
      (!transfer || (transfer->item.open_after && !state.dataset_action))) {
    if (local) UseScene(*local, datasets);
    else OpenImportedScene(manifest, datasets);
    if (transfer) {
      transfer->phase = DownloadPhase::Ready;
      state.downloads.Remove(transfer->item.row.source);
    }
  } else if (transfer) {
    transfer->manifest = manifest;
    transfer->phase = DownloadPhase::Ready;
  }
}

void PollAcquisition(const fs::path& datasets, const std::shared_ptr<const PreparedSession>& active)
{
  if (!state.acquisition.Running()) return;
  const bool cancelled = state.acquisition.Stopping();
  state.acquisition.Poll();
  if (state.acquisition.Running()) return;
  if (cancelled) return;
  if (state.acquisition.ExitCode().value_or(1) != 0) {
    const auto failure = LastLine(state.acquisition.LogTail(1400));
    throw std::runtime_error(failure.empty() ? "Could not add the public recording." : failure);
  }
  std::ifstream stream(state.public_report);
  const auto receipt = nlohmann::json::parse(stream);
  if (receipt.at("type") != "DrivingPublicRecording" || receipt.at("schema_version") != 1)
    throw std::runtime_error("Invalid public recording receipt.");
  const auto manifest = fs::canonical(fs::u8path(receipt.at("manifest").get<std::string>()));
  const auto relative = manifest.lexically_relative(fs::canonical(datasets));
  if (relative.empty() || relative.has_root_path() || *relative.begin() == ".." || manifest.filename() != "frames.jsonl")
    throw std::runtime_error("The imported manifest is not in the dataset library.");
  if (*relative.begin() == "local-cameras") RegisterDrivingRecording(datasets, manifest);
  Refresh(datasets, active);
  FinishImport(manifest, datasets);
}

void HandleOpen(const fs::path& datasets, const std::shared_ptr<const PreparedSession>& active, std::size_t active_frame)
{
  if (const auto picked = state.picker.Poll()) {
    const bool samples = std::exchange(state.picking_samples, false);
    const bool camera = std::exchange(state.picking_camera, false);
    if (!picked->error.empty()) throw std::runtime_error(picked->error);
    if (!picked->path.empty()) {
      state.error.clear();
      auto extension = picked->path.extension().u8string();
      std::transform(extension.begin(), extension.end(), extension.begin(), [](unsigned char c) { return std::tolower(c); });
      if (camera || extension == ".jpg" || extension == ".jpeg" || extension == ".png" || extension == ".bmp") {
        Acquire(datasets, "camera-local", picked->path);
      } else if (IsRos2BagInput(picked->path)) {
        state.lidar_library.ChooseBag(picked->path);
        state.tab = Tab::Recordings;
      } else {
        state.opening_recording = std::async(std::launch::async, OpenLocalDrivingRecording, datasets,
                                            LidarInput{picked->path, {}, {}, samples});
      }
    }
  }
  if (!state.opening_recording.valid()) if (auto recording = state.lidar_library.TakeRecording()) {
    state.error.clear();
    state.opening_recording = std::async(std::launch::async, OpenLocalDrivingRecording, datasets, std::move(*recording));
  }
  if (state.opening_recording.valid() && state.opening_recording.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
    const auto local = std::make_shared<PreparedSession>(state.opening_recording.get());
    const auto scenes = IndexDrivingRecording(local);
    const auto playable = std::find_if(scenes.begin(), scenes.end(), [](const auto& scene) { return scene.Playable(); });
    if (playable == scenes.end()) throw std::runtime_error("No local images or scans from this recording are available.");
    RegisterDrivingRecording(datasets, local->manifest);
    Refresh(datasets, active);
    FinishImport(local->manifest, datasets, &*playable);
  }
  if (!std::exchange(state.open, false)) return;
  state.error.clear();
  Refresh(datasets, active);
  if (state.scene && !state.sensors.HasSensorData() && !state.sensors.Loading()) state.sensors.Select(FrameAt(state.cursor));
  if (!std::exchange(state.use_active, false) || !active || active_frame >= active->frames.size() ||
      state.replay.Running() || state.evaluator.Running() || SettingUpModel()) return;
  for (const auto& scene : IndexDrivingRecording(active)) {
    const auto found = std::find(scene.frames.begin(), scene.frames.end(), active_frame);
    if (found == scene.frames.end() || !scene.Playable()) continue;
    UseScene(scene, datasets, static_cast<std::size_t>(found - scene.frames.begin()));
    break;
  }
}

void FilterCombo(const char* id, const char* all, std::string& current, bool dataset)
{
  ImGui::SetNextItemWidth(dataset ? 153.f : 137.f);
  if (!ImGui::BeginCombo(id, current.empty() ? all : current.c_str())) return;
  if (ImGui::Selectable(all, current.empty())) current.clear();
  std::vector<std::string> values;
  if (dataset) {
    for (const auto& row : state.catalog.entries) values.push_back(row.dataset);
  } else {
    for (const auto& scene : state.catalog.scenes) values.push_back(scene.split);
  }
  std::sort(values.begin(), values.end());
  values.erase(std::unique(values.begin(), values.end()), values.end());
  for (const auto& value : values) if (ImGui::Selectable(value.c_str(), value == current)) current = value;
  ImGui::EndCombo();
}

void ClearDatasetFilters()
{
  state.filter.Clear();
  state.dataset_filter.clear();
  state.split_filter.clear();
  state.class_filter.clear();
  state.sensor_filter = SensorGroup::All;
  state.capability = DataFilter::All;
  state.local_only = state.motion_only = false;
}

const char* SensorLabel(SensorGroup group)
{
  switch (group) {
    case SensorGroup::All: return "All";
    case SensorGroup::CameraLidar: return "Camera + LiDAR";
    case SensorGroup::CameraOnly: return "Camera";
    case SensorGroup::LidarOnly: return "LiDAR";
    case SensorGroup::Missing: return "Unavailable";
  }
  return "";
}

bool Matches(const DrivingDatasetEntry& row)
{
  if ((state.local_only && !row.Available()) || (state.motion_only && !row.imu) ||
      (!state.dataset_filter.empty() && state.dataset_filter != row.dataset)) return false;
  if (state.filter.IsActive()) {
    const auto text = row.title + " " + row.dataset + " " + row.source + " " + row.keywords +
                      " " + SensorLabel(row.sensors) + (row.imu ? " IMU" : "");
    if (!state.filter.PassFilter(text.c_str())) return false;
  }
  if (!row.local)
    return state.split_filter.empty() && state.class_filter.empty() && state.capability == DataFilter::All;
  const auto& scene = state.catalog.scenes[*row.local];
  if ((!state.split_filter.empty() && state.split_filter != scene.split) ||
      (!state.class_filter.empty() && !scene.class_frames.count(state.class_filter))) return false;
  switch (state.capability) {
    case DataFilter::All: return true;
    case DataFilter::Reference: return scene.official_labels > 0;
    case DataFilter::Pose: return scene.ego_poses > 0;
  }
  return false;
}

void DrawRecordingDuration(const DrivingSceneData& scene)
{
  if (!scene.duration_seconds) {
    ImGui::TextDisabled("—");
    ImGui::SetItemTooltip("A shared timestamp clock is required for this recording.");
  } else {
    const double seconds = *scene.duration_seconds;
    if (seconds >= 60.) {
      const auto minutes = static_cast<long long>(seconds / 60.);
      ImGui::Text("%lldm %.0fs", minutes, std::floor(seconds - 60. * static_cast<double>(minutes)));
    } else {
      ImGui::Text("%.2f s", seconds);
    }
    ImGui::SetItemTooltip("%.3f s between the first and last timestamps%s", seconds,
                          scene.frames.size() == 1 ? " · single frame" : "");
  }
}

std::string FormatDataSize(std::uintmax_t bytes)
{
  constexpr const char* units[] = {"B", "kB", "MB", "GB", "TB", "PB", "EB"};
  double size = static_cast<double>(bytes);
  std::size_t unit = 0;
  while (size >= 1000. && unit + 1 < std::size(units)) {
    size /= 1000.;
    ++unit;
  }
  char text[48];
  std::snprintf(text, sizeof(text), unit ? "%.2f %s" : "%.0f %s", size, units[unit]);
  return text;
}

void DrawRecordingSize(const DrivingSceneData& scene)
{
  if (!scene.sensor_bytes) {
    ImGui::TextDisabled("—");
    ImGui::SetItemTooltip("No local camera or LiDAR file sizes available.");
    return;
  }
  ImGui::TextUnformatted(FormatDataSize(*scene.sensor_bytes).c_str());
  ImGui::SetItemTooltip("%ju bytes in unique local camera and LiDAR files", *scene.sensor_bytes);
}

void DrawAddRecording(const fs::path& datasets)
{
  ImGui::BeginDisabled(state.opening_recording.valid() || state.lidar_library.Pending());
  if (ImGui::Button("Import…")) ImGui::OpenPopup("##AddRecording");
  ImGui::EndDisabled();
  if (ImGui::BeginPopup("##AddRecording")) {
    if (ImGui::MenuItem("File…")) state.picker.OpenFile(datasets);
    ImGui::SetItemTooltip("Manifest, image, LiDAR scan, PCAP, MCAP or ROS 2 metadata.");
    if (ImGui::MenuItem("Camera folder…")) {
      state.picking_camera = true;
      state.picker.OpenDirectory(datasets);
    }
    if (ImGui::MenuItem("Recording or LiDAR folder…")) state.picker.OpenDirectory(datasets);
    if (ImGui::MenuItem("Parking BEV folder…")) state.recording_tool = RecordingTool::ParkingImport;
    if (ImGui::MenuItem("Labeled LiDAR samples…")) OpenDrivingSamplePicker(datasets);
    ImGui::Separator();
    if (ImGui::MenuItem("Analyze video file…")) {
      state.video_review = true;
      state.tab = Tab::Recordings;
    }
    ImGui::SetItemTooltip("Analyze lanes, signals, and signs in a camera video.");
    ImGui::EndPopup();
  }
}

void DrawLocalImport()
{
  if (Transferring()) return;
  if (state.opening_recording.valid()) ImGui::TextDisabled("Opening recording…");
  if (state.acquisition.Running()) {
    const auto progress = LastLine(state.acquisition.LogTail(500));
    ImGui::TextWrapped("%s", progress.empty() ? "Importing images…" : progress.c_str());
    if (ImGui::SmallButton("Cancel import")) state.acquisition.Cancel();
  }
}

void DrawSceneStart()
{
  if (!state.catalog_ready && state.scan.valid()) {
    ImGui::TextDisabled("Loading datasets…");
    return;
  }
  if (PrimaryAction("Browse datasets")) state.tab = Tab::Recordings;
  DrawLocalImport();
}

void UpdateDatasetProgress(DatasetTransfer& action)
{
  auto& status = action.progress;
  if (action.phase == DownloadPhase::Stopping) { status = {"Stopping…"}; return; }
  if (state.opening_recording.valid()) { status = {"Indexing recording"}; return; }
  if (const auto progress = state.lidar_library.ExampleProgress()) {
    using Stage = lidar_viewer::ExampleStage;
    if (progress->stage == Stage::Preparing) status = {"Preparing scans", 0, 0, progress->bytes};
    else if (progress->stage == Stage::Checking) status = {"Checking files"};
    else status = {"Downloading", progress->bytes, progress->total_bytes};
    return;
  }
  if (!state.acquisition.Running() || ImGui::GetTime() < action.next_poll) return;
  action.next_poll = ImGui::GetTime() + .15;
  std::ifstream input(state.public_report.parent_path() / "progress.json");
  if (!input) return;
  auto record = nlohmann::json::parse(input, nullptr, false);
  if (!record.is_object() || !record["stage"].is_string() || !record["unit"].is_string() ||
      !record["done"].is_number_unsigned() || !record["total"].is_number_unsigned() ||
      !record["received"].is_number_unsigned()) return;
  status = {record["stage"].get<std::string>(), record["done"].get<std::uintmax_t>(),
            record["total"].get<std::uintmax_t>(), record["received"].get<std::uintmax_t>(),
            record["unit"].get<std::string>()};
}

std::string DatasetProgressText(const DatasetProgress& status)
{
  if (status.unit != "bytes") {
    const auto items = std::to_string(status.done) + " / " + std::to_string(status.total) + " " + status.unit;
    return status.received ? items + "  ·  " + FormatDataSize(status.received) : items;
  }
  if (status.total) return FormatDataSize(status.done) + " / " + FormatDataSize(status.total);
  return status.done || status.received ? FormatDataSize(status.done ? status.done : status.received) : "";
}

void TickDownload(const fs::path& datasets)
{
  if (!Transferring()) {
    if (state.acquisition.Running() || state.opening_recording.valid() || state.lidar_library.Pending() ||
        state.picker.Active()) return;
    auto* next = state.downloads.StartNext();
    if (!next) return;
    const auto& item = next->item;
    try {
      if (item.row.example) state.lidar_library.StartExample(*item.row.lengths.at(item.length));
      else Acquire(datasets, item.row.source);
    } catch (const std::exception& problem) {
      next->Fail(problem.what());
      return;
    }
  }
  auto& transfer = *state.downloads.Active();
  if (!BrowsingDatasets()) transfer.item.open_after = false;
  if (!state.acquisition.Running() && !state.opening_recording.valid() && !state.lidar_library.Pending()) {
    if (transfer.phase == DownloadPhase::Stopping) transfer.phase = DownloadPhase::Cancelled;
    else transfer.Fail("The download ended without a recording.");
    return;
  }
  UpdateDatasetProgress(transfer);
  const auto& progress = transfer.progress;
  if (progress.stage != "Downloading") transfer.rate = {};
  else {
    const auto now = std::chrono::steady_clock::now().time_since_epoch();
    transfer.rate.Observe(std::chrono::duration<double>(now).count(),
                          progress.unit == "bytes" ? progress.done : progress.received);
  }
}

std::string DownloadSpeed(const DatasetTransfer& transfer)
{
  if (transfer.rate.BytesPerSecond() < 1.) return {};
  auto speed = FormatDataSize(static_cast<std::uintmax_t>(transfer.rate.BytesPerSecond())) + "/s";
  const auto& progress = transfer.progress;
  if (progress.unit == "bytes") {
    if (const auto seconds = transfer.rate.SecondsLeft(progress.total)) {
      char eta[48];
      if (*seconds >= 3600.) std::snprintf(eta, sizeof(eta), "  ·  ~%.1f h left", *seconds / 3600.);
      else if (*seconds >= 60.) std::snprintf(eta, sizeof(eta), "  ·  ~%.0f min left", *seconds / 60.);
      else std::snprintf(eta, sizeof(eta), "  ·  ~%.0f s left", *seconds);
      speed += eta;
    }
  }
  return speed;
}

std::string DownloadStatus(const DatasetTransfer& transfer)
{
  switch (transfer.phase) {
    case DownloadPhase::Queued: return state.downloads.Paused() ? "Paused" : "Queued";
    case DownloadPhase::Ready: return "Ready";
    case DownloadPhase::Failed: return "Failed";
    case DownloadPhase::Cancelled: return "Cancelled";
    case DownloadPhase::Stopping: return "Stopping…";
    case DownloadPhase::Running: break;
  }
  const auto& progress = transfer.progress;
  if (!progress.HasProgress()) return progress.stage;
  if (progress.done >= progress.total) return "100%";
  const int percent = static_cast<int>(100.f * progress.Fraction());
  return percent ? std::to_string(std::min(percent, 99)) + "%" : "<1%";
}

float DownloadBar(const DatasetProgress& progress)
{
  // Some providers only report whole files. Animate until the first one lands.
  return progress.HasProgress() ? progress.Fraction() : -static_cast<float>(ImGui::GetTime()) - 1.f;
}

void DrawDatasetInfo(const DatasetAction& action)
{
  const auto& row = action.row;
  if (!row.example && row.info.contents.empty() && row.info.homepage.empty() && !action.local) return;
  if (!ImGui::TreeNode("Dataset info")) return;
  const auto link = [](const char* label, const std::string& url) {
    if (url.rfind("https://", 0) == 0 || url.rfind("http://", 0) == 0)
      ImGui::TextLinkOpenURL(label, url.c_str());
  };
  if (row.example) {
    const auto& clip = row.lengths.empty() ? *row.example : *row.lengths.at(action.length);
    const auto& info = lidar_viewer::ExampleRecordingDetails(clip.kind);
    ImGui::TextWrapped("%s · %s", clip.sensor, info.location);
    ImGui::TextWrapped("%s", info.description);
    ImGui::TextWrapped("%s", info.included_data);
    ImGui::TextWrapped("%s", clip.license);
    if (info.source_url) link("Source", info.source_url);
  } else {
    const auto& info = row.info;
    if (!info.contents.empty()) ImGui::TextWrapped("%s", info.contents.c_str());
    if (!info.license.empty()) ImGui::TextWrapped("%s", info.license.c_str());
    link("Source", info.homepage);
    if (!info.license_url.empty()) {
      ImGui::SameLine();
      link("License", info.license_url);
    }
    if (row.source == "kradar" || (action.local && action.local->dataset == "KAIST K-Radar")) {
      ImGui::SameLine();
      link("Full sequences", "https://github.com/kaist-avelab/K-Radar/blob/main/docs/dataset.md#preparing-the-dataset");
    }
  }
  const auto tools = DatasetToolsFor(action);
  if (tools.lidar && !tools.map) ImGui::TextWrapped("Map requires at least two LiDAR scans.");
  if (tools.camera && tools.lidar && !tools.calibrate)
    ImGui::TextWrapped("Calibrate needs an image with camera geometry paired with a scan.");
  if (row.imu && tools.map)
    ImGui::TextWrapped("LiDAR–IMU odometry also requires per-point timing and a compatible solver.");
  if (action.local) {
    const auto& scene = *action.local;
    if (scene.images) ImGui::Text("Camera images  %zu", scene.images);
    if (scene.scans) ImGui::Text("LiDAR scans  %zu", scene.scans);
    if (scene.images && scene.scans) ImGui::Text("Synchronized frames  %zu", scene.synchronized_frames);
    if (scene.official_labels) ImGui::Text("Frames with 3D labels  %zu", scene.official_labels);
    if (scene.ego_poses) ImGui::Text("Ego poses  %zu", scene.ego_poses);
    if (ImGui::SmallButton("Copy path")) ImGui::SetClipboardText(scene.recording->manifest.u8string().c_str());
  }
  ImGui::TreePop();
}

void DrawDatasetTransfer(DatasetTransfer& transfer)
{
  const auto& progress = transfer.progress;
  ImGui::TextUnformatted(progress.stage.c_str());
  if (progress.HasProgress()) {
    ImGui::SameLine();
    ImGui::TextDisabled("%s", DownloadStatus(transfer).c_str());
  }
  const auto speed = DownloadSpeed(transfer);
  const float free = ImGui::GetContentRegionAvail().x - ImGui::CalcTextSize(speed.c_str()).x;
  if (!speed.empty() && free > ImGui::GetItemRectMax().x - ImGui::GetWindowPos().x) {
    ImGui::SameLine(ImGui::GetCursorPosX() + free);
    ImGui::TextDisabled("%s", speed.c_str());
  }
  ImGui::ProgressBar(DownloadBar(progress), {-1.f, ImGui::GetFontSize() * .65f}, "");
  const auto detail = DatasetProgressText(progress);
  if (detail.empty()) ImGui::Dummy({0.f, ImGui::GetTextLineHeight()});
  else ImGui::TextDisabled("%s", detail.c_str());
  const bool stopping = transfer.phase == DownloadPhase::Stopping;
  ImGui::BeginDisabled(stopping || state.downloads.Waiting());
  ImGui::Checkbox("Open when ready", &transfer.item.open_after);
  ImGui::EndDisabled();
  ImGui::Spacing();
  if (ImGui::Button("Hide")) ImGui::CloseCurrentPopup();
  ImGui::SameLine();
  ImGui::BeginDisabled(stopping || state.opening_recording.valid());
  if (ImGui::Button(state.downloads.Waiting() ? "Cancel current" : "Cancel")) {
    transfer.phase = DownloadPhase::Stopping;
    if (state.acquisition.Running()) state.acquisition.Cancel();
    else state.lidar_library.CancelExample();
  }
  ImGui::EndDisabled();
}

void DrawDatasetOptions(DatasetAction& action)
{
  const auto& row = action.row;
  if (action.local) {
    const auto& scene = *action.local;
    if (scene.frames.size() == 1) ImGui::TextUnformatted("1 frame");
    else ImGui::Text("%zu frames", scene.frames.size());
    if (scene.duration_seconds && scene.frames.size() > 1) {
      ImGui::SameLine(); ImGui::TextDisabled("·"); ImGui::SameLine(); DrawRecordingDuration(scene);
    }
    if (scene.sensor_bytes) {
      ImGui::SameLine(); ImGui::TextDisabled("·"); ImGui::SameLine(); DrawRecordingSize(scene);
    }
    return;
  }
  if (row.Available()) return;
  if (row.lengths.size() > 1) {
    for (std::size_t i = 0; i < row.lengths.size(); ++i) {
      const auto& clip = *row.lengths[i];
      const auto frames = ExampleFrames(clip);
      std::string option;
      if (clip.frame_rate > 0. && clip.kind != lidar_viewer::ExampleKind::Quick)
        option = std::to_string(std::lround(double(frames) / clip.frame_rate)) + " s · ";
      option += std::to_string(frames) + " frames · " + FormatDataSize(clip.TotalBytes());
      if (ImGui::RadioButton(option.c_str(), action.length == i)) action.length = i;
    }
  } else if (row.download_bytes) ImGui::TextDisabled("Estimated size  %s", FormatDataSize(row.download_bytes).c_str());
  if (Transferring() || state.downloads.Waiting()) ImGui::TextDisabled("Queued downloads stay in Datasets.");
  else ImGui::Checkbox("Open when ready", &action.open_after);
}

void DrawDownloadHeading(const DatasetAction& action, bool show_tools = false)
{
  const auto& row = action.row;
  ImGui::TextWrapped("%s", row.title.c_str());
  ImGui::TextDisabled("%s · %s%s", row.dataset.c_str(), SensorLabel(row.sensors), row.imu ? " + IMU" : "");
  if (show_tools)
    ImGui::TextWrapped("%s", DatasetToolsFor(action).Summary().c_str());
  DrawDatasetInfo(action);
  ImGui::Separator();
}

void DrawDownloads(const fs::path& datasets, bool busy)
{
  auto& downloads = state.downloads;
  auto* active = downloads.Active();
  const auto focus = std::exchange(state.reveal_download, {});
  if (active) {
    ImGui::PushID(active->item.row.source.c_str());
    DrawDownloadHeading(active->item);
    if (active->item.row.source == focus) ImGui::SetScrollHereY(0.f);
    DrawDatasetTransfer(*active);
    ImGui::PopID();
  }
  const auto waiting = downloads.Waiting();
  const auto finished = downloads.Items().size() - waiting - (active ? 1 : 0);
  if (downloads.Paused()) {
    ImGui::SeparatorText("Unfinished downloads");
    ImGui::BeginDisabled(busy);
    if (PrimaryAction(waiting == 1 ? "Resume" : "Resume all")) downloads.Resume();
    ImGui::EndDisabled();
    ImGui::SetItemTooltip("Recheck local files and continue in the background. Partial files may restart.");
    ImGui::Spacing();
  } else if (waiting) ImGui::SeparatorText("Up next");
  std::size_t position = 0;
  for (const auto& job : downloads.Items()) {
    if (job.phase != DownloadPhase::Queued) continue;
    const auto& row = job.item.row;
    ImGui::PushID(row.source.c_str());
    ImGui::TextWrapped("%zu.  %s · %s", ++position, row.dataset.c_str(), row.title.c_str());
    if (row.source == focus) ImGui::SetScrollHereY(.35f);
    const auto size = row.example ? row.lengths.at(job.item.length)->TotalBytes() : row.download_bytes;
    if (size) {
      ImGui::TextDisabled("%s", FormatDataSize(size).c_str());
      ImGui::SameLine();
    }
    const bool remove = ImGui::SmallButton("Remove");
    bool promote = false;
    if (position > 1) {
      ImGui::SameLine();
      promote = ImGui::SmallButton("Move to next");
    }
    DrawDatasetInfo(job.item);
    ImGui::PopID();
    if (remove) { downloads.Remove(row.source); return; }
    if (promote) { downloads.MoveNext(row.source); return; }
  }
  if (finished > 1 || (finished && (active || waiting))) ImGui::SeparatorText("Finished");
  for (auto it = downloads.Items().rbegin(); it != downloads.Items().rend(); ++it) {
    if (it->Pending()) continue;
    const auto& row = it->item.row;
    ImGui::PushID(row.source.c_str());
    DrawDownloadHeading(it->item);
    if (row.source == focus) ImGui::SetScrollHereY(.35f);
    const bool ready = it->phase == DownloadPhase::Ready;
    ImGui::TextUnformatted(ready ? "Ready to open" : it->phase == DownloadPhase::Cancelled ?
                           "Download cancelled" : "Download failed");
    if (!it->error.empty()) ImGui::TextWrapped("%s", it->error.c_str());
    auto* job = downloads.Find(row.source);
    if (!ready && downloads.Items().size() == 1) DrawDatasetOptions(job->item);
    ImGui::BeginDisabled(busy);
    const bool confirm = PrimaryAction(ready ? "Open" : "Retry");
    ImGui::EndDisabled();
    ImGui::SameLine();
    const bool dismiss = ImGui::Button("Dismiss");
    ImGui::PopID();
    if (confirm && !ready) { downloads.Retry(row.source); return; }
    if (confirm) {
      try { OpenImportedScene(it->manifest, datasets); }
      catch (const std::exception& problem) { job->Fail(problem.what()); return; }
    }
    if (confirm || dismiss) {
      downloads.Remove(row.source);
      if (confirm || downloads.Items().empty()) ImGui::CloseCurrentPopup();
      return;
    }
    ImGui::Spacing();
  }
  if (finished > 1 && ImGui::SmallButton("Clear finished")) {
    downloads.ClearFinished();
    if (downloads.Items().empty()) ImGui::CloseCurrentPopup();
  }
}

void UseParkingScene()
{
  state.playing = false;
  StopLiveInference();
  state.run_diff.clip.reset();
  state.parking_scene = true;
  state.parking_analysis = false;
  state.sidebar_hidden = false;
  state.tab = Tab::Scene;
}

void DrawDatasetPopup(const fs::path& datasets, bool request, bool busy)
{
  constexpr auto popup = "##DatasetAction";
  if (!state.dataset_action && state.downloads.Items().empty()) return;
  if (request) ImGui::OpenPopup(popup);
  const auto* viewport = ImGui::GetMainViewport();
  const float width = std::min(viewport->WorkSize.x * .90f, 26.f * ImGui::GetFontSize());
  ImGui::SetNextWindowPos(viewport->GetWorkCenter(), ImGuiCond_Always, {.5f, .5f});
  ImGui::SetNextWindowSizeConstraints({width, 0.f}, {width, viewport->WorkSize.y * .9f});
  if (!ImGui::BeginPopup(popup)) {
    state.dataset_action.reset();
    return;
  }
  struct EndPopup { ~EndPopup() { ImGui::EndPopup(); } } end;
  if (!state.dataset_action) {
    DrawDownloads(datasets, busy);
    return;
  }
  auto& action = *state.dataset_action;
  const auto& row = action.row;
  if (row.parking) {
    const auto& recording = ParkingInfo(*row.parking);
    ImGui::Text("ParkRecon3D · %s", recording.title);
    ImGui::TextDisabled("Parking BEV · Wheel speed · IMU");
    ImGui::Text("%zu frames · ~%.0f s", recording.frames, recording.seconds);
    ImGui::TextWrapped("Both lengths may download up to %s of recording data, plus model files on first use.",
                       FormatDataSize(recording.download_bytes).c_str());
    ImGui::Separator();
    if (surround::DrawParkingDatasetPreparation(datasets.parent_path(), *row.parking, busy)) {
      UseParkingScene();
      ImGui::CloseCurrentPopup();
      state.dataset_action.reset();
      return;
    }
    if (ImGui::Button("Close")) {
      ImGui::CloseCurrentPopup();
      state.dataset_action.reset();
    }
    return;
  }
  ImGui::PushID(row.local ? action.local->scene.c_str() : row.source.c_str());
  DrawDownloadHeading(action, true);
  DrawDatasetPreview(action, datasets);
  DrawDatasetOptions(action);
  ImGui::Spacing();
  const bool queueing = Transferring() || state.downloads.Waiting();
  ImGui::BeginDisabled(busy || (queueing && row.cached));
  const bool confirm = PrimaryAction(row.Available() ? "Open" : queueing ? "Add to queue" : "Download");
  ImGui::EndDisabled();
  ImGui::SameLine();
  const bool cancel = ImGui::Button("Cancel");
  ImGui::PopID();
  if (!confirm && !cancel) return;
  if (confirm && action.local) {
    const auto& scene = *action.local;
    if (state.base_scene && state.base_scene->recording->manifest == scene.recording->manifest &&
        state.base_scene->scene == scene.scene) {
      state.parking_scene = false;
      state.tab = Tab::Scene;
    }
    else UseScene(scene, datasets);
    for (const auto& job : state.downloads.Items()) {
      if (job.phase == DownloadPhase::Ready && job.manifest == scene.recording->manifest) {
        state.downloads.Remove(job.item.row.source);
        break;
      }
    }
  } else if (confirm) {
    state.downloads.Add(std::move(action));
    state.dataset_action.reset();
    if (queueing) ImGui::CloseCurrentPopup();
    return;
  }
  ImGui::CloseCurrentPopup();
  state.dataset_action.reset();
}

void DrawCatalog(const fs::path& datasets, const std::shared_ptr<const PreparedSession>& active)
{
  if (state.recording_tool != RecordingTool::Library) {
    const auto tool = state.recording_tool;
    if (ImGui::SmallButton("Back to datasets")) state.recording_tool = RecordingTool::Library;
    ImGui::SameLine();
    ImGui::TextUnformatted(tool == RecordingTool::ParkingImport ? "Import parking BEV" :
                          tool == RecordingTool::Training ? "Train LiDAR detector" : "Perception benchmark");
    ImGui::Separator();
    const float scale = ImGui::GetFontSize() / 16.f;
    if (tool == RecordingTool::ParkingImport) {
      if (surround::DrawLocalParkingImport(datasets.parent_path())) {
        state.recording_tool = RecordingTool::Library;
        UseParkingScene();
      }
    } else if (tool == RecordingTool::Training) {
      const auto& sample = state.sensors.Sample();
      state.training->DrawInline(true, scale, sample ? sample->root : fs::path{},
                                state.sensors.SampleAnnotations().get(), false);
    }
    else state.benchmark->DrawInline(scale);
    return;
  }
  if (state.lidar_library.ChoosingBag()) {
    state.lidar_library.Draw();
    return;
  }
  if (state.video_review) {
    if (ImGui::Button("Back to datasets")) state.video_review = false;
    if (state.video_review) {
      ImGui::Spacing();
      DrawDashcam(datasets.parent_path());
    }
    return;
  }
  if (state.scan.valid() && !state.catalog_ready) {
    ImGui::TextDisabled("Loading datasets…");
    return;
  }

  auto& rows = state.catalog.entries;
  for (auto& row : rows) if (row.parking)
    row.cached = surround::InspectParkingDataset(datasets.parent_path(), *row.parking).frames > 0;
  std::array<int, 5> counts{};
  for (const auto& row : rows) if (Matches(row)) {
    ++counts[0];
    ++counts[static_cast<int>(row.sensors)];
  }
  for (const auto group : {SensorGroup::All, SensorGroup::CameraLidar, SensorGroup::CameraOnly, SensorGroup::LidarOnly}) {
    const std::string label = std::string(SensorLabel(group)) + "  " + std::to_string(counts[static_cast<int>(group)]) +
                              "###" + SensorLabel(group);
    if (group != SensorGroup::All) SameLineIfFits(label.c_str());
    const bool selected = state.sensor_filter == group;
    if (selected) ImGui::PushStyleColor(ImGuiCol_Button, ImGui::GetStyleColorVec4(ImGuiCol_HeaderActive));
    if (ImGui::Button(label.c_str())) {
      state.sensor_filter = group;
      if (group != SensorGroup::LidarOnly) state.motion_only = false;
    }
    if (selected) ImGui::PopStyleColor();
  }
  SameLineIfFits("On disk    ");
  ImGui::Checkbox("On disk", &state.local_only);
  if (state.sensor_filter == SensorGroup::LidarOnly || state.motion_only) {
    SameLineIfFits("With IMU    ");
    ImGui::Checkbox("With IMU", &state.motion_only);
  }

  const bool transferring = Transferring();
  bool show_action = std::exchange(state.show_transfer, false);
  const float action_width = ImGui::CalcTextSize("Import…").x + ImGui::CalcTextSize("Refresh").x +
                             4.f * ImGui::GetStyle().FramePadding.x + ImGui::GetStyle().ItemSpacing.x;
  const float right = ImGui::GetWindowContentRegionMax().x - action_width;
  if (right > ImGui::GetItemRectMax().x - ImGui::GetWindowPos().x + ImGui::GetStyle().ItemSpacing.x)
    ImGui::SameLine(right);
  ImGui::BeginDisabled(state.replay.Running() || state.evaluator.Running() || state.picker.Active() || SettingUpModel());
  ImGui::BeginDisabled(state.acquisition.Running() || transferring);
  DrawAddRecording(datasets);
  ImGui::EndDisabled();
  SameLineIfFits("Refresh");
  ImGui::BeginDisabled(state.scan.valid() || transferring);
  if (ImGui::Button("Refresh")) Refresh(datasets, active);
  ImGui::EndDisabled();
  DrawLocalImport();
  ImGui::EndDisabled();

  ImGui::SetNextItemWidth(std::clamp(ImGui::GetContentRegionAvail().x, 100.f, 270.f));
  if (std::exchange(state.focus_search, false)) ImGui::SetKeyboardFocusHere();
  if (ImGui::InputTextWithHint("##FilterRecordings", "Search dataset, scene or sensor", state.filter.InputBuf,
                               sizeof(state.filter.InputBuf))) state.filter.Build();
  const bool submit = (ImGui::IsItemActive() || ImGui::IsItemDeactivated()) && state.filter.IsActive() &&
                      (ImGui::IsKeyPressed(ImGuiKey_Enter, false) || ImGui::IsKeyPressed(ImGuiKey_KeypadEnter, false));
  SameLineIfFits("All datasets           ");
  FilterCombo("##DatasetFilter", "All datasets", state.dataset_filter, true);
  const auto extra = int(!state.split_filter.empty()) + int(state.capability != DataFilter::All) + int(!state.class_filter.empty());
  const auto filters_label = extra ? "Filters (" + std::to_string(extra) + ")###ExtraFilters" : "Filters###ExtraFilters";
  SameLineIfFits(filters_label.c_str());
  if (ImGui::Button(filters_label.c_str())) ImGui::OpenPopup("##RecordingFilters");
  if (ImGui::BeginPopup("##RecordingFilters")) {
    FilterCombo("##SplitFilter", "All splits", state.split_filter, false);
    constexpr const char* filters[]{"All capabilities", "Official 3D labels", "Ego poses"};
    ImGui::SetNextItemWidth(168.f);
    if (ImGui::BeginCombo("##Capability", filters[static_cast<int>(state.capability)])) {
      for (int i = 0; i < static_cast<int>(std::size(filters)); ++i)
        if (ImGui::Selectable(filters[i], static_cast<int>(state.capability) == i)) state.capability = static_cast<DataFilter>(i);
      ImGui::EndCombo();
    }
    ImGui::SetNextItemWidth(142.f);
    if (ImGui::BeginCombo("##ObjectClassFilter", state.class_filter.empty() ? "All classes" : state.class_filter.c_str())) {
      if (ImGui::Selectable("All classes", state.class_filter.empty())) state.class_filter.clear();
      for (const auto* name : {"car", "truck", "bus", "bicycle", "pedestrian"})
        if (ImGui::Selectable(name, state.class_filter == name)) state.class_filter = name;
      ImGui::EndCombo();
    }
    ImGui::SetItemTooltip("Filter by objects present in official reference labels.");
    ImGui::EndPopup();
  }
  if (state.filter.IsActive() || !state.dataset_filter.empty() || extra || state.local_only || state.motion_only ||
      state.sensor_filter != SensorGroup::All) {
    SameLineIfFits("Clear filters");
    if (ImGui::SmallButton("Clear filters")) ClearDatasetFilters();
  }
  if (!state.catalog.problems.empty() && ImGui::TreeNode("Recording messages")) {
    for (const auto& problem : state.catalog.problems) ImGui::TextWrapped("%s", problem.c_str());
    ImGui::TreePop();
  }
  const bool wide = ImGui::GetContentRegionAvail().x >= 850.f;
  // Already indexed scenes can be opened without using the import worker.
  const bool importing = state.opening_recording.valid() || state.acquisition.Running() || state.lidar_library.Pending();
  const bool busy = state.replay.Running() || state.evaluator.Running() || SettingUpModel() ||
                    state.picker.Active() || (importing && !transferring);
  const auto visible = [](const DrivingDatasetEntry& row) {
    return (state.sensor_filter == SensorGroup::All || row.sensors == state.sensor_filter) && Matches(row);
  };
  const auto padding = ImGui::GetStyle().CellPadding;
  ImGui::PushStyleVar(ImGuiStyleVar_CellPadding, ImVec2(padding.x, std::max(padding.y, ImGui::GetFontSize() * .4f)));
  const auto flags = ImGuiTableFlags_RowBg | ImGuiTableFlags_ScrollY | ImGuiTableFlags_BordersInnerH |
                     ImGuiTableFlags_Resizable | ImGuiTableFlags_SizingStretchProp;
  if (!ImGui::BeginTable("##Datasets", wide ? 8 : 4, flags)) {
    ImGui::PopStyleVar();
    return;
  }
  ImGui::TableSetupScrollFreeze(0, 1);
  const auto column = [](const char* name, float weight) {
    ImGui::TableSetupColumn(name, ImGuiTableColumnFlags_WidthStretch, weight);
  };
  column("Dataset", 1.55f);
  column("Scene", 2.22f);
  column("Sensors", 1.48f);
  if (wide) {
    column("Frames", .65f);
    column("Duration", .78f);
    column("Size", .85f);
    column("3D labels", .9f);
  }
  column("Status", .95f);
  ImGui::TableHeadersRow();
  const DrivingDatasetEntry* selected = nullptr;
  const DrivingDatasetEntry* first_download = nullptr;
  bool parking_options = false;
  bool any = false;
  for (const auto& row : rows) {
    if (!visible(row)) continue;
    any = true;
    const auto* scene = row.local ? &state.catalog.scenes[*row.local] : nullptr;
    const bool current = scene && !state.parking_scene && state.base_scene &&
                         scene->recording->manifest == state.base_scene->recording->manifest &&
                         scene->scene == state.base_scene->scene;
    const bool ready = row.Available() && (!scene || scene->Playable());
    const auto parking = row.parking ? surround::InspectParkingDataset(datasets.parent_path(), *row.parking)
                                     : surround::ParkingDatasetStatus{};
    ImGui::PushID(&row);
    ImGui::TableNextRow();
    ImGui::TableNextColumn();
    const auto* transfer = row.local ? nullptr : state.downloads.Find(row.source);
    const bool active_transfer = transfer && transfer->Active();
    const bool blocked = busy || (scene ? !ready : !row.parking && transferring && row.cached);

    ImGui::BeginDisabled(blocked && !active_transfer && !parking.preparing);
    if (ImGui::Selectable(row.dataset.c_str(), current || active_transfer || parking.preparing,
                          ImGuiSelectableFlags_SpanAllColumns)) {
      selected = &row;
    }
    if (submit && !blocked && !selected) {
      if (ready) selected = &row;
      else if (!scene && !first_download) first_download = &row;
    }
    ImGui::EndDisabled();
    if (ImGui::BeginItemTooltip()) {
      ImGui::Text("%s · %s", row.dataset.c_str(), row.title.c_str());
      if (scene) {
        ImGui::Text("%zu frames · %zu images · %zu scans", scene->frames.size(), scene->images, scene->scans);
        if (scene->images && scene->scans)
          ImGui::Text("%zu paired · %zu synchronized", scene->paired_frames, scene->synchronized_frames);
        if (scene->ego_poses) ImGui::Text("%zu ego poses", scene->ego_poses);
        for (const auto& [category, frames] : scene->class_frames) ImGui::Text("%s · %zu labeled frames", category.c_str(), frames);
        ImGui::TextWrapped("%s", scene->recording->manifest.u8string().c_str());
      } else if (row.parking) {
        ImGui::TextUnformatted("Top-down parking video with wheel speed and IMU");
        if (parking.preview) ImGui::TextUnformatted("Right-click for the full recording.");
      } else if (row.example) ImGui::TextUnformatted(row.example->sensor);
      ImGui::EndTooltip();
    }
    if (scene && ImGui::BeginPopupContextItem("##RecordingActions")) {
      if (ImGui::MenuItem("Copy path")) ImGui::SetClipboardText(scene->recording->manifest.u8string().c_str());
      if (IsRegisteredDrivingRecording(datasets, scene->recording->manifest) && ImGui::MenuItem("Remove from datasets")) {
        UnregisterDrivingRecording(datasets, scene->recording->manifest);
        Refresh(datasets, active);
      }
      ImGui::EndPopup();
    }
    if (row.parking && parking.preview && ImGui::BeginPopupContextItem("##ParkingOptions")) {
      if (ImGui::MenuItem("Recording options…")) {
        selected = &row;
        parking_options = true;
      }
      ImGui::EndPopup();
    }
    ImGui::TableNextColumn(); ImGui::TextUnformatted(row.title.c_str());
    ImGui::TableNextColumn();
    if (row.parking) ImGui::TextUnformatted("BEV + IMU");
    else if (row.example) ImGui::Text("%s%s", row.example->sensor, row.imu ? " + IMU" : "");
    else ImGui::Text("%s%s", SensorLabel(row.sensors), row.imu ? " + IMU" : "");
    if (wide) {
      ImGui::TableNextColumn();
      if (scene) ImGui::Text("%zu", scene->frames.size());
      else if (row.parking) ImGui::Text("%zu", parking.frames ? parking.frames : ParkingInfo(*row.parking).frames);
      else if (row.lengths.size() > 1)
        ImGui::Text("%zu–%zu", ExampleFrames(*row.example), ExampleFrames(*row.lengths.back()));
      else if (row.example && ExampleFrames(*row.example)) ImGui::Text("%zu", ExampleFrames(*row.example));
      else ImGui::TextDisabled("—");
      ImGui::TableNextColumn();
      if (scene) DrawRecordingDuration(*scene);
      else if (row.parking) {
        if (parking.frames) ImGui::Text("%.1f s", parking.seconds);
        else ImGui::Text("~%.0f s", ParkingInfo(*row.parking).seconds);
      }
      else if (row.example && row.example->frame_rate > 0. && ExampleFrames(*row.example) &&
               row.example->kind != lidar_viewer::ExampleKind::Quick) {
        const auto seconds = [](const auto& clip) { return double(ExampleFrames(clip)) / clip.frame_rate; };
        if (row.lengths.size() > 1) ImGui::Text("~%.0f–%.0f s", seconds(*row.example), seconds(*row.lengths.back()));
        else ImGui::Text("~%.1f s", seconds(*row.example));
      }
      else ImGui::TextDisabled("—");
      ImGui::TableNextColumn();
      if (scene) DrawRecordingSize(*scene);
      else if (row.download_bytes && !ready) {
        ImGui::TextDisabled("%s%s", FormatDataSize(row.download_bytes).c_str(), row.lengths.size() > 1 ? "+" : "");
        ImGui::SetItemTooltip("Estimated download size");
      } else ImGui::TextDisabled("—");
      ImGui::TableNextColumn();
      if (scene && scene->official_labels) ImGui::Text("%zu official", scene->official_labels);
      else if (scene && scene->local_labels) ImGui::Text("%zu local", scene->local_labels);
      else ImGui::TextDisabled("—");
    }
    ImGui::TableNextColumn();
    if (active_transfer) {
      const auto& progress = transfer->progress;
      const auto bytes = progress.unit == "bytes" && progress.done ? progress.done : progress.received;
      const auto label = progress.HasProgress() ? DownloadStatus(*transfer) : bytes ? FormatDataSize(bytes) : "…";
      ImGui::ProgressBar(DownloadBar(progress), {-1.f, ImGui::GetTextLineHeight()}, label.c_str());
      if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s  %s", progress.stage.c_str(), DatasetProgressText(progress).c_str());
    } else if (transfer) ImGui::TextUnformatted(DownloadStatus(*transfer).c_str());
    else if (parking.preparing) ImGui::TextUnformatted("Preparing…");
    else if (ready) ImGui::TextColored(ImGui::GetStyleColorVec4(ImGuiCol_CheckMark), "%s",
                                      current ? "In Scene" : parking.preview ? "Preview ready" : "On disk");
    else if (row.parking) ImGui::TextDisabled("Prepare");
    else ImGui::TextDisabled("%s", scene ? "Missing" : transferring ? "Add to queue" : "Download");
    ImGui::PopID();
  }
  if (!any) {
    ImGui::TableNextRow();
    ImGui::TableNextColumn();
    ImGui::TextDisabled("No matches");
  }
  ImGui::EndTable();
  ImGui::PopStyleVar();
  if (!selected) selected = first_download;
  if (selected && selected->parking && !parking_options && !busy &&
      !surround::InspectParkingDataset(datasets.parent_path(), *selected->parking).preparing &&
      surround::OpenParkingDataset(*selected->parking)) {
    UseParkingScene();
    return;
  }
  if (selected && !selected->parking && !selected->local && state.downloads.Find(selected->source)) {
    state.reveal_download = selected->source;
    show_action = true;
  } else if (selected) {
    auto& action = state.dataset_action.emplace();
    action.row = *selected;
    if (selected->local) action.local = state.catalog.scenes[*selected->local];
    show_action = true;
  }
  DrawDatasetPopup(datasets, show_action, busy);
}

bool CanAnalyzePerception(const DrivingSceneData& scene)
{
  return HasLidarPerceptionInput(scene) &&
         (PipelineFor(state.model).camera == CameraDetector::Off || scene.synchronized_frames > 0) &&
         SupportsDrivingModel(scene, state.model);
}

bool CanRunLiveInference(const DrivingSceneData& scene)
{
  return CanAnalyzePerception(scene) && !OfflineOnly(state.model);
}

bool InspectingSavedAnalysis()
{
  return state.panels.AllowReviewLayers(state.playing) && (state.replay.Count() || state.comparison_model);
}

void EndSceneChecks()
{
  state.run_diff.clip.reset();
  if (state.panels.Checking() && !state.live_result) state.selected.clear();
  state.panels.EndChecks();
  ClearDetectionCase();
  state.show_reference = state.show_sample_points = state.show_sample_boxes = false;
  state.sensors.FocusReference();
  state.sensors.FocusPedestrianLabelGap();
}

void StartPerception()
{
  if (!state.scene || state.replay.Running() || state.evaluator.Running() || SettingUpModel() ||
      !CanAnalyzePerception(*state.scene)) return;
  state.playing = false;
  state.pin.reset();
  StopLiveInference();
  if (!ModelInstalled(state.model)) { SetUpModel(state.model, ModelSetupGoal::Analyze); return; }
  state.replay.Start(*state.scene);
  state.result.reset();
  state.selected.clear();
  state.error.clear();
}

double PlaybackInterval(std::size_t position)
{
  const auto& prior = FrameAt(position);
  const auto& next = FrameAt(position + 1);
  const auto duration = prior.timestamp_ns && next.timestamp_ns && prior.timestamp_domain == next.timestamp_domain
    ? std::clamp((double(*next.timestamp_ns) - double(*prior.timestamp_ns)) * 1.e-9, 1. / 60., 2.)
    : .10;
  return duration / state.rate;
}

void TogglePlayback(bool can_analyze)
{
  state.pin.reset();
  state.infer_once = false;
  if (state.run_diff.clip) { state.run_diff.clip.reset(); return; }
  if (state.playing) { state.playing = false; return; }
  const auto frames = state.scene->frames.size();
  if (frames == 1 && !can_analyze) return;
  // A single-frame run starts fresh even when the cursor cannot move.
  if ((frames == 1 && state.live_result) || (state.live_active && !state.analyze_on_play)) StopLiveInference();
  if (frames > 1 && state.cursor + 1 == frames) SetPosition(0);
  if (state.live_active && !state.live.Running() && !state.live.HasFrame(state.scene->frames.at(state.cursor)))
    StopLiveInference();
  EndSceneChecks();
  state.sensors.ShowScans();
  state.selected.clear();
  state.playing = true;
  state.next_frame_time = ImGui::GetTime() + (frames > 1 ? PlaybackInterval(state.cursor) : 0.);
  if (frames > 1 && !(can_analyze && state.analyze_on_play)) state.sensors.Prefetch(FrameAt(state.cursor + 1));
}

void ReadSavedAnalysisResults()
{
  const auto index = state.scene->frames[state.cursor];
  if (!state.result && state.replay.Count() && state.replay.HasFrame(index)) state.result = state.replay.Frame(FrameAt(state.cursor), index);
  if (state.comparison_model && !state.comparison_result)
    state.comparison_result = state.comparison_replay.Frame(FrameAt(state.cursor), index);
}

const DifferenceInterval* SelectedDifference()
{
  const auto& diff = state.run_diff;
  if (!diff.selected || !diff.results || !state.comparison_model || state.live_active ||
      !state.panels.AllowReviewLayers(state.playing) || state.check_tab != CheckTab::Compare ||
      state.selected_incident || state.sweep_baseline) return nullptr;
  return &diff.Intervals().at(*diff.selected);
}

void FocusDifference(const DifferenceInterval& item, bool reset_view)
{
  const bool inside = item.first <= state.cursor && state.cursor <= item.last;
  state.selected = inside && item.only_a ? item.track : "";
  state.sensors.FocusDetectionCase({state.selected, {}, inside && !item.only_a ? item.track : ""}, reset_view);
}

// Saved A/B playback stays in Compare. It never advances the live worker or
// changes the user's inference-on-play setting.
void UpdateDifferenceClip(const DifferenceInterval& item)
{
  if (state.sensors.Loading()) return;
  ReadSavedAnalysisResults();
  if (!state.result || !state.comparison_result) {
    state.run_diff.clip.reset();
    state.error = "Missing A/B result at frame " + std::to_string(state.cursor + 1);
    return;
  }
  auto& clip = *state.run_diff.clip;
  const auto next = clip.Next(state.cursor);
  state.sensors.Prefetch(FrameAt(next));
  // Hold the final frame for one scan period, not the time jump back to the start.
  const auto period = PlaybackInterval(state.cursor == clip.last ? clip.last - 1 : state.cursor);
  if (!clip.Due(ImGui::GetTime(), period)) return;
  SetPosition(next, {}, true);
  FocusDifference(item, false);
}

void UpdatePlayback(const fs::path& datasets)
{
  if (!state.scene) return;
  state.sensors.Poll();
  if (state.run_diff.clip) {
    if (const auto* item = SelectedDifference()) return UpdateDifferenceClip(*item);
    state.run_diff.clip.reset();
  }
  if (!state.playing) return;
  if (state.sensors.Loading()) return;
  const bool live = (state.analyze_on_play || state.infer_once) && CanRunLiveInference(*state.scene);
  if (live) {
    if (!state.live_active) {
      if (state.live.Running() || SettingUpModel()) return;
      if (!ModelInstalled(state.model)) { SetUpModel(state.model, ModelSetupGoal::Live); return; }
      state.live.StartLive(*state.scene, datasets.parent_path() / "live-perception", state.model, state.cursor,
                           state.road.Korean(), state.access_lane);
      state.live_scene_manifest = state.scene->recording->manifest;
      state.live_scene_id = state.scene->scene;
      state.live_active = true;
      state.error.clear();
    }
    if (!state.live.HasFrame(state.scene->frames.at(state.cursor))) {
      if (!state.live.Running()) {
        state.infer_once = false;
        state.playing = false;
        state.error = state.live.Status();
      }
      return;
    }
    if (!state.live_result) return;
    if (state.infer_once) {
      if (state.pin) state.pin->Compare(*state.live_result);
      state.infer_once = false;
      state.playing = false;
      return;
    }
  }
  const auto next = state.cursor + 1;
  if (next >= state.scene->frames.size()) {
    state.playing = false;
    return;
  }
  if (!live) state.sensors.Prefetch(FrameAt(next));
  const auto now = ImGui::GetTime();
  if (now < state.next_frame_time) return;
  if (!state.sensors.PrepareLidarPlaybackFrame(FrameAt(state.cursor), state.scene->frames.at(state.cursor),
                                               PlaybackInterval(state.cursor))) return;
  if (live) {
    // A tick admits exactly one new sensor frame. Keep the last complete
    // view intact until this tick's detections are ready to display with it.
    if (!state.processing_frame) {
      state.live.AllowFrame(next);
      state.processing_frame = next;
      state.sensors.Prefetch(FrameAt(next));
    }
    const auto index = state.scene->frames.at(next);
    if (!state.live.HasFrame(index)) {
      if (!state.live.Running()) {
        state.playing = false;
        state.processing_frame.reset();
        state.error = state.live.Status();
      }
      return;
    }
    auto result = state.live.Frame(FrameAt(next), index);
    if (!result) return;
    state.processing_frame.reset();
    SetPosition(next, {}, true);
    state.live_result = std::move(result);
  } else SetPosition(next, {}, true);
  if (next + 1 < state.scene->frames.size()) {
    state.next_frame_time = std::max(state.next_frame_time + PlaybackInterval(next), now);
    if (!live) state.sensors.Prefetch(FrameAt(next + 1));
  }
}

void RefreshModels(const fs::path& datasets);

void SelectComparisonModel(const fs::path& datasets, std::optional<DrivingCameraModel> model, const fs::path& path = {})
{
  if (state.run_diff.selected) {
    state.selected.clear();
    state.sensors.ClearDetectionFocus();
  }
  state.run_diff.Clear();
  state.comparison_model.reset();
  state.comparison_result.reset();
  if (!model || *model == state.model) return;
  state.comparison_replay.Select(*state.scene, datasets.parent_path() / "driving-perception", *model, path);
  if (state.comparison_replay.Complete()) state.comparison_model = model;
}

void PollPedestrianProposal()
{
  state.pedestrian_proposer.Poll();
  if (!state.proposal_job || state.pedestrian_proposer.Running()) return;
  const auto job = std::exchange(state.proposal_job, {});
  auto& review = state.pedestrian_labels;
  if (!state.scene || job->run != state.replay.Directory() || review.selected != job->index ||
      review.run != job->run) return;
  if (state.pedestrian_proposer.ExitCode().value_or(1) != 0) {
    review.proposal_status = state.pedestrian_proposer.LogTail(1024);
    if (review.proposal_status.empty()) review.proposal_status = "Could not create a 3D proposal.";
    return;
  }
  try {
    review.proposal = ReadDrivingPedestrianProposal(job->result, *state.scene, state.model, job->index,
                                                   review.candidates.at(job->index));
    if (review.proposal) {
      state.sensors.ShowPedestrianProposal(review.proposal->box);
      if (job->clip) review.clip = ReadDrivingPedestrianClip(job->result, job->run, *state.scene, state.model,
                                                           job->index, review.candidates);
    } else review.proposal_status = "Insufficient LiDAR support for a 3D proposal.";
  } catch (const std::exception& problem) { review.proposal_status = problem.what(); }
}

void StartPedestrianProposal(PedestrianLabelGapReview& review, const DrivingPedestrianLabelGap& candidate,
                             const fs::path& datasets, bool clip)
{
  const auto index = *review.selected;
  const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
  const auto output = review.run / "pedestrian-proposals" /
      (std::to_string(stamp) + "-" + std::to_string(lidar_viewer::ProcessId()));
  try {
    fs::create_directories(output);
    review.proposal_status.clear();
    review.clip.reset();
    if (!clip) {
      state.sensors.FocusPedestrianLabelGap(&candidate);
      review.proposal.reset();
    }
    std::vector<std::string> command{PythonExecutable().u8string(), "-u",
        (ToolsDirectory() / "pedestrian_label_recovery.py").u8string(), state.scene->recording->manifest.u8string(),
        "--run", review.run.u8string(), "--candidate", std::to_string(index), "--output", output.u8string(),
        "--sweep-manifest", state.base_scene->recording->manifest.u8string()};
    if (clip) command.insert(command.end(), {"--clip", "--appearance-model",
        (datasets.parent_path() / "surround-tracking" / "osnet_x0_25_msmt17.onnx").u8string()});
    state.pedestrian_proposer.StartCommand(command, output / "run.log");
    state.proposal_job = PedestrianProposalJob{review.run, output / "proposal.json", index, clip};
  } catch (const std::exception& problem) { review.proposal_status = problem.what(); }
}

void DrawPedestrianProposalActions(PedestrianLabelGapReview& review, const fs::path& datasets)
{
  if (!review.selected || !state.base_scene || FrameAt(state.cursor).dataset != "nuscenes") return;
  const auto& candidate = review.candidates.at(*review.selected);
  if (state.cursor != candidate.position || state.sensors.Channel() != candidate.camera) return;
  ImGui::BeginDisabled(state.pedestrian_proposer.Running());
  const bool fitting = state.pedestrian_proposer.Running() && state.proposal_job && !state.proposal_job->clip;
  if (ImGui::SmallButton(fitting ? "Fitting 3D proposal…" : "Create 3D proposal"))
    StartPedestrianProposal(review, candidate, datasets, false);
  ImGui::SetItemTooltip("Fit a draft box using this camera region and up to three preceding LiDAR sweeps.");
  ImGui::EndDisabled();
  if (!review.proposal_status.empty()) ImGui::TextWrapped("%s", review.proposal_status.c_str());
  if (!review.proposal) return;
  const auto& proposal = *review.proposal;
  SameLineIfFits("Build track clip");
  ImGui::BeginDisabled(state.pedestrian_proposer.Running());
  if (ImGui::SmallButton(state.pedestrian_proposer.Running() && !fitting ? "Linking captures…" : "Build track clip"))
    StartPedestrianProposal(review, candidate, datasets, true);
  ImGui::SetItemTooltip("Follow the selected pedestrian through calibrated captures about one second in each direction.");
  ImGui::EndDisabled();
  const auto* review_button = review.clip ? "Review clip" : "Review proposal";
  SameLineIfFits(review_button);
  ImGui::BeginDisabled(state.labels.valid() || TrackReviewBusy() || state.pedestrian_proposer.Running());
  if (ImGui::SmallButton(review_button)) {
    state.playing = false;
    state.labels = std::async(std::launch::async, [run = review.run, source = *state.scene, model = state.model,
                                                  candidate, proposal, clip = review.clip] {
      const auto frame = source.frames.at(candidate.position);
      const auto tracklets = PrepareDrivingLabelCandidates(run, source, true);
      const auto draft = clip ? PrepareDrivingPedestrianClip(tracklets, *source.recording, model, proposal.box.id, *clip) :
          PrepareDrivingPedestrianDraft(tracklets, source.recording->frames.at(frame), model, candidate, proposal);
      return SceneTrackLabels::Load(source.recording, tracklets, proposal.box.id,
          TrackDraftFocus{draft, proposal.box.id, clip ? std::optional{clip->focus} : std::nullopt});
    });
  }
  ImGui::EndDisabled();
  const auto* method = proposal.mode == "subject_aligned" ? "Pedestrian motion aligned" :
                       proposal.mode == "single_scan" ? "Single scan" : "Ego motion aligned";
  ImGui::TextDisabled("%s  ·  %zu scans  ·  %zu returns  ·  IoU %.2f",
                      method, proposal.sweeps, proposal.returns, proposal.reprojection_iou);
  if (proposal.mode == "subject_aligned" && proposal.speed) {
    SameLineIfFits("Motion 0.00 m/s");
    ImGui::TextDisabled("Motion %.2f m/s", *proposal.speed);
  }
  if (review.clip) {
    const auto& clip = review.clip->focus;
    ImGui::TextDisabled("Clip · %zu proposed · %zu detected · %zu flagged", clip.proposed_frames.size(),
                        clip.measured_frames.size(), clip.flags.size());
  }
}

void DrawPedestrianLabelGaps(const fs::path& datasets)
{
  auto& review = state.pedestrian_labels;
  const auto& run = state.replay.Directory();
  std::error_code status;
  if (!state.replay.Complete() || !fs::is_regular_file(run / kPedestrianLabelGaps, status)) return;
  if (!ImGui::CollapsingHeader("Missing 3D pedestrians")) {
    if (review.selected) {
      state.sensors.FocusPedestrianLabelGap();
      review.selected.reset();
    }
    return;
  }
  const bool loading = review.reading.valid() && review.reading.wait_for(std::chrono::seconds(0)) != std::future_status::ready;
  if (loading) {
    ImGui::TextDisabled("Loading camera detections…");
    return;
  }
  if (review.run != run) {
    review = {};
    review.run = run;
    review.reading = std::async(std::launch::async, ReadDrivingPedestrianLabelGaps, run, *state.scene);
    ImGui::TextDisabled("Loading camera detections…");
    return;
  }
  if (review.reading.valid()) {
    try { review.candidates = review.reading.get(); }
    catch (const std::exception& problem) { review.error = problem.what(); }
  }
  if (!review.error.empty()) {
    ImGui::TextWrapped("%s", review.error.c_str());
    return;
  }
  if (review.candidates.empty()) {
    ImGui::TextDisabled("All camera pedestrian detections matched a measured 3D box.");
    return;
  }
  const auto open = [&](std::size_t index, bool scroll) {
    const auto& candidate = review.candidates.at(index);
    state.playing = false;
    state.selected.clear();
    SetPosition(candidate.position, candidate.camera);
    state.sensors.FocusPedestrianLabelGap(&candidate);
    review.selected = index;
    review.scroll_to_selection = scroll;
  };
  ImGui::TextDisabled("%zu camera detections to review", review.candidates.size());
  SameLineIfFits("Previous candidate");
  ImGui::BeginDisabled(!review.selected || *review.selected == 0);
  if (ImGui::SmallButton("Previous candidate")) open(*review.selected - 1, true);
  ImGui::EndDisabled();
  SameLineIfFits("Next candidate");
  ImGui::BeginDisabled(review.selected && *review.selected + 1 == review.candidates.size());
  if (ImGui::SmallButton("Next candidate")) open(review.selected ? *review.selected + 1 : 0, true);
  ImGui::EndDisabled();
  const auto visible = std::min<std::size_t>(review.candidates.size(), 5);
  const float row_height = ImGui::GetTextLineHeight() + 2.f * ImGui::GetStyle().CellPadding.y;
  if (!ImGui::BeginTable("##PedestrianLabelGaps", 3, ImGuiTableFlags_RowBg | ImGuiTableFlags_ScrollY,
                         {0.f, row_height * float(visible + 1) + 1.f})) return;
  ImGui::TableSetupScrollFreeze(0, 1);
  ImGui::TableSetupColumn("Frame");
  ImGui::TableSetupColumn("Camera");
  ImGui::TableSetupColumn("2D score");
  ImGui::TableHeadersRow();
  ImGuiListClipper clipper;
  clipper.Begin(static_cast<int>(review.candidates.size()));
  if (review.scroll_to_selection && review.selected) clipper.IncludeItemByIndex(static_cast<int>(*review.selected));
  while (clipper.Step()) {
    for (int index = clipper.DisplayStart; index < clipper.DisplayEnd; ++index) {
      const auto& row = review.candidates[index];
      ImGui::TableNextRow();
      ImGui::TableNextColumn();
      ImGui::PushID(index);
      const auto frame = std::to_string(row.position + 1);
      if (ImGui::Selectable(frame.c_str(), review.selected == static_cast<std::size_t>(index),
                            ImGuiSelectableFlags_SpanAllColumns)) open(index, false);
      if (review.scroll_to_selection && review.selected == static_cast<std::size_t>(index)) {
        ImGui::SetScrollHereY(.5f);
        review.scroll_to_selection = false;
      }
      ImGui::PopID();
      ImGui::TableNextColumn();
      ImGui::TextUnformatted(row.camera.c_str());
      ImGui::TableNextColumn();
      ImGui::Text("%.2f", row.score);
    }
  }
  ImGui::EndTable();
  DrawPedestrianProposalActions(review, datasets);
}

const char* CameraName(CameraDetector camera)
{
  if (camera == CameraDetector::Off) return "Off";
  return camera == CameraDetector::YoloX ? "YOLOX-s" : "NanoDet";
}

const char* VisionTrackingName(VisionTracking vision)
{
  switch (vision) {
    case VisionTracking::Flow: return "Optical flow";
    case VisionTracking::FusionSort: return "FusionSORT cues";
    default: return "3D motion";
  }
}

const char* LidarName(LidarDetector lidar)
{
  return lidar == LidarDetector::CenterPoint ? "CenterPoint tiny" : "TransFusion";
}

struct FusionOption {
  FusionMethod method;
  const char* name;
  const char* description;
};

constexpr FusionOption fusion_options[]{
  {FusionMethod::Standard, "Standard", "Match 2D and 3D boxes in the current frame."},
  {FusionMethod::Temporal, "Möbius temporal", "Use earlier scans and track motion to recover weak detections."},
  {FusionMethod::PedestrianSweeps, "Pedestrian sweeps", "Check pedestrian detections against recent LiDAR returns."},
  {FusionMethod::PedestrianMasks, "RF-DETR masks", "Use RF-DETR masks to recover pedestrians missed in 3D."},
  {FusionMethod::Frustum, "Box frustum", "Keep LiDAR points that project inside a 2D box."},
  {FusionMethod::MaskFrustum, "Mask frustum", "Keep LiDAR points that project inside an object mask."},
  {FusionMethod::AdaptiveMini, "Adaptive fusion", "Adjust sensor weights for nuScenes observations."},
  {FusionMethod::VehicleMini, "Vehicle re-ID", "Use appearance to reconnect interrupted vehicle tracks."},
  {FusionMethod::OfflineMini, "Offline fusion", "Refine tracks using the full recording, including later frames."},
  {FusionMethod::TwoSweepMini, "Two scans", "Combine two scans and refine tracks using later frames."},
  {FusionMethod::DetailMini, "Two scans + detail", "Refine offline tracks with high-resolution pedestrian crops."},
};

const FusionOption& FusionInfo(FusionMethod method)
{
  return *std::find_if(std::begin(fusion_options), std::end(fusion_options),
                       [&](const auto& option) { return option.method == method; });
}

void SelectDrivingModel(const fs::path& datasets, DrivingCameraModel model)
{
  if (model == state.model) return;
  if (OfflineOnly(model)) state.pin.reset();
  state.replay.Select(*state.scene, datasets.parent_path() / "driving-perception", model);
  state.playing = false;
  StopLiveInference();
  state.live_scene_manifest.clear();
  ClearDetectionChecks();
  if (PipelineFor(model).camera == CameraDetector::Off && PipelineFor(state.model).camera != CameraDetector::Off)
    state.camera_fusion = PipelineFor(state.model).fusion;
  state.model = model;
  state.preferred_model = model;
  if (state.comparison_model == model) SelectComparisonModel(datasets, std::nullopt);
  state.result.reset();
  state.selected.clear();
}

bool BeginModelRow(const char* label, const char* id, const char* preview)
{
  ImGui::AlignTextToFramePadding();
  ImGui::TextUnformatted(label);
  ImGui::SameLine(ImGui::GetCursorPosX() + ImGui::CalcTextSize("Tracking").x + ImGui::GetStyle().ItemSpacing.x * 1.5f);
  ImGui::SetNextItemWidth(-FLT_MIN);
  return ImGui::BeginCombo(id, preview, ImGuiComboFlags_HeightLarge);
}

void DrawModelPicker(const fs::path& datasets, const DrivingSceneData& scene)
{
  const auto current = PipelineFor(state.model);
  std::optional<DrivingCameraModel> next;
  const auto choice = [&](const char* label, DrivingPipeline pipeline, const char* help) {
    const auto model = ResolvePipeline(pipeline);
    const bool supported = model && SupportsDrivingModel(scene, *model);
    const bool active = model == state.model;
    if (ImGui::Selectable(label, active, supported ? 0 : ImGuiSelectableFlags_Disabled) && supported)
      next = model;
    if (active) ImGui::SetItemDefaultFocus();
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
      if (!model) ImGui::SetTooltip("Switch Fusion to Standard or Möbius temporal first.");
      else if (!supported) ImGui::SetTooltip("TransFusion needs original LiDAR reflectivity from AV2 or nuScenes.");
      else if (help) ImGui::SetTooltip("%s", help);
    }
  };

  ImGui::BeginDisabled(state.replay.Running() || state.evaluator.Running() || SettingUpModel());
  if (scene.synchronized_frames && BeginModelRow("Camera", "##CameraDetector", CameraName(current.camera))) {
    const auto camera_choice = [&](CameraDetector camera) {
      auto pipeline = current;
      pipeline.camera = camera;
      if (current.camera == CameraDetector::Off) {
        pipeline.fusion = state.camera_fusion;
        const auto restored = ResolvePipeline(pipeline);
        if (!restored || !SupportsDrivingModel(scene, *restored)) pipeline.fusion = FusionMethod::Standard;
      }
      choice(CameraName(camera), pipeline, nullptr);
    };
    camera_choice(CameraDetector::YoloX);
    camera_choice(CameraDetector::NanoDet);
    choice("Off · LiDAR only", {CameraDetector::Off, current.lidar, FusionMethod::Standard},
           "Show camera images without running camera or road models.");
    ImGui::EndCombo();
  }
  if (BeginModelRow("LiDAR", "##LidarDetector", LidarName(current.lidar))) {
    choice("CenterPoint tiny", {current.camera, LidarDetector::CenterPoint, current.fusion, current.vision}, nullptr);
    choice("TransFusion", {current.camera, LidarDetector::TransFusion, current.fusion, current.vision}, "TransFusion LiDAR v2.1 · Requires reflectivity");
    ImGui::EndCombo();
  }
  if (current.camera != CameraDetector::Off) {
    if (BeginModelRow("Fusion", "##FusionMethod", FusionInfo(current.fusion).name)) {
      bool offline = false;
      for (const auto& option : fusion_options) {
        const DrivingPipeline pipeline{current.camera, current.lidar, option.method,
          option.method == FusionMethod::Standard ? current.vision : VisionTracking::Motion3D};
        const auto model = ResolvePipeline(pipeline);
        if (!model || !SupportsDrivingModel(scene, *model)) continue;
        if (option.method == FusionMethod::PedestrianSweeps) ImGui::SeparatorText("Recovery");
        if (option.method == FusionMethod::AdaptiveMini) ImGui::SeparatorText("nuScenes");
        if (!offline && OfflineOnly(*model)) {
          offline = true;
          ImGui::SeparatorText("Offline only");
        }
        choice(option.name, pipeline, option.description);
      }
      ImGui::EndCombo();
    }
    ImGui::SetItemTooltip("%s", FusionInfo(current.fusion).description);
    if (current.fusion == FusionMethod::Standard &&
        BeginModelRow("Tracking", "##VisionTracking", VisionTrackingName(current.vision))) {
      choice("3D motion", {current.camera, current.lidar, current.fusion},
             "Associate the fused 3D boxes using the track's predicted position and uncertainty.");
      choice("Optical flow", {current.camera, current.lidar, current.fusion, VisionTracking::Flow},
             "Use sparse optical flow inside the previous camera detection when 3D candidates compete.");
      choice("FusionSORT cues", {current.camera, current.lidar, current.fusion, VisionTracking::FusionSort},
             "Combine optical flow, crop appearance and image height when 3D candidates compete.");
      ImGui::EndCombo();
    }
  }
  ImGui::EndDisabled();
  if (next) SelectDrivingModel(datasets, *next);
}

void RunCurrentFrame()
{
  StopLiveInference();
  EndSceneChecks();
  state.selected.clear();
  state.infer_once = state.playing = true;
}

void ShowSceneLabels()
{
  state.playing = false;
  ClearDetectionCase();
  state.selected.clear();
  state.show_reference = false;
  state.check_tab = CheckTab::Labels;
  state.panels.Open(PlaybackPanel::Review);
  state.sensors.ShowScans();
  state.sensors.FocusReference();
  state.sensors.FocusPedestrianLabelGap();
}

void LabelFrame(fs::path run, DrivingCameraModel model, bool live, std::string preferred)
{
  if (state.labels.valid() || state.track_labels || SceneLabelEditorOpen()) return;
  const auto index = state.scene->frames.at(state.cursor);
  state.labels = std::async(std::launch::async, [run, model, live, preferred, index, session = state.scene->recording] {
    const auto source = PrepareDrivingFrameLabels(run, session->frames.at(index), index, model, live);
    auto labels = SceneTrackLabels::Load(session, source, preferred);
    if (!preferred.empty() && labels.selected.empty())
      throw std::runtime_error("The selected track has no measured box on this frame.");
    return labels;
  });
  ShowSceneLabels();
}

void DrawLabelActions()
{
  if (state.playing || (!state.live_result && !state.pin)) return;
  if (state.labels.valid() || state.track_labels || SceneLabelEditorOpen()) {
    if (ImGui::SmallButton("Resume labels")) ShowSceneLabels();
    return;
  }
  if (state.pin) {
    if (ImGui::SmallButton("Label A")) {
      LabelFrame(state.pin->run, state.pin->model, true, state.pin->view == FrameView::A ? state.selected : "");
      return;
    }
    ImGui::SetItemTooltip("Edit measured boxes from the full A result on this frame.");
    if (!state.pin->differences) return;
    ImGui::SameLine();
  }
  if (ImGui::SmallButton(state.pin ? "Label B" : "Label this frame"))
    LabelFrame(state.live.Directory(), state.live.Model(), true,
               state.pin && state.pin->view == FrameView::A ? "" : state.selected);
  ImGui::SetItemTooltip("Edit detected boxes on this frame.");
}

void DrawFrameActions(bool busy)
{
  const bool can_pin = !state.pin && !state.playing && state.live_result && state.live_result->current_playback;
  const auto& style = ImGui::GetStyle();
  const auto reserve = can_pin ? ImGui::CalcTextSize("Pin as A").x + style.FramePadding.x * 2 + style.ItemSpacing.x : 0.f;
  const std::string caption = state.infer_once ? "Running…" : state.pin ? "Run B on this frame" : "Run on this frame";
  ImGui::BeginDisabled(state.playing || busy);
  ImGui::PushStyleColor(ImGuiCol_Button, ImGui::GetStyleColorVec4(ImGuiCol_HeaderActive));
  if (ImGui::Button((caption + "###InferOnce").c_str(), {ImGui::GetContentRegionAvail().x - reserve, 0.f}))
    RunCurrentFrame();
  ImGui::PopStyleColor();
  ImGui::SetItemTooltip("Run once without previous tracks.");
  if (can_pin) {
    ImGui::SameLine();
    if (ImGui::Button("Pin as A") && state.live_result) {
      auto& pin = state.pin.emplace();
      pin.model = state.model;
      pin.run = state.live.Directory();
      pin.first = *state.live_result;
      pin.first.pinned = true;
      pin.with_history = state.live.Count() > 1;
      state.selected.clear();
    }
    ImGui::SetItemTooltip("Keep this result for comparison on the same frame.");
  }
  ImGui::EndDisabled();
}

void DrawFrameCounts(const PinnedFrame& pin)
{
  const auto& changes = *pin.differences;
  ImGui::SeparatorText("Object matches");
  const auto paired = pin.first.objects.size() - changes.a.objects.size();
  if (changes.by_class.empty()) ImGui::TextDisabled("Neither model detected objects.");
  else if (changes.a.objects.empty() && changes.b.objects.empty())
    ImGui::TextDisabled("All %zu detections paired", paired);
  else if (ImGui::BeginTable("##FrameMatches", 4, ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingStretchProp)) {
    for (const auto& [title, weight] : {std::pair{"Class", 1.7f}, {"A only", 1.f}, {"Paired", 1.f}, {"B only", 1.f}})
      ImGui::TableSetupColumn(title, ImGuiTableColumnFlags_WidthStretch, weight);
    ImGui::TableHeadersRow();
    for (const auto& [name, count] : changes.by_class) {
      ImGui::TableNextRow();
      ImGui::TableNextColumn();
      ImGui::TextUnformatted(name.c_str());
      ImGui::TableNextColumn();
      ImGui::TextColored({.94f,.67f,.99f,1.f}, "%zu", count.a);
      ImGui::TableNextColumn();
      ImGui::Text("%zu", count.paired);
      ImGui::TableNextColumn();
      ImGui::TextColored({.42f,.84f,.94f,1.f}, "%zu", count.b);
    }
    ImGui::EndTable();
    ImGui::TextDisabled("%zu paired  ·  %zu A only  ·  %zu B only", paired,
                        changes.a.objects.size(), changes.b.objects.size());
  }
  ImGui::SetItemTooltip("One-to-one matches of the same class within 2 m in the ground plane.\n"
                        "All detections before display filters. This does not measure accuracy.");
  if (pin.with_history) ImGui::TextWrapped("A includes earlier frames. B starts here.");
}

void DrawAnalysisPanel(const fs::path& datasets)
{
  const auto& scene = *state.scene;
  const bool running = state.replay.Running();
  const bool setting_up = SettingUpModel();
  ImGui::SeparatorText("Object detection");
  DrawModelPicker(datasets, scene);
  const bool available = CanAnalyzePerception(scene);
  const bool offline = OfflineOnly(state.model);
  const bool camera = PipelineFor(state.model).camera != CameraDetector::Off;
  if (!SupportsDrivingModel(scene, state.model))
    ImGui::TextWrapped("%s", UsesTransFusion(state.model) ? "TransFusion needs AV2 or nuScenes reflectivity. Choose CenterPoint tiny." :
                       "Choose Standard or Möbius temporal for this recording.");
  else if (!available)
    ImGui::TextWrapped("%s", camera ? "Detection requires synchronized, calibrated sensors." :
                       "LiDAR detection requires calibrated scans and ego poses.");
  else if (offline)
    ImGui::TextWrapped("Offline only. Track refinement uses later frames.");
  else {
    if (ImGui::Checkbox("Run models during playback", &state.analyze_on_play)) {
      state.playing = false;
      StopLiveInference();
    }
    ImGui::SetItemTooltip("Off shows sensor data only.");
    DrawFrameActions(running || setting_up || state.evaluator.Running());
    if (state.pin && state.pin->differences) DrawFrameCounts(*state.pin);
    DrawLabelActions();
  }
  constexpr auto section = ImGuiTreeNodeFlags_NoTreePushOnOpen | ImGuiTreeNodeFlags_SpanAvailWidth;
  const auto* shown = state.pin && state.pin->view == FrameView::A ? &state.pin->first :
                      state.live_result ? &*state.live_result : nullptr;
  if (shown && (state.sensors.Details() || ImGui::TreeNodeEx("Inference details", section))) {
    const auto& frame = *shown;
    ImGui::TextDisabled("%.0f ms  ·  %zu cams  ·  %zu pts", frame.processing_ms, frame.camera_views, frame.lidar_points);
    ImGui::SetItemTooltip("Cached sensor outputs: LiDAR %s · %zu camera views", frame.lidar_cached ? "yes" : "no",
                          frame.camera_cache_hits);
    if (!frame.gpu_models.empty() && !frame.gpu_backend.empty()) {
      const bool trt = frame.gpu_backend == "TensorRT";
      ImGui::TextWrapped("%s · %s", trt ? "TensorRT" : "Intel GPU", frame.gpu_models.c_str());
      ImGui::SetItemTooltip("%s · Models executed on the GPU for this frame",
                            trt ? "TensorRT with FP16 enabled" : "OpenVINO FP32");
    }
    if (!frame.gpu_fallback.empty())
      ImGui::TextWrapped("TensorRT fallback · %s", frame.gpu_fallback.c_str());
    if (!frame.lidar_device.empty())
      ImGui::TextDisabled("LiDAR · %s · %.0f ms", frame.lidar_device.c_str(), frame.lidar_ms);
    if (frame.timing) {
      const auto& timing = *frame.timing;
      if (timing.lidar_startup_ms > 0.) {
        ImGui::TextDisabled("LiDAR startup %.0f ms", timing.lidar_startup_ms);
        ImGui::SetItemTooltip("Starting the detector and loading its model. Included in Sensors.");
      }
      ImGui::TextDisabled("Sensors %.0f ms  ·  Fusion %.0f ms", timing.sensor_ms, timing.fusion_tracking_ms);
      ImGui::SetItemTooltip("Sensors includes parallel camera and LiDAR processing. Fusion includes tracking.");
      if (timing.road_wait_ms >= 1.) {
        ImGui::TextDisabled("Road wait %.0f ms", timing.road_wait_ms);
        ImGui::SetItemTooltip("Extra time waiting for road observations after fusion and tracking finished.");
      }
      if (frame.camera_views) {
        ImGui::TextDisabled("Camera batch %.0f ms", timing.camera_ms);
        if (timing.mask_max_ms > 0.)
          ImGui::SetItemTooltip("Slowest RF-DETR camera pass in this batch: %.0f ms.", timing.mask_max_ms);
      }
    }
    if (frame.previous_scan_ms > 0.)
      ImGui::TextDisabled("Prior scan %.1f ms", frame.previous_scan_ms);
  }
  if (offline || ImGui::TreeNodeEx("Full recording", section)) {
    if (running) {
      if (ImGui::Button("Stop analysis")) state.replay.Cancel();
    } else {
      ImGui::BeginDisabled(!available || setting_up || state.evaluator.Running());
      if (ImGui::Button(state.replay.Complete() ? "Reanalyze recording" : "Analyze recording")) StartPerception();
      ImGui::EndDisabled();
    }
    if (state.replay.Count())
      ImGui::TextDisabled("%zu / %zu frames analyzed", state.replay.Count(), scene.frames.size());
    if (!state.replay.Status().empty()) ImGui::TextWrapped("%s", state.replay.Status().c_str());
  }
  if (scene.synchronized_frames && camera && !offline) {
    ImGui::SeparatorText("Road");
    if (BeginModelRow("Lanes", "##LiveLaneModel", state.access_lane ? "ACCESS Lab (2026)" : "YOLOP")) {
      for (bool access : {false, true}) {
        if (ImGui::Selectable(access ? "ACCESS Lab (2026)" : "YOLOP", state.access_lane == access) &&
            state.access_lane != access) {
          state.access_lane = access;
          StopLiveInference();
          state.playing = false;
        }
      }
      ImGui::EndCombo();
    }
    ImGui::SetItemTooltip("Press Play to run this lane model. Both use the same camera and LiDAR ground.\n"
                          "ACCESS Lab downloads 5.7 MB on first use. YOLOP still provides the road mask.");
  }
  if (state.sensors.IsScene3D() && scene.synchronized_frames && camera && !offline) {
    ImGui::Checkbox("Road mask", &state.show_road_mask);
    ImGui::SetItemTooltip("Inspect the current road and paint masks in Scene 3D while Analysis is open.");
  }
  if (setting_up) {
    const auto progress = state.model_setup->Progress();
    ImGui::TextWrapped("%s", progress.message.c_str());
    if (ImGui::SmallButton("Cancel model setup")) { state.model_setup_goal.reset(); state.model_setup->Cancel(); }
  }
  if (scene.synchronized_frames && scene.detector_ready == scene.frames.size()) {
    ImGui::Spacing();
    if (ImGui::TreeNodeEx("Road analysis", section)) {
      const auto channel = state.sensors.Channel();
      if (!channel.empty()) ImGui::TextDisabled("Camera · %.*s", int(channel.size()), channel.data());
      const bool korean = state.road.Korean();
      state.road.DrawAnalysis(scene, datasets.parent_path(), state.cursor, channel);
      if (state.road.Korean() != korean) {
        StopLiveInference();
        state.playing = false;
      }
    }
  }
}

void PollDrivingLabels()
{
  if (!state.labels.valid() || state.labels.wait_for(std::chrono::seconds(0)) != std::future_status::ready) return;
  auto ready = state.labels.get();
  if (state.scene && ready.Matches(*state.scene->recording, state.scene->scene)) {
    state.track_labels.emplace(std::move(ready));
    state.error.clear();
  }
}

void InspectMaskFault(const FailureCase& item, const SavedComparison& comparison, std::size_t position)
{
  if (comparison.session->manifest != state.scene->recording->manifest)
    throw std::runtime_error("Open the calibration used for this comparison to view the model boxes.");
  const auto& fault = *item.sensor_fault;
  const auto& frame = FrameAt(position);
  const auto index = state.scene->frames.at(position);
  const auto inputs = item.run / "inference";
  auto baseline = ReadDrivingFrameResult(inputs / "normal", frame, index, false);
  auto changed = ReadDrivingFrameResult(inputs / fault.mode, frame, index, false);
  if (!baseline || !changed) throw std::runtime_error("One of the sensor fault results is unavailable.");
  DetectionCaseFocus focus;
  auto labels = ReadSceneReference(frame);
  const ReviewBox* target = nullptr;
  std::string channel(state.sensors.Channel());
  if (!fault.missed_objects.empty() && labels) {
    focus.reference = fault.missed_objects.front();
    const auto label = std::find_if(labels->begin(), labels->end(), [&](const auto& box) { return box.id == focus.reference; });
    if (label != labels->end()) target = &*label;
  } else if (fault.resolved && !fault.false_detections.empty()) {
    const auto& id = fault.false_detections.front();
    const auto object = std::find_if(changed->objects.begin(), changed->objects.end(),
                                     [&](const auto& row) { return row.box.id == id && !row.coasting; });
    if (object == changed->objects.end()) throw std::runtime_error("The new false detection is missing from the fault result.");
    target = &object->box;
    focus.track = id;
    if (!object->evidence.empty()) {
      const auto& source = object->evidence.front().channel;
      if (std::any_of(frame.cameras.begin(), frame.cameras.end(), [&](const auto& camera) {
            return camera.channel == source && HasDrivingCameraImage(camera);
          })) {
        channel = source;
        target = nullptr;
      }
    }
  }
  if (const auto* camera = target ? ProjectedCamera(frame, *target, channel) : nullptr) channel = camera->channel;
  SetPosition(position, channel);
  state.checked_result = std::move(changed);
  state.sweep_baseline = std::move(baseline);
  state.sweep_reference = focus.reference;
  state.reference = std::move(labels);
  state.reference_checked = true;
  state.sensor_fault_case = true;
  state.selected = focus.track;
  state.sensors.FocusDetectionCase(std::move(focus));
}

void DrawSceneFindings(const fs::path& datasets)
{
  if (datasets.empty()) return;
  if (state.findings_request.valid() && state.findings_request.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
    try {
      state.findings = state.findings_request.get();
      state.selected_finding.reset();
    } catch (const std::exception& error) { state.findings_error = error.what(); }
  }
  if (ImGui::SmallButton("Refresh findings") || (!state.findings && state.findings_error.empty() && !state.findings_request.valid())) {
    if (!state.findings_request.valid()) {
      state.findings_error.clear();
      state.findings_request = std::async(std::launch::async, [cache = datasets.parent_path() / "detection-runs"] {
        return ReadFailureQueue(cache);
      });
    }
  }
  if (state.findings_request.valid()) ImGui::TextDisabled("Reading saved comparisons…");
  if (!state.findings_error.empty()) ImGui::TextWrapped("%s", state.findings_error.c_str());
  if (!state.findings) return;
  const auto& active = *state.base_scene;
  const auto& comparisons = state.findings->comparisons;
  const bool mask_findings = state.model == DrivingCameraModel::PedestrianMasks &&
    std::any_of(comparisons.begin(), comparisons.end(), [&](const auto& comparison) {
      return comparison.latest && comparison.pipeline == "driving_masks" && comparison.scene == active.scene &&
             comparison.session->manifest == state.scene->recording->manifest;
    });
  std::map<std::string_view, std::size_t> positions;
  for (std::size_t i = 0; i < active.frames.size(); ++i)
    positions.emplace(active.recording->frames[active.frames[i]].token,i);

  std::vector<std::pair<const FailureCase*, std::size_t>> visible;
  for (const auto& item : state.findings->cases) {
    const auto& capture = item.session->frames.at(item.frame);
    if (capture.scene != active.scene || capture.dataset != FrameAt(state.cursor).dataset) continue;
    const auto* comparison = item.sensor_fault ? &comparisons.at(item.sensor_fault->comparison_index) : nullptr;
    if (comparison && !comparison->latest) continue;
    if (mask_findings && (!comparison || comparison->pipeline != "driving_masks" ||
                         comparison->session->manifest != state.scene->recording->manifest)) continue;
    const auto position = positions.find(capture.token);
    if (position != positions.end()) visible.emplace_back(&item,position->second);
  }
  if (visible.empty()) {
    ImGui::TextDisabled("No saved failures for this scene.");
    return;
  }
  std::stable_sort(visible.begin(), visible.end(), [](const auto& a, const auto& b) { return a.second < b.second; });
  const auto reviews = datasets.parent_path() / "failure-reviews";
  const float height = std::min(180.f, (visible.size()+1.7f)*ImGui::GetTextLineHeightWithSpacing());
  if (ImGui::BeginTable("##Scene findings", 3, ImGuiTableFlags_RowBg | ImGuiTableFlags_ScrollY, {0.f,height})) {
    ImGui::TableSetupColumn("Frame", ImGuiTableColumnFlags_WidthFixed, 44.f);
    ImGui::TableSetupColumn("Issue", ImGuiTableColumnFlags_WidthStretch, 1.3f);
    ImGui::TableSetupColumn("Input", ImGuiTableColumnFlags_WidthStretch, 1.f);
    ImGui::TableSetupScrollFreeze(0,1);
    ImGui::TableHeadersRow();
    ImGuiListClipper clipper;
    clipper.Begin(static_cast<int>(visible.size()));
    while (clipper.Step()) for (int row = clipper.DisplayStart; row < clipper.DisplayEnd; ++row) {
      const auto [item, position] = visible[row];
      ImGui::PushID(item->id.c_str());
      ImGui::TableNextRow();
      ImGui::TableNextColumn();
      const bool selected = state.selected_finding && state.selected_finding->id == item->id;
      if (ImGui::Selectable(std::to_string(position + 1).c_str(), selected, ImGuiSelectableFlags_SpanAllColumns)) {
        state.selected_finding = SceneFindingSelection{item->id, {}, {}};
        try { state.selected_finding->status = ReadFailureStatus(reviews, *item); }
        catch (const std::exception& error) { state.selected_finding->error = error.what(); }
        state.playing = false;
        state.selected.clear();
        SetPosition(position);
        if (item->sensor_fault) {
          const auto& comparison = state.findings->comparisons.at(item->sensor_fault->comparison_index);
          if (comparison.pipeline == "driving_masks") {
            try { InspectMaskFault(*item, comparison, position); }
            catch (const std::exception& error) { state.selected_finding->error = error.what(); }
          } else if (item->kind == FailureKind::Missed && !item->sensor_fault->missed_objects.empty()) {
            state.show_reference = true;
            state.sensors.FocusReference(item->sensor_fault->missed_objects.front());
          }
        }
      }
      ImGui::SetItemTooltip("Jump to frame %zu in this scene", position + 1);
      ImGui::TableNextColumn();
      ImGui::TextUnformatted(FailureKindLabel(item->kind));
      ImGui::TableNextColumn();
      const auto mode = item->sensor_fault ? std::string_view(item->sensor_fault->mode) : "normal";
      ImGui::TextUnformatted(mode == "dropout" ? "Camera dropout" : mode == "lidar_dropout" ? "LiDAR dropout" :
                             mode == "yaw" ? "Calibration yaw" : mode == "delay" ? "Camera delay" :
                             mode == "ground_recovery" ? "Ground recovery" : "Fusion");
      ImGui::SetItemTooltip("%s", item->model.c_str());
      ImGui::PopID();
    }
    ImGui::EndTable();
  }
  if (!state.selected_finding) return;
  auto& selection = *state.selected_finding;
  const auto found = std::find_if(visible.begin(), visible.end(), [&](const auto& row) {
    return selection.id == row.first->id;
  });
  if (found == visible.end()) return;
  const auto [item, position] = *found;
  ImGui::SeparatorText("Selected finding");
  ImGui::TextWrapped("Frame %zu · %s", position + 1, FailureKindLabel(item->kind));
  if (state.sensor_fault_case) ImGui::TextDisabled("Blue fault · Purple normal · Amber label");
  DrawFailureDetails(*item);
  DrawFailureReviewStatus(reviews, *item, selection.status, selection.error);
  if (!selection.error.empty()) ImGui::TextWrapped("%s", selection.error.c_str());
}

void OpenSceneTool(PlaybackPanel tool)
{
  state.pin.reset();
  state.playing = false;
  StopLiveInference();
  EndSceneChecks();
  state.sensors.CloseSensorTools();
  state.sidebar_hidden = false;
  state.panels.Open(tool);
}

void PollDetectionChecks()
{
  state.detection_checks.Poll();
  if (state.check_report.empty() || state.detection_checks.Running()) return;
  const auto report = std::exchange(state.check_report, {});
  try {
    if (state.detection_checks.ExitCode() != 0) {
      const auto log = state.detection_checks.LogTail(2048);
      const auto message = log.rfind("Detection failures: ");
      throw std::runtime_error(message == std::string::npos ? "Detection check failed. See the run log."
                                                            : log.substr(message + 20));
    }
    std::ifstream file(report);
    const auto payload = nlohmann::json::parse(file);
    const auto count = payload.at("checked_frames").get<std::size_t>();
    const auto& frames = state.scene->frames;
    std::vector<DetectionCase> cases;
    for (const auto& value : payload.at("cases")) {
      const auto index = value.at("frame_index").get<std::size_t>();
      const auto position = std::lower_bound(frames.begin(), frames.end(), index);
      if (position == frames.end() || *position != index)
        throw std::runtime_error("Detection failure does not belong to the open scene.");
      const auto kind = value.at("kind").get<std::string>();
      const auto type = kind == "false_positive" ? DetectionCaseKind::FalsePositive
                       : kind == "missed" ? DetectionCaseKind::Missed : DetectionCaseKind::IdChange;
      cases.push_back({std::size_t(position - frames.begin()), type, value.at("class").get<std::string>(),
                       value.value("reference_id", ""), value.value("track_id", ""), value.value("prior_id", ""),
                       value.value("previous_frame_track_id", ""), value.value("next_frame_track_id", "")});
    }
    std::vector<DetectionIncident> incidents;
    if (payload.contains("incidents")) {
      std::vector<bool> grouped(cases.size());
      for (const auto& item : payload.at("incidents")) {
        auto& incident = incidents.emplace_back();
        for (const auto& value : item.at("case_indices")) {
          const auto index = value.get<std::size_t>();
          const auto& next = cases.at(index);
          if (grouped[index] || (!incident.frames.empty() && next.position != incident.Last() + 1))
            throw std::runtime_error("Invalid detection incident frame range.");
          grouped[index] = true;
          incident.frames.push_back(std::move(cases[index]));
        }
        if (incident.frames.empty()) throw std::runtime_error("Detection incident has no frames.");
      }
      if (std::find(grouped.begin(), grouped.end(), false) != grouped.end())
        throw std::runtime_error("Detection incidents are missing failure frames.");
    } else {
      for (auto& item : cases) incidents.emplace_back().frames.push_back(std::move(item));
    }
    state.check_status = count ? std::to_string(count) + " labeled frames · 30 m"
                               : "The available results have no matching labeled frames.";
    state.check_classes.clear();
    for (const auto& incident : incidents) state.check_classes.insert(incident.frames.front().label);
    if (!state.check_classes.count(state.check_class)) state.check_class.clear();
    state.detection_incidents = std::move(incidents);
  } catch (const std::exception& error) { state.check_status = error.what(); }
}

const DrivingPerceptionRun* DetectionCheckSource()
{
  if (state.live_scene_manifest == state.scene->recording->manifest && state.live_scene_id == state.scene->scene &&
      state.live.Count()) return &state.live;
  if (state.replay.Count()) return &state.replay;
  return nullptr;
}

void InspectDetectionIncident(std::size_t number, std::size_t position)
{
  const auto& item = state.detection_incidents->at(number).At(position);
  const auto& frame = FrameAt(position);
  const auto& track = item.reference.empty() || position == item.position ? item.track :
                      position < item.position ? item.previous_frame_track : item.next_frame_track;
  try {
    auto prediction = ReadDrivingFrameResult(state.check_run, frame, state.scene->frames.at(position), state.checking_live);
    auto labels = item.reference.empty() ? std::nullopt : ReadSceneReference(frame);
    const ReviewBox* model = nullptr;
    const ReviewBox* reference = nullptr;
    if (prediction && !track.empty()) {
      const auto found = std::find_if(prediction->objects.begin(), prediction->objects.end(),
                                        [&](const auto& object) { return object.box.id == track; });
      if (found != prediction->objects.end()) model = &found->box;
    }
    if (labels) {
      const auto found = std::find_if(labels->begin(), labels->end(),
                                        [&](const auto& box) { return box.id == item.reference; });
      if (found != labels->end()) reference = &*found;
    }
    const auto* target = model ? model : reference;
    const auto* camera = target ? ProjectedCamera(frame, *target, state.sensors.Channel()) : nullptr;
    DetectionCaseFocus focus{model ? model->id : "", reference ? reference->id : ""};
    state.playing = false;
    SetPosition(position, camera ? std::string_view(camera->channel) : std::string_view{});
    state.selected_incident = number;
    if (!prediction) state.case_status = "No model result for this frame";
    else if (model && item.kind == DetectionCaseKind::IdChange && position == item.position)
      state.case_status = "Track #" + item.prior_track + " → #" + focus.track;
    else if (model) state.case_status = "Model track #" + focus.track + (reference ? " · dataset box" : "");
    else if (reference) state.case_status = "Dataset box · no matched model track";
    else state.case_status = "Target box unavailable";
    if (target && !camera && !frame.cameras.empty()) state.case_status += " · no calibrated camera projection";
    state.selected = focus.track;
    state.sensors.FocusDetectionCase(std::move(focus));
    state.checked_result = std::move(prediction);
    state.reference = std::move(labels);
    state.reference_checked = !item.reference.empty();
  } catch (const std::exception& error) {
    state.error = error.what();
  }
}

void StepSceneFrame(std::size_t position)
{
  state.playing = false;
  if (state.selected_incident && state.panels.Checking()) {
    const auto& incident = state.detection_incidents->at(*state.selected_incident);
    if (incident.IncludesContext(position)) {
      InspectDetectionIncident(*state.selected_incident, position);
      return;
    }
  }
  SetPosition(position);
  if (const auto* item = SelectedDifference()) FocusDifference(*item, false);
}

std::string IncidentFrameLabel(const DetectionIncident& incident)
{
  auto label = std::to_string(incident.First() + 1);
  if (incident.First() != incident.Last()) label += "–" + std::to_string(incident.Last() + 1);
  return label;
}

std::vector<std::size_t> VisibleIncidents()
{
  std::vector<std::size_t> visible;
  if (!state.detection_incidents) return visible;
  const auto& incidents = *state.detection_incidents;
  visible.reserve(incidents.size());
  for (std::size_t i = 0; i < incidents.size(); ++i) {
    const auto& item = incidents[i].frames.front();
    if (state.check_filter && state.check_filter != static_cast<int>(item.kind)) continue;
    if (!state.check_class.empty() && state.check_class != item.label) continue;
    visible.push_back(i);
  }
  return visible;
}

void GoToIncident(std::size_t number)
{
  InspectDetectionIncident(number, state.detection_incidents->at(number).First());
  state.reveal_incident = state.selected_incident == number;
}

void HandleIncidentShortcuts()
{
  if (!state.panels.Checking() || state.check_tab != CheckTab::Failures || !state.detection_incidents ||
      state.entering_frame || ImGui::GetIO().WantTextInput || ImGui::IsAnyItemActive() ||
      ImGui::IsPopupOpen(nullptr, ImGuiPopupFlags_AnyPopup)) return;
  const bool next = ImGui::Shortcut(ImGuiMod_Shift | ImGuiKey_RightArrow, ImGuiInputFlags_RouteGlobal);
  const bool previous = ImGui::Shortcut(ImGuiMod_Shift | ImGuiKey_LeftArrow, ImGuiInputFlags_RouteGlobal);
  if (next || previous) {
    if (const auto target = AdjacentIncident(VisibleIncidents(), state.selected_incident, next)) GoToIncident(*target);
  }
}

void DrawDetectionIncidentNavigation()
{
  if (!state.selected_incident) return;
  const auto selected = *state.selected_incident;
  const auto& incident = state.detection_incidents->at(selected);
  const auto first = incident.First(), last = incident.Last();
  const bool multiple = first != last;
  ImGui::TextWrapped("%s · %s %s", incident.frames.front().label.c_str(),
                     multiple ? "frames" : "frame", IncidentFrameLabel(incident).c_str());
  SameLineIfFits("Clear focus");
  if (ImGui::SmallButton("Clear focus")) {
    ClearDetectionCase();
    return;
  }
  const auto jump = [&](const char* label, std::optional<std::size_t> target) {
    ImGui::BeginDisabled(!target || *target == state.cursor);
    if (ImGui::SmallButton(label) && target) InspectDetectionIncident(selected, *target);
    ImGui::EndDisabled();
  };
  jump("Before", first ? std::optional<std::size_t>{first - 1} : std::nullopt);
  SameLineIfFits(multiple ? "Start" : "Failure frame");
  jump(multiple ? "Start" : "Failure frame", first);
  if (multiple) {
    SameLineIfFits("End");
    jump("End", last);
  }
  SameLineIfFits("After");
  jump("After", last + 1 < state.scene->frames.size() ? std::optional<std::size_t>{last + 1} : std::nullopt);
  if (!state.case_status.empty()) ImGui::TextWrapped("%s", state.case_status.c_str());
  if (state.checked_result && !state.selected.empty() && !state.labels.valid() &&
      !state.track_labels && !SceneLabelEditorOpen() && ImGui::SmallButton("Edit detected box"))
    LabelFrame(state.check_run, state.check_model, state.checking_live, state.selected);
}

void StartDetectionCheck(const fs::path& datasets, const DrivingPerceptionRun& source)
{
  const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
  const auto folder = datasets.parent_path() / "detection-checks" /
    (std::to_string(stamp) + "-" + std::to_string(lidar_viewer::ProcessId()));
  fs::create_directories(folder);
  state.check_run = source.Directory();
  state.check_model = source.Model();
  ClearDetectionCase();
  state.detection_incidents.reset();
  state.checking_live = &source == &state.live;
  state.check_status = "Checking detections…";
  const auto output = folder / "cases.json";
  state.detection_checks.StartCommand({PythonExecutable().u8string(), "-u",
    (ToolsDirectory() / "driving_detection_failures.py").u8string(), state.scene->recording->manifest.u8string(),
    "--reference-manifest", state.base_scene->recording->manifest.u8string(), "--scene", state.scene->scene,
    "--run", state.check_run.u8string(), "--output", output.u8string()}, folder / "run.log");
  state.check_report = output;
}

void PollQueuedDetectionCheck(const fs::path& datasets)
{
  if (!state.check_after_analysis || state.replay.Running() || SettingUpModel()) return;
  state.check_after_analysis = false;
  if (!state.scene || datasets.empty()) return;
  if (state.replay.Complete()) StartDetectionCheck(datasets, state.replay);
  else state.check_status = state.replay.Status().empty() ? "Analysis did not finish. Try again." : state.replay.Status();
}

void DrawDetectionChecks(const fs::path& datasets)
{
  if (state.base_scene->official_labels) {
    const auto* source = DetectionCheckSource();
    const bool can_start = source || CanAnalyzePerception(*state.scene);
    if (state.check_after_analysis || state.detection_checks.Running()) {
      if (state.check_after_analysis) ImGui::TextDisabled("Analyzing %zu / %zu frames", state.replay.Count(), state.scene->frames.size());
      if (ImGui::SmallButton("Cancel check")) {
        if (state.check_after_analysis) {
          state.check_after_analysis = false;
          state.replay.Cancel();
          if (state.model_setup_goal == ModelSetupGoal::Analyze) {
            state.model_setup_goal.reset();
            if (state.model_setup) state.model_setup->Cancel();
          }
        } else {
          state.detection_checks.Cancel();
          state.check_report.clear();
        }
        state.check_status = "Check canceled";
      }
    } else if (can_start && !datasets.empty()) {
      ImGui::BeginDisabled(SettingUpModel() || state.replay.Running() || state.evaluator.Running());
      if (PrimaryAction("Check detections")) {
        state.playing = false;
        if (source) StartDetectionCheck(datasets, *source);
        else {
          StartPerception();
          state.check_after_analysis = state.replay.Running() || SettingUpModel() || state.replay.Complete();
          state.check_status = "";
        }
      }
      ImGui::SetItemTooltip("Find false positives, missed objects and ID switches against the dataset labels.");
      ImGui::EndDisabled();
    } else {
      ImGui::TextWrapped("Choose a compatible detector in Models.");
    }
  } else ImGui::TextWrapped("Detection checks require official 3D labels.");
  if (!state.check_status.empty()) ImGui::TextWrapped("%s", state.check_status.c_str());
  if (!state.detection_incidents) return;
  constexpr const char* labels[]{"All failures", "False positives", "Missed", "ID changes"};
  const bool multiple_classes = state.check_classes.size() > 1;
  const float width = ImGui::GetContentRegionAvail().x;
  const float padding = ImGui::GetFrameHeight() + 2.f * ImGui::GetStyle().FramePadding.x;
  const float kind_width = ImGui::CalcTextSize("False positives").x + padding;
  float class_width = ImGui::CalcTextSize("All classes").x + padding;
  for (const auto& name : state.check_classes)
    class_width = std::max(class_width, ImGui::CalcTextSize(name.c_str()).x + padding);
  const bool inline_filters = multiple_classes && width >= kind_width + ImGui::GetStyle().ItemSpacing.x + class_width;
  ImGui::SetNextItemWidth(inline_filters ? kind_width : -1.f);
  bool filtered = ImGui::Combo("##DetectionCaseFilter", &state.check_filter, labels, IM_ARRAYSIZE(labels));
  if (multiple_classes) {
    if (inline_filters) ImGui::SameLine();
    ImGui::SetNextItemWidth(-1.f);
    if (ImGui::BeginCombo("##DetectionClass", state.check_class.empty() ? "All classes" : state.check_class.c_str())) {
      if (ImGui::Selectable("All classes", state.check_class.empty())) {
        state.check_class.clear();
        filtered = true;
      }
      for (const auto& name : state.check_classes) {
        if (ImGui::Selectable(name.c_str(), state.check_class == name)) {
          state.check_class = name;
          filtered = true;
        }
      }
      ImGui::EndCombo();
    }
  }
  const auto& incidents = *state.detection_incidents;
  const auto visible = VisibleIncidents();
  if (filtered && state.selected_incident) {
    if (!std::binary_search(visible.begin(), visible.end(), *state.selected_incident)) ClearDetectionCase();
    else state.reveal_incident = true;
  }
  if (visible.empty()) {
    ImGui::TextDisabled(incidents.empty() ? "No incidents found" : "No matching incidents");
    if (!incidents.empty() && ImGui::SmallButton("Clear filters")) {
      state.check_class.clear();
      state.check_filter = 0;
    }
    return;
  }

  const auto step = [&](bool forward, const char* name, const char* tip) {
    const auto target = AdjacentIncident(visible, state.selected_incident, forward);
    ImGui::BeginDisabled(!target);
    const auto icon = forward ? lidar_viewer::UiIcon::Next : lidar_viewer::UiIcon::Previous;
    const float size = ImGui::GetFrameHeight();
    if (lidar_viewer::ActionButton(name, icon, nullptr, {size, size}, size / 24.f) && target)
      GoToIncident(*target);
    ImGui::EndDisabled();
    ImGui::SetItemTooltip("%s", tip);
  };
  step(false, "##PreviousIncident", "Previous incident  (Shift+Left)");
  ImGui::SameLine();
  step(true, "##NextIncident", "Next incident  (Shift+Right)");
  ImGui::SameLine();
  ImGui::AlignTextToFramePadding();
  const auto found = std::find(visible.begin(), visible.end(), state.selected_incident);
  const int active = found == visible.end() ? -1 : static_cast<int>(found - visible.begin());
  if (active >= 0) ImGui::Text("Incident %d / %zu", active + 1, visible.size());
  else ImGui::Text("%zu %s", visible.size(), visible.size() == 1 ? "incident" : "incidents");
  if (ImGui::IsItemHovered()) {
    std::size_t failures = 0;
    for (auto i : visible) failures += incidents[i].frames.size();
    ImGui::SetTooltip("%zu frame failures · Shift+Left / Right to step through incidents", failures);
  }
  DrawDetectionIncidentNavigation();
  // When a filter already names the failure, distinguish rows by the
  // corresponding model track or dataset label instead.
  const bool show_class = state.check_class.empty();
  const bool by_label = state.check_filter == static_cast<int>(DetectionCaseKind::Missed);
  const char* detail = !state.check_filter ? "Failure" : by_label ? "Label ID" : "Track ID";
  const float line = ImGui::GetTextLineHeightWithSpacing();
  const float height = std::clamp(ImGui::GetContentRegionAvail().y - line * 1.5f, 5.f * line, 14.f * line);
  if (!ImGui::BeginTable(show_class ? "##DetectionCases" : "##DetectionClassCases", show_class ? 3 : 2,
                         ImGuiTableFlags_RowBg | ImGuiTableFlags_ScrollY, {0.f, height})) return;
  const auto max_frame = std::to_string(state.scene->frames.size());
  const auto frame_width = std::max(ImGui::CalcTextSize("Frames").x,
                                    ImGui::CalcTextSize((max_frame + "–" + max_frame).c_str()).x + 4.f);
  ImGui::TableSetupColumn("Frames", ImGuiTableColumnFlags_WidthFixed, frame_width);
  ImGui::TableSetupColumn(detail);
  if (show_class) ImGui::TableSetupColumn("Class");
  ImGui::TableSetupScrollFreeze(0, 1);
  ImGui::TableHeadersRow();
  ImGuiListClipper clipper;
  clipper.Begin(static_cast<int>(visible.size()));
  const bool reveal = std::exchange(state.reveal_incident, false) && active >= 0;
  if (reveal) clipper.IncludeItemByIndex(active);
  while (clipper.Step()) for (int row = clipper.DisplayStart; row < clipper.DisplayEnd; ++row) {
    const auto number = visible[row];
    const auto& incident = incidents[number];
    const auto& item = incident.frames.front();
    ImGui::PushID(static_cast<int>(number));
    ImGui::TableNextRow();
    ImGui::TableNextColumn();
    const auto frame_label = IncidentFrameLabel(incident);
    if (ImGui::Selectable(frame_label.c_str(), state.selected_incident == number, ImGuiSelectableFlags_SpanAllColumns))
      InspectDetectionIncident(number, incident.First());
    if (reveal && row == active) ImGui::SetScrollHereY(.5f);
    if (ImGui::IsItemHovered()) {
      ImGui::BeginTooltip();
      ImGui::Text("%s · %s", labels[static_cast<int>(item.kind)], item.label.c_str());
      if (incident.frames.size() > 1) ImGui::Text("%zu consecutive frames", incident.frames.size());
      if (item.kind == DetectionCaseKind::IdChange)
        ImGui::Text("Track %s → %s", item.prior_track.c_str(), item.track.c_str());
      else if (!item.track.empty()) ImGui::Text("Track %s", item.track.c_str());
      if (!item.reference.empty()) ImGui::Text("Label %s", item.reference.c_str());
      ImGui::EndTooltip();
    }
    ImGui::TableNextColumn();
    if (state.check_filter) {
      const auto& id = by_label ? item.reference : item.track;
      const auto short_id = id.size() > 8 ? id.substr(0, 8) + "…" : id;
      ImGui::TextUnformatted(short_id.c_str());
    } else {
      constexpr const char* kinds[]{"", "False pos.", "Missed", "ID change"};
      ImGui::TextUnformatted(kinds[static_cast<int>(item.kind)]);
    }
    if (show_class) {
      ImGui::TableNextColumn();
      ImGui::TextUnformatted(item.label.c_str());
    }
    ImGui::PopID();
  }
  ImGui::EndTable();
}

void InspectSweepChange(const nlohmann::json& item)
{
  const auto index = item.at("frame_index").get<std::size_t>();
  const auto& frames = state.scene->frames;
  const auto found = std::lower_bound(frames.begin(), frames.end(), index);
  if (found == frames.end() || *found != index) throw std::runtime_error("The comparison frame is outside this scene.");
  const auto position = std::size_t(found - frames.begin());
  const auto& frame = FrameAt(position);
  if (item.at("frame") != frame.token || !frame.timestamp_ns || item.at("timestamp_ns") != *frame.timestamp_ns)
    throw std::runtime_error("The comparison frame does not match this recording.");
  const auto& models = state.sweep_report.at("models");
  const auto& candidate_model = state.sweep_report.at("candidate_model").get_ref<const std::string&>();
  const bool masks = candidate_model == "rfdetr_causal";
  const auto result = [&](const char* key) {
    return ReadDrivingFrameResult(fs::u8path(models.at(key).at("directory").get<std::string>()), frame, index, true);
  };
  auto baseline = result("yolox_s");
  auto candidate = result(candidate_model.c_str());
  if (!baseline || !candidate) throw std::runtime_error("One of the paired frame results is unavailable.");
  auto labels = ReadSceneReference(frame);
  const auto* unscored = item.contains("unscored_label") ? &item.at("unscored_label") : nullptr;
  const auto reference_id = unscored ? unscored->at("id").get<std::string>() : item.at("reference_id").get<std::string>();
  const ReviewBox* target = nullptr;
  if (labels) {
    const auto label = std::find_if(labels->begin(), labels->end(),
                                    [&](const auto& box) { return box.id == reference_id; });
    if (label != labels->end()) target = &*label;
  }
  const auto track_id = [&](const char* key) {
    const auto& id = item.at(key);
    return id.is_null() ? std::string{} : std::to_string(id.get<std::uint64_t>());
  };
  const auto selected_track = track_id("candidate_track");
  const auto baseline_track = track_id("baseline_track");
  const auto match = [](const DrivingFrameResult& result, std::string_view id) -> const ReviewBox* {
    const auto track = std::find_if(result.objects.begin(), result.objects.end(),
                                    [&](const auto& object) { return object.box.id == id; });
    return track == result.objects.end() ? nullptr : &track->box;
  };
  if (const auto* track = match(*candidate, selected_track)) target = track;
  else if (!target) target = match(*baseline, baseline_track);
  const auto* camera = target ? ProjectedCamera(frame, *target, state.sensors.Channel()) : nullptr;
  const auto keep_match = [](DrivingFrameResult& result, const std::string& id) {
    result.objects.erase(std::remove_if(result.objects.begin(), result.objects.end(), [&](const auto& object) {
      return object.box.id != id;
    }), result.objects.end());
  };
  keep_match(*baseline, baseline_track);
  keep_match(*candidate, selected_track);
  state.playing = false;
  SetPosition(position, camera ? std::string_view(camera->channel) : std::string_view{});
  state.selected = selected_track;
  state.sensors.FocusDetectionCase({selected_track, reference_id});
  state.sweep_reference = reference_id;
  state.sweep_baseline = std::move(baseline);
  state.checked_result = std::move(candidate);
  state.reference = std::move(labels);
  state.reference_checked = true;
  if (item.value("event", "detection") == "id_switch") {
    const auto line = [&](const char* name, const char* prior, const std::string& current) {
      const auto old = track_id(prior);
      return old.empty() ? std::string{} : std::string(name) + " #" + old + " → #" + current;
    };
    state.case_status = line("Single scan", "baseline_previous_track", baseline_track) +
                        line(masks ? "RF-DETR" : "Sweeps", "candidate_previous_track", selected_track);
  } else if (item.value("coasting", false)) {
    state.case_status = "Predicted from past observations.";
  }
  if (unscored) {
    if (!state.case_status.empty()) state.case_status += " ";
    state.case_status += "Nearby unscored label · " + unscored->at("class_name").get<std::string>();
  }
}

void DrawSweepReview(const fs::path& datasets)
{
  const auto load = [&](const fs::path& path) {
    try {
      auto report = ReadDrivingSweepComparison(path, *state.scene);
      ClearDetectionCase();
      state.sweep_filter = 0;
      state.sweep_measured_only = false;
      state.sweep_report = std::move(report);
    } catch (const std::exception& error) {
      state.error = error.what();
    }
  };
  state.sweep_comparison.Poll();
  if (!state.sweep_output.empty() && !state.sweep_comparison.Running()) {
    const auto output = std::exchange(state.sweep_output, {});
    if (state.sweep_comparison.ExitCode() == 0) load(output / "report.json");
    else {
      const auto log = state.sweep_comparison.LogTail(1024);
      state.error = log.empty() ? "Unable to compare the two runs." : log;
    }
  }
  if (const auto chosen = state.sweep_report_picker.Poll()) {
    if (!chosen->error.empty()) state.error = chosen->error;
    else if (!chosen->path.empty()) load(chosen->path);
  }
  ImGui::BeginDisabled(!state.scene->official_labels || datasets.empty() || state.sweep_comparison.Running()
                       || state.sweep_report_picker.Active());
  if (ImGui::SmallButton(state.sweep_comparison.Running() ? "Comparing runs…" : "Compare completed runs")) {
    try {
      const auto model = state.model == DrivingCameraModel::PedestrianMasks ? state.model : DrivingCameraModel::PedestrianSweeps;
      const auto runs = FindDrivingSweepRuns(datasets.parent_path() / "live-perception", *state.scene, model);
      if (runs[0].empty() || runs[1].empty())
        throw std::runtime_error(std::string("Play from frame 1 to the end with YOLOX-s + CenterPoint and ") +
                                 DrivingCameraModelLabel(model) + ".");
      const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
      const auto folder = datasets.parent_path() / "detection-checks" /
        (std::to_string(stamp) + "-" + std::to_string(lidar_viewer::ProcessId()));
      fs::create_directories(folder);
      const auto output = folder / "sweep-comparison";
      state.sweep_comparison.StartCommand({PythonExecutable().u8string(), "-u",
          (ToolsDirectory() / "driving_fusion_ab.py").u8string(), state.scene->recording->manifest.u8string(),
          "--scene", state.scene->scene, "--baseline", runs[0].u8string(), "--candidate", runs[1].u8string(),
          "--output", output.u8string()}, folder / "run.log");
      state.sweep_output = output;
    } catch (const std::exception& error) {
      state.error = error.what();
    }
  }
  ImGui::EndDisabled();
  ImGui::SetItemTooltip("Compare single-scan fusion with the selected pedestrian recovery model.");
  SameLineIfFits("Open comparison…");
  ImGui::BeginDisabled(state.sweep_report_picker.Active() || state.sweep_comparison.Running());
  if (ImGui::SmallButton("Open comparison…")) state.sweep_report_picker.OpenFile(datasets.parent_path());
  ImGui::EndDisabled();
  ImGui::SetItemTooltip("Load a report from two causal runs on this recording.");
  if (state.sweep_report.is_null()) return;
  constexpr const char* filters[]{"Recovered detections", "New misses", "New false positives",
                                   "Removed false positives", "New ID changes", "Removed ID changes"};
  constexpr const char* events[]{"detection", "detection", "false_positive",
                                  "false_positive", "id_switch", "id_switch"};
  ImGui::SetNextItemWidth(-1.f);
  if (ImGui::Combo("##SweepChangeFilter", &state.sweep_filter, filters, IM_ARRAYSIZE(filters))) ClearDetectionCase();
  if (state.sweep_report.contains("measured_changes")) {
    if (ImGui::Checkbox("Measured only", &state.sweep_measured_only)) ClearDetectionCase();
    ImGui::SetItemTooltip("Compare tracks with a current sensor update in this frame.");
  }
  const bool masks = state.sweep_report.at("candidate_model") == "rfdetr_causal";
  ImGui::TextDisabled("Blue %s · Purple baseline · Amber label", masks ? "RF-DETR" : "sweeps");
  if (state.sweep_baseline && !state.case_status.empty()) ImGui::TextWrapped("%s", state.case_status.c_str());
  const auto* event = events[state.sweep_filter];
  const auto* outcome = state.sweep_filter % 2 ? "single_only" : masks ? "masks_only" : "sweeps_only";
  const auto visible = [&](const auto& item) {
    return item.value("event", "detection") == event && item.at("outcome") == outcome;
  };
  const auto& changes = state.sweep_report.at(state.sweep_measured_only ? "measured_changes" : "changes");
  if (std::none_of(changes.begin(), changes.end(), visible)) {
    ImGui::TextDisabled("No cases for this filter.");
    return;
  }
  if (!ImGui::BeginTable("##SweepChanges", 3, ImGuiTableFlags_RowBg | ImGuiTableFlags_ScrollY, {0.f, 156.f})) return;
  ImGui::TableSetupColumn("Frame");
  ImGui::TableSetupColumn("Class");
  ImGui::TableSetupColumn("LiDAR returns");
  ImGui::TableSetupScrollFreeze(0, 1);
  ImGui::TableHeadersRow();
  for (std::size_t i = 0; i < changes.size(); ++i) {
    const auto& item = changes[i];
    if (!visible(item)) continue;
    ImGui::PushID(static_cast<int>(i));
    ImGui::TableNextRow();
    ImGui::TableNextColumn();
    const auto label = std::to_string(item.at("scene_frame").get<std::size_t>());
    if (ImGui::Selectable(label.c_str(), false, ImGuiSelectableFlags_SpanAllColumns)) {
      try {
        InspectSweepChange(item);
      } catch (const std::exception& error) {
        state.error = error.what();
      }
    }
    ImGui::TableNextColumn();
    ImGui::TextUnformatted(item.at("kind").get_ref<const std::string&>().c_str());
    ImGui::TableNextColumn();
    if (item.contains("unscored_label")) {
      const auto& nearby = item.at("unscored_label");
      ImGui::TextDisabled("Unscored");
      ImGui::SetItemTooltip("%s · %.2f m between centers", nearby.at("class_name").get_ref<const std::string&>().c_str(),
                            nearby.at("distance_m").get<double>());
    } else if (item.at("lidar_points").is_null()) {
      ImGui::TextDisabled("—");
    } else {
      const bool from_scan = item.contains("lidar_points_source") && item.at("lidar_points_source") == "scan";
      ImGui::Text("%zu%s", item.at("lidar_points").get<std::size_t>(), from_scan ? " scan" : "");
      if (from_scan) ImGui::SetItemTooltip("Current scan returns inside the official 3D box.");
    }
    ImGui::PopID();
  }
  ImGui::EndTable();
}

void PollMaskFaultTest()
{
  auto& test = state.mask_fault;
  test.worker.Poll();
  if (test.pending.empty() || test.worker.Running()) return;
  const auto report = std::exchange(test.pending, {});
  try {
    const auto code = test.worker.ExitCode().value_or(1);
    if (code == 130) return;
    if (code != 0) {
      const auto log = test.worker.LogTail(1200);
      throw std::runtime_error(log.empty() ? "The camera fault comparison did not finish." : log);
    }
    std::ifstream input(report);
    auto result = nlohmann::json::parse(input);
    if (result.at("type") != "DrivingSensorFaultAB" || result.at("version") != 1 ||
        result.at("pipeline") != "driving_masks")
      throw std::runtime_error("Unexpected camera fault comparison result.");
    test.report = std::move(result);
    state.findings.reset();
    state.findings_error.clear();
  } catch (const std::exception& error) {
    test.error = error.what();
  }
}

void DrawMaskFaultTest(const fs::path& datasets)
{
  auto& test = state.mask_fault;
  const auto& scene = *state.scene;
  const auto channel = std::string(state.sensors.Channel());
  if (!ImGui::TreeNode("Sensor fault A/B")) return;
  ImGui::BeginDisabled(test.worker.Running());
  ImGui::BeginDisabled(channel.empty());
  ImGui::Checkbox("All cameras", &test.all_cameras);
  ImGui::EndDisabled();
  const auto selected_channel = test.all_cameras || channel.empty() ? "all" : channel;
  if (selected_channel != "all") ImGui::TextDisabled("Camera · %s", selected_channel.c_str());
  ImGui::SetNextItemWidth(90.f);
  ImGui::InputInt("Fault length (frames)", &test.frames, 0);
  test.frames = std::clamp(test.frames, 1, static_cast<int>(scene.frames.size() - state.cursor));
  ImGui::SetNextItemWidth(140.f);
  ImGui::SliderFloat("Yaw (°)", &test.yaw, -15.f, 15.f, "%+.1f°", ImGuiSliderFlags_AlwaysClamp);
  ImGui::TextDisabled("Fault frames %zu–%zu", state.cursor + 1, state.cursor + test.frames);
  ImGui::BeginDisabled(datasets.empty() || test.yaw == 0.f || state.replay.Running() || SettingUpModel());
  if (ImGui::Button("Run camera fault test")) {
    try {
      state.playing = false;
      StopLiveInference();
      const auto root = datasets.parent_path();
      const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
      const auto job = root / "sensor-fault-ab" / (std::to_string(stamp) + "-" + std::to_string(lidar_viewer::ProcessId()));
      fs::create_directories(job);
      const auto report = job / "result" / "summary.json";
      const auto script = ToolsDirectory() / "driving_mask_faults.py";
      test.worker.StartCommand({PythonExecutable().u8string(), "-u", script.u8string(), scene.recording->manifest.u8string(),
          "--scene", scene.scene, "--camera", selected_channel,
          "--first-frame", std::to_string(state.cursor + 1), "--frame-count", std::to_string(test.frames),
          "--yaw-deg", std::to_string(test.yaw), "--output", report.u8string(),
          "--python-root", lidar_viewer::ProjectResourcePath("python").u8string(),
          "--native-dir", lidar_viewer::ExecutablePath().parent_path().u8string(),
          "--detector-config", (lidar_viewer::UserConfigurationDirectory() / "detector.cfg").u8string(),
          "--inference-cache", (root / "driving-inference").u8string()}, job / "run.log");
      test.pending = report;
      test.report = nullptr;
      test.error.clear();
    } catch (const std::exception& error) { test.error = error.what(); }
  }
  ImGui::EndDisabled();
  ImGui::EndDisabled();
  if (test.worker.Running()) {
    const auto log = test.worker.LogTail(256);
    const auto end = log.find_last_not_of("\r\n");
    const auto newline = end == std::string::npos ? end : log.find_last_of("\r\n", end);
    const auto start = newline == std::string::npos ? 0 : newline + 1;
    const auto line = end == std::string::npos ? "Preparing comparison…" : log.substr(start, end - start + 1);
    ImGui::TextWrapped("%s", line.c_str());
    ImGui::BeginDisabled(test.worker.Stopping());
    if (ImGui::SmallButton("Cancel fault test")) test.worker.Cancel();
    ImGui::EndDisabled();
  } else if (!test.error.empty()) {
    ImGui::TextWrapped("%s", test.error.c_str());
  } else if (!test.report.is_null() && test.report.at("scene") == scene.scene &&
             test.report.at("manifest") == scene.recording->manifest.u8string()) {
    const auto& totals = test.report.at("totals");
    const auto first = test.report.at("first_frame").get<std::size_t>();
    const auto last = first + test.report.at("frame_count").get<std::size_t>() - 1;
    const auto& camera = test.report.at("camera").get_ref<const std::string&>();
    ImGui::TextDisabled("Frames %zu–%zu · %s · %+.1f°", first, last, camera == "all" ? "All cameras" : camera.c_str(),
                        test.report.at("yaw_deg").get<double>());
    ImGui::SetItemTooltip("Current measurements within 30 m of the vehicle.");
    if (ImGui::BeginTable("##MaskFaultMetrics", 4, ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingStretchProp)) {
      for (const auto& [title, weight] : {std::pair{"Input", 1.1f}, {"Misses", .9f}, {"False +", .9f}, {"ID changes", 1.2f}})
        ImGui::TableSetupColumn(title, ImGuiTableColumnFlags_WidthStretch, weight);
      ImGui::TableHeadersRow();
      for (const auto& [key, label] : {std::pair{"normal", "Normal"}, {"dropout", "Dropout"}, {"yaw", "Yaw"}}) {
        const auto& row = totals.at(key);
        ImGui::TableNextRow();
        ImGui::TableNextColumn();
        ImGui::TextUnformatted(label);
        for (const char* metric : {"missed", "false_positive", "id_switch"}) {
          ImGui::TableNextColumn();
          ImGui::Text("%zu", row.at(metric).get<std::size_t>());
        }
      }
      ImGui::EndTable();
    }
    if (test.report.at("cases").empty()) ImGui::TextDisabled("No new failure cases.");
    else if (ImGui::SmallButton("Open saved findings")) state.reveal_findings = true;
  }
  ImGui::TreePop();
}

void DrawSceneLabels(const fs::path& datasets)
{
  const auto& scene = *state.base_scene;
  const auto index = scene.frames.at(state.cursor);
  if (state.labels.valid()) {
    ImGui::TextDisabled("Preparing candidates…");
    return;
  }
  if (state.track_labels) {
    auto& editor = *state.track_labels;
    const auto& current = *state.scene;
    const bool active = editor.Matches(*current.recording, current.scene);
    const auto action = editor.Draw(active ? std::optional{current.frames.at(state.cursor)} : std::nullopt);
    if (action.close) {
      state.track_labels.reset();
      state.sensors.FocusReference();
      if (state.pin) {
        EndSceneChecks();
        state.panels.Open(PlaybackPanel::Analysis);
      }
      return;
    }
    if (action.frame) {
      const auto it = std::find(current.frames.begin(), current.frames.end(), *action.frame);
      if (it != current.frames.end()) SetPosition(static_cast<std::size_t>(it - current.frames.begin()));
    }
    if (action.focus) state.sensors.FocusReference(editor.selected);
    if (!action.camera.empty()) state.sensors.Select(FrameAt(state.cursor), action.camera);
    return;
  }
  if (SceneLabelEditorOpen()) {
    DrawSceneLabelEditor(*scene.recording, index);
    return;
  }
  if (const auto& annotations = state.sensors.SampleAnnotations()) {
    ImGui::SeparatorText("LiDAR sample");
    if (const auto& sample = state.sensors.Sample(); sample && !sample->name.empty())
      ImGui::TextWrapped("%s", sample->name.c_str());
    if (!annotations->error.empty()) ImGui::TextWrapped("%s", annotations->error.c_str());
    if (!annotations->boxes.empty()) ImGui::Checkbox("Show sample boxes", &state.show_sample_boxes);
    if (!annotations->point_labels.empty()) {
      ImGui::Checkbox("Color points by label", &state.show_sample_points);
      if (ImGui::TreeNode("Point classes")) {
        for (const auto& [id, count] : annotations->label_counts) {
          const auto found = std::find_if(annotations->class_names.begin(), annotations->class_names.end(),
                                         [id](const auto& item) { return item.first == id; });
          const auto name = found != annotations->class_names.end() ? found->second
                            : id < 0 ? "Unlabeled" : "Class " + std::to_string(id);
          ImGui::TextWrapped("%s  ·  %zu", name.c_str(), count);
        }
        ImGui::TreePop();
      }
    }
  }
  if (state.scene->official_labels) {
    ImGui::Checkbox("Show dataset labels", &state.show_reference);
    ImGui::SetItemTooltip("Display the official 3D boxes for the current frame.");
    if (state.show_reference && state.reference_checked && !state.reference) ImGui::TextDisabled("Unlabeled frame");
  }
  const auto& frame = scene.recording->frames.at(index);
  const auto candidates = state.replay.Directory().empty() ? fs::path{} : state.replay.Directory() / "labels";
  std::error_code status;
  const auto has_labels = [&](const fs::path& root) {
    return !root.empty() && fs::is_regular_file(SessionLabelDirectory(frame, root) / "scene.json", status);
  };
  const auto root = has_labels(candidates) ? candidates : LocalSessionLabels(*scene.recording);
  if (has_labels(root) && ImGui::SmallButton("Edit 3D boxes")) {
    state.playing = false;
    try {
      OpenSceneLabelEditor(scene.recording, index, root);
      state.error.clear();
    } catch (const std::exception& error) { state.error = error.what(); }
  }
  ImGui::SeparatorText("Auto-labeling");
  if (state.live_result && state.live_result->current_playback) {
    if (ImGui::Button("Label this frame")) {
      LabelFrame(state.live.Directory(), state.live.Model(), true, state.selected);
      return;
    }
  }
  if (state.replay.Complete()) {
    ImGui::BeginDisabled(TrackReviewBusy());
    if (PrimaryAction("Label recording")) {
      state.playing = false;
      state.error.clear();
      state.labels = std::async(std::launch::async,
          [run = state.replay.Directory(), source = *state.scene, preferred = state.selected] {
            return SceneTrackLabels::Load(source.recording, PrepareDrivingLabelCandidates(run, source), preferred);
          });
      ShowSceneLabels();
    }
    ImGui::EndDisabled();
    DrawPedestrianLabelGaps(datasets);
  } else if (state.replay.Running() || SettingUpModel()) {
    ImGui::TextDisabled("Preparing model results…");
  } else if (CanAnalyzePerception(*state.scene)) {
    if (PrimaryAction("Generate label candidates")) StartPerception();
  } else ImGui::TextWrapped("Choose a compatible detector in Models.");
}

void QueueComparisonModel(const fs::path& datasets);

void StartDifferenceScan(const fs::path& datasets, bool runs_finished = false)
{
  const auto other = state.difference_choice;
  if (!other || *other == state.model || !state.scene) return;
  auto& diff = state.run_diff;
  state.playing = false;
  StopLiveInference();
  ClearDetectionCase();
  diff.Clear();
  state.selected.clear();
  state.error.clear();
  state.show_reference = false;
  RefreshModels(datasets);
  std::vector<DrivingCameraModel> missing;
  for (const auto model : {state.model, *other}) {
    if (!SupportsDrivingModel(*state.scene, model)) throw std::runtime_error("Model unavailable for this recording.");
    if (state.completed_models.count(model)) continue;
    if (runs_finished) throw std::runtime_error("Could not reopen the completed model results.");
    if (!ModelInstalled(model)) {
      SetUpModel(model, ModelSetupGoal::Differences);
      return;
    }
    missing.push_back(model);
  }
  if (!missing.empty()) {
    SelectComparisonModel(datasets, std::nullopt);
    state.comparison_queue = std::move(missing);
    state.model_before_comparison = state.model;
    state.preparing_differences = true;
    QueueComparisonModel(datasets);
    return;
  }
  state.replay.Select(*state.scene, datasets.parent_path() / "driving-perception", state.model,
                      state.completed_models.at(state.model));
  state.result.reset();
  SelectComparisonModel(datasets, other, state.completed_models.at(*other));
  diff.Start(*state.scene, state.replay.Directory(), state.comparison_replay.Directory());
}

enum class DifferenceAction { Start, End, Closest, Loop };

void InspectDifference(std::size_t number, DifferenceAction action = DifferenceAction::Start)
{
  auto& diff = state.run_diff;
  const auto& item = diff.Intervals().at(number);
  // Pick the camera on the detection, even if the clip starts before it appears.
  const auto position = action == DifferenceAction::End ? item.last :
                        action == DifferenceAction::Closest ? item.closest : item.first;
  const auto clip = action == DifferenceAction::Loop ? item.Clip(state.scene->frames.size(), diff.context) : std::nullopt;
  const auto& frame = FrameAt(position);
  const auto index = state.scene->frames.at(position);
  const auto result = ReadDrivingFrameResult(item.only_a ? diff.first : diff.second, frame, index, false);
  if (!result) throw std::runtime_error("The selected frame is no longer available.");
  const auto target = std::find_if(result->objects.begin(), result->objects.end(), [&](const auto& object) {
    return object.box.id == item.track && object.box.label == item.label &&
           (!diff.observed_only || ObservedBox(object));
  });
  const auto* camera = target == result->objects.end() ? nullptr :
                       ProjectedCamera(frame, target->box, state.sensors.Channel());
  state.playing = false;
  StopLiveInference();
  SetPosition(clip ? clip->first : position, camera ? std::string_view(camera->channel) : std::string_view{});
  state.show_reference = state.show_sample_boxes = state.show_sample_points = false;
  diff.clip = clip;
  state.sensors.ShowScans();
  FocusDifference(item, true);
  diff.selected = number;
  diff.reveal = true;
}

void DrawDifferenceEvidence(const DifferenceInterval& item)
{
  if (state.cursor < item.first || state.cursor > item.last) {
    ImGui::TextDisabled("%s interval", state.cursor < item.first ? "Before" : "After");
    return;
  }
  const auto& a = state.result;
  const auto& b = state.comparison_result;
  if (!a || !b || item.track.empty()) {
    ImGui::TextDisabled("%s only", item.only_a ? "A" : "B");
    return;
  }
  const auto& objects = (item.only_a ? a : b)->objects;
  const auto hit = std::find_if(objects.begin(), objects.end(), [&](const DrivingObject& o) {
    return o.box.id == item.track && o.box.label == item.label;
  });
  if (hit == objects.end()) { ImGui::TextDisabled("Track unavailable"); return; }
  const auto* partner = state.run_diff.Partner(state.cursor, *a, *b, item.only_a, hit - objects.begin());
  const auto source = [](const DrivingObject* box) {
    if (!box) return "unmatched";
    if (box->interpolated) return "interpolated";
    if (box->coasting) return "predicted";
    if (box->backfilled) return "backfilled";
    return "observed";
  };
  const auto* other = partner && ObservedBox(*partner) ? "reassigned" : source(partner);
  ImGui::Text("A %s  ·  B %s", item.only_a ? source(&*hit) : other, item.only_a ? other : source(&*hit));
  if (partner) {
    const double gap = std::hypot(hit->ego_xy[0] - partner->ego_xy[0], hit->ego_xy[1] - partner->ego_xy[1]);
    ImGui::SetItemTooltip("With all tracks: A #%s and B #%s matched at %.2f m XY separation.",
      (item.only_a ? hit->box : partner->box).id.c_str(), (item.only_a ? partner->box : hit->box).id.c_str(), gap);
  } else {
    ImGui::SetItemTooltip("No one-to-one match for %s #%s within 2 m.", item.label.c_str(), item.track.c_str());
  }
}

void DrawDifferenceIntervals()
{
  auto& diff = state.run_diff;
  if (!diff.results) return;
  ImGui::PushID("RunIntervals");
  const float half = (ImGui::GetContentRegionAvail().x - ImGui::GetStyle().ItemSpacing.x) * .5f;
  bool changed = ImGui::Checkbox("Observed only", &diff.observed_only);
  ImGui::SetItemTooltip("Exclude predictions, interpolated and backfilled boxes from both runs before matching.");
  if (changed) {
    diff.selected.reset();
    diff.reveal = false;
  }
  const auto& intervals = diff.Intervals();
  SameLineIfFits("Any range   ");
  ImGui::SetNextItemWidth(-FLT_MIN);
  const auto range = diff.range_m ? "0–" + std::to_string(diff.range_m) + " m" : "Any range";
  if (ImGui::BeginCombo("##Range", range.c_str())) {
    for (const int metres : {0, 10, 20, 30, 50}) {
      const auto name = metres ? "0–" + std::to_string(metres) + " m" : "Any range";
      if (ImGui::Selectable(name.c_str(), diff.range_m == metres)) { diff.range_m = metres; changed = true; }
    }
    ImGui::EndCombo();
  }
  ImGui::SetItemTooltip("Keep the whole interval if the box center enters this XY range from the ego vehicle.");
  ImGui::SetNextItemWidth(half);
  changed |= ImGui::Combo("##Side", &diff.side, "Both runs\0A only\0B only\0");
  ImGui::SameLine();
  ImGui::SetNextItemWidth(-FLT_MIN);
  if (ImGui::BeginCombo("##Class", diff.label.empty() ? "All classes" : diff.label.c_str())) {
    if (ImGui::Selectable("All classes", diff.label.empty())) { diff.label.clear(); changed = true; }
    for (const auto& name : diff.results->classes)
      if (ImGui::Selectable(name.c_str(), name == diff.label)) { diff.label = name; changed = true; }
    ImGui::EndCombo();
  }
  ImGui::SetNextItemWidth(-FLT_MIN);
  changed |= ImGui::Combo("##Duration", &diff.duration, "Any duration\0At least 2 frames\0At least 5 frames\0Single frame\0At least 1 s\0At least 2 s\0");
  if (changed) {
    diff.clip.reset();
    diff.Filter();
    if (!diff.selected) { state.selected.clear(); ClearDetectionCase(); }
  }
  if (intervals.empty()) {
    ImGui::TextWrapped("No differences across %zu frames.", state.scene->frames.size());
    ImGui::PopID();
    return;
  }
  const auto& visible = diff.visible;
  ImGui::TextDisabled("%zu / %zu intervals", visible.size(), intervals.size());
  std::optional<std::size_t> inspect;
  const auto next = [&](bool forward) {
    const auto target = AdjacentIncident(visible, diff.selected, forward);
    const char* label = forward ? "Next" : "Prev";
    SameLineIfFits(label);
    ImGui::BeginDisabled(!target);
    if (ImGui::SmallButton(label) && target) inspect = *target;
    ImGui::EndDisabled();
  };
  next(false);
  next(true);
  if (visible.empty()) { ImGui::PopID(); return; }
  const auto row_height = ImGui::GetTextLineHeightWithSpacing();
  const auto rows = std::clamp(int(ImGui::GetContentRegionAvail().y / row_height) - 8, 3, 7);
  const float height = (float(std::min<std::size_t>(visible.size(), rows)) + 1.5f) * row_height;
  if (ImGui::BeginTable("##Differences", 3, ImGuiTableFlags_RowBg | ImGuiTableFlags_ScrollY, {0.f, height})) {
    ImGui::TableSetupScrollFreeze(0, 1);
    ImGui::TableSetupColumn("Frames", ImGuiTableColumnFlags_WidthStretch, 1.f);
    ImGui::TableSetupColumn("Only", ImGuiTableColumnFlags_WidthFixed, ImGui::CalcTextSize("Only").x);
    ImGui::TableSetupColumn("Object", ImGuiTableColumnFlags_WidthStretch, 1.55f);
    ImGui::TableHeadersRow();
    ImGuiListClipper clip;
    clip.Begin(static_cast<int>(visible.size()));
    if (diff.reveal && diff.selected) {
      auto it = std::lower_bound(visible.begin(), visible.end(), *diff.selected);
      if (it != visible.end()) clip.IncludeItemByIndex(static_cast<int>(it - visible.begin()));
    }
    while (clip.Step()) for (int i = clip.DisplayStart; i < clip.DisplayEnd; ++i) {
      const auto number = visible[i];
      const auto& row = intervals[number];
      auto range = std::to_string(row.first + 1);
      if (row.last != row.first) range += "–" + std::to_string(row.last + 1);
      ImGui::TableNextRow();
      ImGui::TableNextColumn();
      ImGui::PushID(i);
      if (ImGui::Selectable(range.c_str(), diff.selected == number, ImGuiSelectableFlags_SpanAllColumns))
        inspect = number;
      if (diff.selected == number && diff.reveal) ImGui::SetScrollHereY(.5f);
      if (ImGui::IsItemHovered())
        ImGui::SetTooltip("%s · %s %s%s · %zu frames\nClosest at frame %zu · %.1f m", row.only_a ? "A only" : "B only",
                          row.label.c_str(), row.track.empty() ? "" : "#", row.track.c_str(), row.last - row.first + 1,
                          row.closest + 1, row.closest_m);
      ImGui::PopID();
      ImGui::TableNextColumn();
      ImGui::TextUnformatted(row.only_a ? "A" : "B");
      ImGui::TableNextColumn();
      ImGui::TextUnformatted((row.label + (row.track.empty() ? "" : " #" + row.track)).c_str());
    }
    diff.reveal = false;
    ImGui::EndTable();
  }
  ImGui::PopID();
  if (inspect) InspectDifference(*inspect);
  if (diff.selected) {
    const auto& item = intervals[*diff.selected];
    const auto count = item.last - item.first + 1;
    DrawDifferenceEvidence(item);
    ImGui::TextDisabled("%zu %s", count, count == 1 ? "frame" : "frames");
    if (item.seconds > 0) {
      ImGui::SameLine();
      ImGui::TextDisabled("%.2f s", item.seconds);
    }
    if (!item.track.empty()) {
      SameLineIfFits("Isolate track   ");
      ImGui::Checkbox("Isolate track", &diff.isolate);
      ImGui::SetItemTooltip("Show only this track inside the selected interval. Outside it, both runs are visible.");
    }
    if (count > 1 && ImGui::SmallButton("Start##Difference")) InspectDifference(*diff.selected);
    char nearest[48];
    if (count > 1) std::snprintf(nearest, sizeof(nearest), "Closest %.1f m", item.closest_m);
    else std::snprintf(nearest, sizeof(nearest), "Frame %zu · %.1f m", item.closest + 1, item.closest_m);
    if (count > 1) SameLineIfFits(nearest);
    if (ImGui::SmallButton(nearest)) InspectDifference(*diff.selected, DifferenceAction::Closest);
    ImGui::SetItemTooltip("Go to frame %zu · minimum XY distance to the box center", item.closest + 1);
    if (count > 1) {
      SameLineIfFits("End");
      if (ImGui::SmallButton("End##Difference")) InspectDifference(*diff.selected, DifferenceAction::End);
    }
    if (const auto window = item.Clip(state.scene->frames.size(), diff.context)) {
      if (ImGui::SmallButton(diff.clip ? "Pause clip###DifferenceClip" : "Loop clip###DifferenceClip")) {
        if (diff.clip) diff.clip.reset();
        else InspectDifference(*diff.selected, DifferenceAction::Loop);
      }
      ImGui::SetItemTooltip("Repeat frames %zu–%zu with both saved runs. Space pauses the clip.",
                            window->first + 1, window->last + 1);
      if (count > 1) {
        SameLineIfFits("±2 frames   ");
        if (ImGui::Checkbox("±2 frames", &diff.context) && diff.clip)
          InspectDifference(*diff.selected, DifferenceAction::Loop);
        ImGui::SetItemTooltip("Include two frames before and after the difference when available.");
      } else {
        SameLineIfFits("Frames 0000–0000");
        ImGui::TextDisabled("Frames %zu–%zu", window->first + 1, window->last + 1);
      }
    }
  }
}

void DrawComparisonControls(const fs::path& datasets)
{
  auto& diff = state.run_diff;
  if (state.preparing_differences && state.replay.Running()) {
    ImGui::TextWrapped("Analyzing %s", DrivingCameraModelLabel(state.model));
    ImGui::ProgressBar(float(state.replay.Count()) / float(state.scene->frames.size()), {-1.f, 0.f});
    if (ImGui::SmallButton("Stop comparison")) state.replay.Cancel();
    return;
  }
  if (state.model_setup_goal == ModelSetupGoal::Differences && SettingUpModel()) {
    ImGui::TextWrapped("%s", state.model_setup->Progress().message.c_str());
    if (ImGui::SmallButton("Cancel setup")) { state.model_setup_goal.reset(); state.model_setup->Cancel(); }
    return;
  }
  if (!state.evaluation_fresh && !state.replay.Running()) RefreshModels(datasets);
  const bool busy = state.replay.Running() || SettingUpModel() || state.evaluator.Running();
  auto& choice = state.difference_choice;
  if (state.comparison_model) choice = state.comparison_model;
  if (choice == state.model) choice.reset();
  const auto pick = [&](bool a) {
    const std::optional<DrivingCameraModel> current = a ? std::optional{state.model} : choice;
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted(a ? "A" : "B");
    ImGui::SameLine();
    ImGui::SetNextItemWidth(-FLT_MIN);
    const auto* label_text = current ? DrivingCameraModelLabel(*current) : "Choose another model";
    if (!ImGui::BeginCombo(a ? "##RunA" : "##RunB", label_text, ImGuiComboFlags_HeightLarge)) {
      if (ImGui::CalcTextSize(label_text).x + ImGui::GetFrameHeight() + 12.f > ImGui::GetItemRectSize().x)
        ImGui::SetItemTooltip("%s", label_text);
      return;
    }
    if (!a && ImGui::Selectable("Overlay off", !choice)) {
      choice.reset();
      SelectComparisonModel(datasets, std::nullopt);
    }
    for (const bool saved : {true, false}) {
      for (const auto model : DrivingModels) {
        if (bool(state.completed_models.count(model)) != saved || !SupportsDrivingModel(*state.scene, model)) continue;
        if (!a && model == state.model) continue;
        const auto label = std::string(DrivingCameraModelLabel(model)) + (saved ? "  ·  Saved" : "");
        if (ImGui::Selectable(label.c_str(), current == model)) {
          StopLiveInference();
          ClearDetectionCase();
          if (a) {
            SelectDrivingModel(datasets, model);
            if (model == choice) choice.reset();
          } else {
            choice = model;
            SelectComparisonModel(datasets, saved ? choice : std::nullopt);
          }
        }
      }
    }
    ImGui::EndCombo();
  };
  ImGui::BeginDisabled(busy || diff.reading.valid());
  pick(true);
  pick(false);
  if (state.comparison_model && state.replay.Complete()) {
    ImGui::TextColored({.98f, .44f, .79f, 1.f}, "B · dashed boxes");
    SameLineIfFits("Swap models");
    if (ImGui::SmallButton("Swap models")) {
      StopLiveInference();
      const auto prior_model = state.model;
      const auto prior_run = state.replay.Directory();
      state.model = *state.comparison_model;
      state.replay.Select(*state.scene, datasets.parent_path() / "driving-perception", state.model,
                          state.comparison_replay.Directory());
      SelectComparisonModel(datasets, prior_model, prior_run);
      choice = prior_model;
      state.selected.clear();
      state.result.reset();
    }
  }
  ImGui::EndDisabled();
  if (!choice) return;
  if (diff.reading.valid()) {
    ImGui::ProgressBar(float(diff.work->done.load()) / float(state.scene->frames.size()), {-1.f, 0.f});
    if (ImGui::SmallButton("Stop scan")) diff.Clear();
    return;
  }
  if (!diff.error.empty()) ImGui::TextWrapped("%s", diff.error.c_str());
  if (diff.results) { DrawDifferenceIntervals(); return; }
  const bool saved = state.completed_models.count(state.model) && state.completed_models.count(*choice);
  ImGui::BeginDisabled(busy || (!saved && !CanAnalyzePerception(*state.scene)));
  const bool compare = PrimaryAction(saved ? "Find differences" : "Run and compare");
  ImGui::SetItemTooltip("Match same-class boxes within 2 m in XY. No dataset labels or accuracy scores. Only missing runs are analyzed.");
  ImGui::EndDisabled();
  if (compare) StartDifferenceScan(datasets);
  if (!saved && !CanAnalyzePerception(*state.scene))
    ImGui::TextWrapped("Requires a LiDAR scan per frame and synchronized camera data.");
}

void DrawSceneComparisons(const fs::path& datasets)
{
  ImGui::SeparatorText("Recording comparison");
  DrawComparisonControls(datasets);
  if (state.scene->official_labels || !state.sweep_report.is_null()) {
    ImGui::SeparatorText("Pedestrian comparison");
    DrawSweepReview(datasets);
  }
  const auto index = state.base_scene->frames.at(state.cursor);
  const auto& recording = state.base_scene->recording;
  const bool masks = state.model == DrivingCameraModel::PedestrianMasks;
  const bool faults = masks ? state.scene->official_labels && CanAnalyzePerception(*state.scene) :
                              CanRunSensorFaultAB(*recording, index);
  if (!faults) return;
  ImGui::SeparatorText("Sensor fault test");
  if (masks) {
    DrawMaskFaultTest(datasets);
    return;
  }
  ImGui::BeginDisabled(state.replay.Running() || SettingUpModel());
  if (ImGui::Button("Sensor fault A/B")) {
    state.playing = false;
    const auto preset = state.model == DrivingCameraModel::DetailMini ? SensorFaultPreset::Detail :
                        state.model == DrivingCameraModel::TwoSweepMini ? SensorFaultPreset::TwoSweep :
                        state.model == DrivingCameraModel::OfflineMini ? SensorFaultPreset::MiniOffline :
                        state.model == DrivingCameraModel::VehicleMini ? SensorFaultPreset::MiniVehicle :
                        SensorFaultPreset::Auto;
    OpenSensorFaultAB(recording, index, preset);
  }
  ImGui::SetItemTooltip("Compare the current run with camera dropout, a calibration yaw error or latency.");
  ImGui::EndDisabled();
}

void SelectPanel(PlaybackPanel next);

void DrawAnalysisWorkspace(const fs::path& datasets)
{
  PollMaskFaultTest();
  if (state.scene->paired_frames || HasLidarEvaluation(*state.scene)) {
    if (ImGui::Button("Evaluation")) {
      OpenSceneTool(PlaybackPanel::Evaluation);
      return;
    }
    ImGui::SetItemTooltip("Evaluate models across the recording");
    SameLineIfFits("Tracks & tests");
  }
  if (ImGui::Button("Tracks & tests")) RequestCommands(CommandGroup::Analysis);
  ImGui::SetItemTooltip("Tracking, benchmarks, sensor faults and label files");
  const bool reveal_findings = std::exchange(state.reveal_findings, false);
  if (reveal_findings) state.check_tab = CheckTab::Failures;
  if (std::exchange(state.reveal_road_review, false)) state.check_tab = CheckTab::Road;
  struct Task { const char* title; std::optional<CheckTab> check; const char* help; };
  constexpr Task tasks[]{
    {"Models", {}, "Set up detectors and compare this frame"},
    {"Failures", CheckTab::Failures, "Find false positives, misses and ID changes"},
    {"Labels", CheckTab::Labels, "Inspect and approve 3D boxes"},
    {"Compare", CheckTab::Compare, "Compare saved runs and test sensor faults"},
    {"Road", CheckTab::Road, "Inspect road observations"}
  };
  const bool paired = state.scene->paired_frames;
  const auto active = state.panels.Checking() ? std::optional{state.check_tab} : std::nullopt;
  const auto available = [&](const Task& task) {
    return paired || (!task.check && HasLidarPerceptionInput(*state.scene)) ||
           task.check == CheckTab::Labels || task.check == CheckTab::Failures;
  };
  const auto choose = [&](const Task& task) {
    if (active == task.check) return;
    if (!task.check) {
      SelectPanel(PlaybackPanel::Analysis);
      return;
    }
    if (!active) SelectPanel(PlaybackPanel::Review);
    state.run_diff.clip.reset();
    state.check_tab = *task.check;
    state.show_reference = state.show_sample_boxes = state.show_sample_points = false;
    state.sensors.FocusReference();
    state.sensors.FocusPedestrianLabelGap();
    ClearDetectionCase();
  };
  float required = 0.f;
  const char* title = "Analysis";
  for (const auto& task : tasks) if (available(task)) {
    required += ImGui::CalcTextSize(task.title).x + 7.f;
    if (task.check == active) title = task.title;
  }
  if (ImGui::GetContentRegionAvail().x >= required - 3.f) {
    ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, {2.f, ImGui::GetStyle().FramePadding.y});
    bool first = true;
    for (const auto& task : tasks) if (available(task)) {
      if (!first) ImGui::SameLine(0.f, 3.f);
      first = false;
      if (task.check == active) ImGui::PushStyleColor(ImGuiCol_Button, ImGui::GetStyleColorVec4(ImGuiCol_HeaderActive));
      if (ImGui::Button(task.title)) choose(task);
      if (task.check == active) ImGui::PopStyleColor();
      ImGui::SetItemTooltip("%s", task.help);
    }
    ImGui::PopStyleVar();
  } else {
    ImGui::SetNextItemWidth(-1.f);
    if (ImGui::BeginCombo("##AnalysisTask", title)) {
      for (const auto& task : tasks) if (available(task)) {
        if (ImGui::Selectable(task.title, task.check == active)) choose(task);
        ImGui::SetItemTooltip("%s", task.help);
      }
      ImGui::EndCombo();
    }
  }
  ImGui::Separator();
  if (!state.panels.Checking()) {
    if (ImGui::BeginChild("##ModelControls", {0.f, 0.f})) DrawAnalysisPanel(datasets);
    ImGui::EndChild();
    return;
  }
  const char* id = state.check_tab == CheckTab::Failures ? "##Failures" : state.check_tab == CheckTab::Labels ? "##Labels" :
                   state.check_tab == CheckTab::Compare ? "##Comparisons" : "##Road";
  const bool visible = ImGui::BeginChild(id, {0.f, 0.f});
  struct EndChild { ~EndChild() { ImGui::EndChild(); } } end_checks;
  if (!visible) return;
  switch (state.check_tab) {
    case CheckTab::Failures:
      DrawDetectionChecks(datasets);
      if (reveal_findings) ImGui::SetNextItemOpen(true);
      if (ImGui::TreeNode("Saved findings")) {
        DrawSceneFindings(datasets);
        ImGui::TreePop();
      }
      break;
    case CheckTab::Labels:
      DrawSceneLabels(datasets);
      break;
    case CheckTab::Compare:
      DrawSceneComparisons(datasets);
      break;
    case CheckTab::Road:
      state.road.DrawOverlays(state.sensors.Channel());
      if (const auto next = state.road.DrawReview(*state.scene, state.cursor, state.sensors.Channel(), state.sensors.Details())) {
        state.playing = false;
        state.selected.clear();
        SetPosition(*next);
      }
      break;
  }
}

void DrawViewOptions()
{
  if (state.sensors.IsScene3D()) {
    const bool ready = CanRunSceneCommand(SceneCommand::Alpamayo);
    ImGui::BeginDisabled(!ready);
    if (ImGui::Button("Plan with Alpamayo")) RunSceneCommand(SceneCommand::Alpamayo);
    ImGui::EndDisabled();
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
      ImGui::SetTooltip("%s", ready ? "Predict a path using this frame and its history" :
        state.alpamayo.Running() ? "Planning…" : "This frame needs a synchronized ego pose.");
    ImGui::Separator();
  }
  if (state.scene->paired_frames) state.sensors.DrawDetailControls();
  if (const auto& profile = state.calibration.Active())
    ImGui::TextWrapped("TF profile · %s", profile->name.c_str());
}

const char* ActiveSceneToolLabel()
{
  if (state.panels.Current() == PlaybackPanel::Calibration) return "Calibration";
  if (state.panels.Current() == PlaybackPanel::Evaluation) return "Evaluation";
  return nullptr;
}

bool DrawPerceptionStatus(float header_space = -1.f)
{
  const bool checking = state.panels.AllowReviewLayers(state.playing);
  std::string status;
  bool inference = false;
  if (const auto* item = SelectedDifference()) {
    status = state.run_diff.clip ? "Saved A/B · Loop" : "Saved A/B";
    if (state.run_diff.observed_only) status += " · Observed";
    if (state.cursor < item->first) status += " · Before";
    else if (state.cursor > item->last) status += " · After";
    else status += item->only_a ? " · A only" : " · B only";
  } else if (checking && state.check_tab == CheckTab::Labels && state.track_labels &&
      state.track_labels->Matches(*state.scene->recording, state.scene->scene)) {
    status = state.track_labels->dirty ? "Label edits · Unsaved" : "Label candidates";
  } else if (checking && state.selected_incident && !state.checked_result) {
    status = "No result for this frame";
  } else if (checking && state.checked_result) {
    if (state.selected_incident) {
      const auto& incident = state.detection_incidents->at(*state.selected_incident);
      const auto& item = incident.frames.front();
      status = state.cursor < incident.First() ? "Before" : state.cursor > incident.Last() ? "After" :
               item.kind == DetectionCaseKind::FalsePositive ? "False positive" :
               item.kind == DetectionCaseKind::Missed ? "Missed" : "ID change";
      status += " · " + item.label + " · Saved";
    } else status = state.sensor_fault_case ? "Sensor fault comparison" : "Pedestrian comparison";
  } else if (state.replay.Running()) {
    status = "Analyzing " + std::to_string(state.replay.Count()) + " / " + std::to_string(state.scene->frames.size());
  } else if (InspectingSavedAnalysis() && state.replay.Count() && !(state.live_active && state.live_result)) {
    status = state.replay.HasFrame(state.scene->frames.at(state.cursor)) ? "Saved analysis" : "No saved result";
  } else if (!checking && state.pin && state.pin->view == FrameView::A) {
    status = state.infer_once ? "Running B…" : "Pinned frame " + std::to_string(state.cursor + 1);
  } else if (state.live_active) {
    status = state.live.Running() ? "Processing frame " + std::to_string(state.cursor + 1) : "Inference stopped";
    if (state.live_result) {
      inference = true;
      status = state.playing && state.processing_frame ? "Processing frame " + std::to_string(*state.processing_frame + 1)
                                                      : state.pin ? "Result B" : "Inference";
      if (state.live_result->camera_views_skipped)
        status += state.live_result->camera_views ? " · camera skipped" : " · LiDAR only";
    }
  } else if (SettingUpModel()) status = "Installing model…";
  const auto append = [&](const char* text) {
    if (!status.empty()) status += " · ";
    status += text;
  };
  if (!checking && inference) {
    if (!state.playing || !state.processing_frame) {
      char duration[32];
      const auto ms = state.live_result->processing_ms;
      if (ms >= 1000.) std::snprintf(duration, sizeof(duration), "%.1f s", ms / 1000.);
      else std::snprintf(duration, sizeof(duration), "%.0f ms", ms);
      append(duration);
    }
    if (!state.live_result->road_status.empty()) append(state.live_result->road_status.c_str());
  }
  if (checking && state.check_tab == CheckTab::Labels &&
      SceneLabelBoxes(*state.base_scene->recording, state.scene->frames.at(state.cursor))) append("3D box editor");
  else if (checking && state.show_reference && state.scene->official_labels)
    append(state.reference_checked && !state.reference ? "Unlabeled frame" : "Dataset labels");
  if (checking && state.show_sample_boxes) append("Sample boxes");
  if (checking && state.show_sample_points) append("Point labels");
  if (state.alpamayo.Running() && !state.alpamayo.Stopping()) append("Planning with Alpamayo…");
  const bool detached = checking && (state.panels.Current() != PlaybackPanel::Review || state.sidebar_hidden);
  if (status.empty() && !detached) return false;
  const float gap = ImGui::GetFontSize();
  const float close_width = ImGui::GetFrameHeight();
  if (detached && status.empty()) status = "Analysis";
  const float chip = detached ? close_width + 2.f * ImGui::GetStyle().FramePadding.x + 2.f : 0.f;
  if (header_space >= 0.f) {
    if (inference && !checking && ImGui::CalcTextSize(status.c_str()).x + gap > header_space &&
        !state.live_result->camera_views_skipped && state.live_result->road_status.empty() && !state.alpamayo.Running())
      status = state.playing && state.processing_frame ? "Processing…" : "Inference";
    if (ImGui::CalcTextSize(status.c_str()).x + gap + chip > header_space)
      return state.pin && !checking && !state.alpamayo.Running() && !state.replay.Running() &&
             (!state.live_result || (!state.live_result->camera_views_skipped && state.live_result->road_status.empty()));
    ImGui::SameLine(0.f, gap);
    ImGui::AlignTextToFramePadding();
  }
  if (detached) {
    const float width = std::min(ImGui::CalcTextSize(status.c_str()).x + 2.f * ImGui::GetStyle().FramePadding.x,
                                 ImGui::GetContentRegionAvail().x - close_width - 2.f);
    if (ImGui::Button((status + "###BackToChecks").c_str(), {std::max(1.f, width), 0.f})) {
      state.sidebar_hidden = false;
      if (state.panels.Current() != PlaybackPanel::Review) SelectPanel(PlaybackPanel::Review);
    }
    ImGui::SetItemTooltip("%s\nReturn to Analysis", status.c_str());
    ImGui::SameLine(0.f, 2.f);
    if (ImGui::Button("##EndChecks", {close_width, close_width})) EndSceneChecks();
    const auto lo = ImGui::GetItemRectMin(), hi = ImGui::GetItemRectMax();
    const float inset = close_width * .33f;
    const auto color = ImGui::GetColorU32(ImGuiCol_Text);
    auto* draw = ImGui::GetWindowDrawList();
    draw->AddLine({lo.x + inset, lo.y + inset}, {hi.x - inset, hi.y - inset}, color, 1.5f);
    draw->AddLine({lo.x + inset, hi.y - inset}, {hi.x - inset, lo.y + inset}, color, 1.5f);
    ImGui::SetItemTooltip("Hide analysis overlays");
    return true;
  }
  ImGui::PushStyleColor(ImGuiCol_Text, ImGui::GetStyleColorVec4(inference ? ImGuiCol_CheckMark : ImGuiCol_TextDisabled));
  ImGui::TextWrapped("%s", status.c_str());
  ImGui::PopStyleColor();
  if (inference) ImGui::SetItemTooltip("Displayed frame · %zu cameras · %zu skipped · %.0f ms",
                                       state.live_result->camera_views, state.live_result->camera_views_skipped,
                                       state.live_result->processing_ms);
  return true;
}

void DrawSceneLayout(float width)
{
  const auto panel = state.panels.Current();
  if (const auto* tool = ActiveSceneToolLabel()) {
    ImGui::AlignTextToFramePadding();
    ImGui::TextDisabled("%s", tool);
    ImGui::SameLine();
    if (ImGui::Button("Close")) state.panels.Close();
    return;
  }
  const auto& scene = *state.scene;
  if (scene.images && scene.scans) {
    if (state.sensors.DrawLayoutControls(FrameAt(state.cursor), std::max(5.f * ImGui::GetFontSize(), width))) {
      SaveRecentRecording();
      if (panel == PlaybackPanel::Map || (panel == PlaybackPanel::Camera && !state.sensors.CameraVisible()) ||
          (panel == PlaybackPanel::LiDAR && !state.sensors.LidarVisible())) {
        state.sensors.CloseSensorTools();
        state.panels.Close();
      }
    }
  }
}

void PollAlpamayo()
{
  auto& job = state.alpamayo;
  job.Poll();
  if (!state.alpamayo_output.empty() && !job.Running()) {
    try {
      if (job.ExitCode() != 0) {
        const auto log = job.LogTail();
        const auto marker = log.rfind("Alpamayo: ");
        throw std::runtime_error(marker == std::string::npos ? "Alpamayo did not complete. See the run log." :
                                 log.substr(marker + 10, log.find_first_of("\r\n", marker) - marker - 10));
      }
      state.alpamayo_plan = ReadAlpamayoPlan(state.alpamayo_output, FrameAt(state.cursor));
      state.alpamayo_status.clear();
    } catch (const std::exception& error) {
      state.alpamayo_status = error.what();
    }
    state.alpamayo_output.clear();
  }
}

void StartAlpamayo(const fs::path& datasets)
{
  state.playing = false;
  if (ActiveSceneToolLabel()) state.panels.Close();
  state.alpamayo_plan.reset();
  state.alpamayo_status.clear();
  try {
    const auto index = state.scene->frames.at(state.cursor);
    const auto input = PrepareAlpamayoInput(*state.base_scene->recording, index);
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto directory = datasets.parent_path() / "alpamayo" /
                           (std::to_string(stamp) + "-" + std::to_string(lidar_viewer::ProcessId()));
    fs::create_directories(directory);
    const auto request = directory / "request.json";
    const auto output = directory / "result.json";
    lidar_viewer::settings::AtomicWriteText(request, input.dump() + "\n");
#ifdef _WIN32
    const auto* configured = _wgetenv(L"PERCEPTION_ALPAMAYO_PYTHON");
#else
    const auto* configured = std::getenv("PERCEPTION_ALPAMAYO_PYTHON");
#endif
    const auto python = configured && *configured ? fs::path(configured) : PythonExecutable();
    state.alpamayo.StartCommand({python.u8string(), "-u", (ToolsDirectory() / "alpamayo_plan.py").u8string(),
                                request.u8string(), output.u8string()}, directory / "run.log");
    state.alpamayo_output = output;
  } catch (const std::exception& error) {
    state.alpamayo_status = error.what();
  }
}

void PrepareSceneMap();

void DrawPerceptionCanvas(bool sensors_only = false)
{
  const auto& scene = *state.scene;
  const auto index = scene.frames.at(state.cursor);
  if (state.sensors.IsScene3D() && !state.alpamayo_status.empty())
    ImGui::TextWrapped("%s", state.alpamayo_status.c_str());
  const bool reviewing = state.panels.AllowReviewLayers(state.playing);
  const bool comparing_sweeps = reviewing && state.sweep_baseline.has_value();
  const bool checked = reviewing && (state.selected_incident.has_value() || comparing_sweeps);
  if (!checked && state.live_active && !state.live_result && state.live.HasFrame(index))
    state.live_result = state.live.Frame(FrameAt(state.cursor), index);
  const bool editing = reviewing && state.check_tab == CheckTab::Labels && state.track_labels &&
                       state.track_labels->Matches(*scene.recording, scene.scene);
  const bool saved = !editing && !checked && !state.live_result && InspectingSavedAnalysis();
  if (saved) ReadSavedAnalysisResults();
  const auto* prediction = checked ? (state.checked_result ? &*state.checked_result : nullptr)
                         : state.live_result ? &*state.live_result
                         : saved && state.result ? &*state.result : nullptr;
  const DrivingFrameResult* pinned_overlay = nullptr;
  if (state.pin && !reviewing && !sensors_only) {
    const auto& pin = *state.pin;
    if (pin.view == FrameView::A) prediction = &pin.first;
    else if (pin.view == FrameView::Overlay) pinned_overlay = &pin.first;
    else if (pin.view == FrameView::Differences && pin.differences) {
      prediction = &pin.differences->b;
      pinned_overlay = &pin.differences->a;
    }
  }
  const std::string_view reference_id = comparing_sweeps ? state.sweep_reference : checked
    ? state.detection_incidents->at(*state.selected_incident).At(state.cursor).reference : std::string_view{};
  const bool use_reference = !editing && reviewing && (state.show_reference || !reference_id.empty());
  if (use_reference && !state.reference_checked) {
    state.reference_checked = true;
    state.reference = ReadSceneReference(FrameAt(state.cursor));
  }
  const bool road_review = reviewing && !checked && state.check_tab == CheckTab::Road;
  if (road_review) state.road.UpdateFrame(scene, state.cursor, state.sensors.Channel());
  const auto* road = road_review ? state.road.Layer() :
                     !reviewing && prediction && prediction->current_playback ? prediction->road.get() : nullptr;
  std::vector<ReviewBox> case_reference;
  const auto* reference = use_reference && state.reference ? &*state.reference : nullptr;
  if (reference && checked && !state.show_reference) {
    std::copy_if(reference->begin(), reference->end(), std::back_inserter(case_reference),
                 [&](const auto& box) { return box.id == reference_id; });
    reference = case_reference.empty() ? nullptr : &case_reference;
  }
  state.sensors.ShowPointLabels(reviewing && state.show_sample_points);
  std::vector<ReviewBox> sample_boxes;
  const auto& annotations = state.sensors.SampleAnnotations();
  if (reviewing && state.show_sample_boxes && annotations && !annotations->boxes.empty() && !checked) {
    if (reference) sample_boxes = *reference;
    for (std::size_t i = 0; i < annotations->boxes.size(); ++i) {
      const auto& box = annotations->boxes[i];
      const double half_yaw = box.yaw_deg * 3.14159265358979323846 / 360.;
      sample_boxes.push_back({"sample-" + std::to_string(i + 1), box.class_name,
        {box.center.x, box.center.y, box.center.z}, {box.size.x, box.size.y, box.size.z},
        {0., 0., std::sin(half_yaw), std::cos(half_yaw)}, box.yaw_deg});
    }
    if (!sample_boxes.empty()) reference = &sample_boxes;
  }
  std::vector<ReviewBox> edited_boxes;
  if (editing) {
    state.track_labels->Boxes(index, edited_boxes);
    reference = &edited_boxes;
    prediction = nullptr;
    road = nullptr;
  } else if (reviewing && state.check_tab == CheckTab::Labels) {
    if (const auto* edits = SceneLabelBoxes(*state.base_scene->recording, index)) {
      std::copy_if(edits->begin(), edits->end(), std::back_inserter(edited_boxes),
                   [](const auto& box) { return box.state != ReviewBox::State::Rejected; });
      reference = &edited_boxes;
    }
  }
  bool map_prepared = state.panels.Current() == PlaybackPanel::Map && !state.sidebar_hidden && state.mapping;
  std::optional<std::size_t> picked_scan;
  const auto prepare_map = [&] {
    if (map_prepared) return;
    PrepareSceneMap();
    map_prepared = true;
  };
  const SceneMapPanels map{
    [&] {
      prepare_map();
      return state.mapping->HasSceneOutput();
    },
    [&] {
      prepare_map();
      picked_scan = state.mapping->DrawSceneResult(ImGui::GetFontSize() / 13.f);
    }
  };
  const auto* overlay = editing ? nullptr : comparing_sweeps ? &*state.sweep_baseline :
                        saved && state.comparison_result ? &*state.comparison_result : pinned_overlay;
  const auto& diff = state.run_diff;
  const bool comparing_runs = saved && state.check_tab == CheckTab::Compare && diff.results;
  if (comparing_runs && diff.observed_only) {
    prediction = state.run_diff.observed_a.View(prediction, index);
    overlay = state.run_diff.observed_b.View(overlay, index);
  }
  std::optional<DrivingFrameResult> isolated;
  if (comparing_runs && diff.isolate && diff.selected) {
    const auto& item = diff.Intervals().at(*diff.selected);
    if (!item.track.empty() && item.first <= state.cursor && state.cursor <= item.last) {
      const auto* source = item.only_a ? prediction : overlay;
      if (source) {
        isolated.emplace();
        for (const auto& object : source->objects)
          if (object.box.id == item.track && object.box.label == item.label) isolated->objects.push_back(object);
        prediction = item.only_a ? &*isolated : nullptr;
        overlay = item.only_a ? nullptr : &*isolated;
      }
    }
  }
  state.sensors.Draw(FrameAt(state.cursor), index, prediction,
                     state.selected, reference, overlay, road,
                     state.cursor ? &FrameAt(state.cursor - 1) : nullptr,
                     state.alpamayo_plan ? &*state.alpamayo_plan : nullptr, sensors_only,
                     !state.playing && !sensors_only && scene.CanMap() ? &map : nullptr,
                     state.show_road_mask && !state.sidebar_hidden && state.panels.Current() == PlaybackPanel::Analysis, editing);
  if (picked_scan && *picked_scan > 0 && *picked_scan <= state.mapping_positions.size()) {
    state.playing = false;
    SetPosition(state.mapping_positions[*picked_scan - 1]);
  }
  if (const auto pick = state.sensors.TakeRoadPick()) {
    state.playing = false;
    ClearDetectionCase();
    state.road.Pick(pick);
    state.sensors.CloseSensorTools();
    state.sidebar_hidden = false;
    state.panels.Open(PlaybackPanel::Review);
    state.reveal_road_review = true;
  }
}

void PrepareSceneMap()
{
  const auto& scene = *state.base_scene;
  if (!state.mapping) state.mapping = std::make_unique<lidar_viewer::MappingWorkspace>();
  if (state.mapping_frames.empty()) {
    std::vector<FrameHandle> frames;
    std::vector<std::size_t> positions;
    for (std::size_t i = 0; i < scene.frames.size(); ++i) {
      const auto& frame = scene.recording->frames.at(scene.frames[i]);
      if (!HasDrivingScan(frame)) continue;
      frames.push_back(MakeLidarFrame(frame));
      positions.push_back(i);
    }
    if (frames.size() < 2) throw std::runtime_error("This recording needs at least two local LiDAR scans.");
    AttachPreparedMotion(*scene.recording, scene.recording->frames.at(scene.frames[positions.front()]), frames);
    state.mapping_frames = std::move(frames);
    state.mapping_positions = std::move(positions);
  }
  const auto scan = std::lower_bound(state.mapping_positions.begin(), state.mapping_positions.end(), state.cursor);
  const auto cursor = scan != state.mapping_positions.end() && *scan == state.cursor
    ? std::size_t(scan - state.mapping_positions.begin()) + 1 : 0;
  state.mapping->PrepareScene({state.mapping_revision, 0, state.mapping_frames.size(), cursor,
                              scene.recording->manifest, scene.title});
}

void DrawCalibration(const fs::path& datasets);
void DrawEvaluation(const fs::path& datasets);

struct SceneChild {
  ~SceneChild() { ImGui::EndChild(); }
};

void DrawRailIcon(PlaybackPanel panel, ImVec2 origin, float size, ImU32 color)
{
  auto* draw = ImGui::GetWindowDrawList();
  const float stroke = size / 13.f;
  const auto p = [&](float x, float y) { return ImVec2{origin.x + size * x, origin.y + size * y}; };
  const auto line = [&](float a, float b, float c, float d) { draw->AddLine(p(a,b), p(c,d), color, stroke); };
  switch (panel) {
    case PlaybackPanel::Camera:
      draw->AddRect(p(.06f,.25f), p(.94f,.86f), color, size * .11f, 0, stroke);
      draw->AddCircle(p(.50f,.55f), size * .18f, color, 20, stroke);
      line(.31f,.22f,.36f,.12f); line(.36f,.12f,.64f,.12f); line(.64f,.12f,.69f,.22f);
      break;
    case PlaybackPanel::Map:
      for (float y : {.13f, .75f}) {
        line(.08f,y,.36f,y+.12f); line(.36f,y+.12f,.64f,y); line(.64f,y,.92f,y+.12f);
      }
      line(.08f,.13f,.08f,.75f); line(.36f,.25f,.36f,.87f);
      line(.64f,.13f,.64f,.75f); line(.92f,.25f,.92f,.87f);
      break;
    case PlaybackPanel::Analysis:
      line(.10f,.88f,.90f,.88f);
      for (const auto& bar : {ImVec2{.20f,.48f}, ImVec2{.50f,.12f}, ImVec2{.80f,.30f}})
        draw->AddRectFilled(p(bar.x-.08f,bar.y), p(bar.x+.08f,.75f), color, 1.f);
      break;
    case PlaybackPanel::Calibration:
      draw->AddCircle(p(.5f,.5f), size * .32f, color, 24, stroke);
      for (float edge : {.05f, .95f}) {
        const float inner = .5f + (edge - .5f) * .36f;
        line(edge,.5f,inner,.5f);
        line(.5f,edge,.5f,inner);
      }
      break;
    default:
      using lidar_viewer::UiIcon;
      const auto icon = panel == PlaybackPanel::LiDAR ? UiIcon::Cloud : UiIcon::Eye;
      lidar_viewer::DrawUiIcon(draw, icon, origin, size, color);
      break;
  }
}

void SelectPanel(PlaybackPanel next)
{
  const auto current = state.panels.Current();
  auto& sensors = state.sensors;
  if (current == PlaybackPanel::LiDAR) sensors.CloseSensorTools();
  if (current == next) {
    if (current == PlaybackPanel::Review) EndSceneChecks();
    else state.panels.Close();
    return;
  }
  if ((next == PlaybackPanel::Review && !state.panels.Checking()) || next == PlaybackPanel::Map) state.pin.reset();
  state.run_diff.clip.reset();
  if (next == PlaybackPanel::Analysis || next == PlaybackPanel::Map) EndSceneChecks();
  state.panels.Open(next);
  const auto& frame = FrameAt(state.cursor);
  if (next == PlaybackPanel::Camera) sensors.OpenCameraTools(frame);
  if (next == PlaybackPanel::Map) {
    state.playing = false;
    sensors.OpenMapTools(frame);
  }
  if (next == PlaybackPanel::LiDAR) sensors.OpenLidarTools(frame);
  if (next == PlaybackPanel::Review || next == PlaybackPanel::Analysis) sensors.ShowScans();
  if (next == PlaybackPanel::Review) {
    state.playing = false;
    state.reveal_incident = state.selected_incident.has_value();
  }
}

void ToggleSceneSidebar()
{
  state.sidebar_hidden = !state.sidebar_hidden;
  if (state.sidebar_hidden) state.sensors.CloseSensorTools();
}

void DrawSidebarToggle(bool collapsed, float height)
{
  const float room = ImGui::GetContentRegionAvail().y - height - 1.f;
  if (room > 0.f) ImGui::SetCursorPosY(ImGui::GetCursorPosY() + room);
  ImGui::PushStyleColor(ImGuiCol_Button, ImVec4{});
  const bool click = ImGui::Button("##ToggleSidebar", {-1.f, height});
  ImGui::PopStyleColor();
  const auto lo = ImGui::GetItemRectMin(), hi = ImGui::GetItemRectMax();
  auto* draw = ImGui::GetWindowDrawList();
  if (!collapsed) draw->AddLine(lo, {hi.x, lo.y}, ImGui::GetColorU32(ImGuiCol_Separator));
  const auto ink = ImGui::GetColorU32(ImGui::IsItemHovered() ? ImGuiCol_Text : ImGuiCol_TextDisabled);
  const float r = std::round(ImGui::GetFontSize() * .28f);
  const float cy = std::floor((lo.y + hi.y) * .5f);
  const float dx = (collapsed ? 1.f : -1.f) * r * .5f;
  for (float offset : {-0.7f, 0.7f}) {
    const float cx = std::floor((lo.x + hi.x) * .5f + offset * r);
    const ImVec2 points[] = {{cx - dx, cy - r}, {cx + dx, cy}, {cx - dx, cy + r}};
    draw->AddPolyline(points, 3, ink, ImDrawFlags_None, 1.5f);
  }
  ImGui::SetItemTooltip("%s sidebar  (Ctrl+B)", collapsed ? "Show" : "Hide");
  if (click) ToggleSceneSidebar();
}

void DrawCommandIcon(CommandGroup command, ImVec2 origin, float size, ImU32 color)
{
  auto* draw = ImGui::GetWindowDrawList();
  const auto point = [&](float x, float y) { return ImVec2{origin.x + size*x, origin.y + size*y}; };
  const float stroke = size / 13.f;
  if (command == CommandGroup::Search) {
    draw->AddCircle(point(.41f,.41f), size*.30f, color, 24, stroke);
    draw->AddLine(point(.62f,.62f), point(.90f,.90f), color, stroke);
  } else if (command == CommandGroup::Research) {
    const ImVec2 flask[]{point(.38f,.1f), point(.38f,.4f), point(.1f,.85f),
                        point(.9f,.85f), point(.62f,.4f), point(.62f,.1f)};
    draw->AddPolyline(flask, 6, color, ImDrawFlags_None, stroke);
    draw->AddLine(point(.3f,.1f), point(.7f,.1f), color, stroke);
    draw->AddLine(point(.26f,.61f), point(.74f,.61f), color, stroke);
  } else {
    using lidar_viewer::UiIcon;
    const auto icon = command == CommandGroup::Settings ? UiIcon::Settings : UiIcon::Folder;
    lidar_viewer::DrawUiIcon(draw, icon, origin, size, color);
  }
}

void DrawSceneRail(bool in_scene)
{
  if (!ImGui::GetIO().WantTextInput && !ImGui::IsPopupOpen(nullptr, ImGuiPopupFlags_AnyPopup) &&
      ImGui::Shortcut(ImGuiMod_Ctrl | ImGuiKey_B, ImGuiInputFlags_RouteGlobal)) ToggleSceneSidebar();
  const bool collapsed = state.sidebar_hidden;
  const bool parking = in_scene && state.parking_scene;
  const bool recording = in_scene && !parking;
  const auto selected = parking ? (state.parking_analysis ? std::optional{PlaybackPanel::Analysis} : std::nullopt)
                                : state.panels.Current();
  const float font = ImGui::GetFontSize();
  const auto area = ImGui::GetContentRegionAvail();
  const bool paired = recording && state.scene->paired_frames;
  const bool camera = recording && state.scene->images;
  const bool lidar = recording && state.scene->scans;
  const bool map = recording && state.scene->CanMap();
  const bool analysis = parking || (recording && (paired || lidar || state.scene->official_labels));
  const int rows = 3 + (in_scene ? camera + lidar + map + analysis + 2 * paired : 1);
  const float toggle_height = std::ceil(1.9f * font);
  const float row_limit = std::floor((area.y - toggle_height - 18.f) / rows) - 2.f;
  const bool compact = area.x < 59.f * font || row_limit < 2.95f * font;
  const float width = std::ceil(collapsed ? 1.25f * font : compact ? 2.6f * font :
                                ImGui::CalcTextSize("Calibrate").x + 1.0f * font);
  const float height = std::floor(std::clamp(row_limit, 1.7f * font, (compact ? 2.4f : 3.25f) * font));
  ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, {0.f, 0.f});
  ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, {0.f, 2.f});
  const bool visible = ImGui::BeginChild("##SceneRail", {width, 0.f}, ImGuiChildFlags_None, ImGuiWindowFlags_NoScrollbar);
  if (visible && !collapsed) {
    const auto tab = [&](std::optional<PlaybackPanel> panel, const char* name, const char* help,
                         CommandGroup command = CommandGroup::Search) {
      const bool active = panel && (selected == panel ||
        (selected == PlaybackPanel::Evaluation && panel == PlaybackPanel::Analysis));
      const float w = ImGui::GetContentRegionAvail().x;
      ImGui::PushID(name);
      ImGui::PushStyleColor(ImGuiCol_Button, active ? ImGui::GetStyleColorVec4(ImGuiCol_Header) : ImVec4{});
      const bool click = ImGui::Button("##Tab", {w, height});
      ImGui::PopStyleColor();
      const auto pos = ImGui::GetItemRectMin();
      const bool hot = ImGui::IsItemHovered();
      auto* draw = ImGui::GetWindowDrawList();
      const auto accent = ImGui::GetColorU32(ImGuiCol_CheckMark);
      const auto ink = ImGui::GetColorU32(active || hot ? ImGuiCol_Text : ImGuiCol_TextDisabled);
      if (active) draw->AddRectFilled(pos, {pos.x + std::ceil(font * .14f), pos.y + height}, accent);
      const float size = std::floor(1.35f * font);
      const float icon_y = pos.y + std::floor((height - size - (compact ? 0.f : font + 2.f)) * .5f);
      const ImVec2 origin{pos.x + std::floor((w - size) * .5f), icon_y};
      if (panel) DrawRailIcon(*panel == PlaybackPanel::Review ? PlaybackPanel::Analysis : *panel,
                              origin, size, active ? accent : ink);
      else DrawCommandIcon(command, origin, size, ink);
      if (!compact) {
        const float text_x = pos.x + std::floor((w - ImGui::CalcTextSize(name).x) * .5f);
        draw->AddText({text_x, icon_y + size + 2.f}, ink, name);
      }
      ImGui::SetItemTooltip("%s\n%s", name, active ? "Click again to close" : help);
      if (click) {
        if (!panel) RequestCommands(command, true);
        else if (parking) state.parking_analysis = !state.parking_analysis;
        else if (*panel == PlaybackPanel::Calibration && !active) OpenSceneTool(*panel);
        else SelectPanel(*panel);
      }
      ImGui::PopID();
    };
    if (!in_scene) tab({}, "Sources", "Examples, import formats and recording options", CommandGroup::Datasets);
    if (camera) tab(PlaybackPanel::Camera, "Camera", "Image processing and overlays");
    if (lidar) tab(PlaybackPanel::LiDAR, "LiDAR", "Inspect points, edit regions and detect objects");
    if (paired) tab(PlaybackPanel::Calibration, "Calibrate", "Adjust camera and LiDAR alignment");
    if (map) tab(PlaybackPanel::Map, "Map", "Build a map and compare trajectories");
    if (parking) {
      tab(PlaybackPanel::Analysis, "Analysis", "Compare parking detectors and inspect missed entrances");
    } else if (analysis) {
      const auto target = selected == PlaybackPanel::Review || (!paired && !HasLidarPerceptionInput(*state.scene)) ||
                          state.panels.Checking()
                          ? PlaybackPanel::Review : PlaybackPanel::Analysis;
      tab(target, "Analysis", "Compare models, evaluate detections and correct labels");
    }
    if (paired) tab(PlaybackPanel::ViewOptions, "View", "Sensor details and Scene 3D path planning");

    const float bottom = ImGui::GetContentRegionAvail().y - 3.f * (height + 2.f) - toggle_height - 6.f;
    if (bottom > 0.f) ImGui::SetCursorPosY(ImGui::GetCursorPosY() + bottom);
    ImGui::Separator();
    tab({}, "Research", "Training, simulation and 3D perception", CommandGroup::Research);
    tab({}, "Search", "Find a command  (Ctrl+K)");
    tab({}, "Settings", "Appearance and model management", CommandGroup::Settings);
  }
  if (visible) DrawSidebarToggle(collapsed, toggle_height);
  ImGui::EndChild();
  ImGui::PopStyleVar(2);
  ImGui::SameLine(0.f, (collapsed ? .15f : .4f) * font);
}

void DrawSceneInspector(const fs::path& datasets, PlaybackPanel panel, ImVec2 size)
{
  ImGui::PushID(static_cast<int>(panel));
  const bool visible = ImGui::BeginChild("##SceneInspector", size, ImGuiChildFlags_Borders,
                                        ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);
  struct EndInspector { ~EndInspector() { ImGui::EndChild(); ImGui::PopID(); } } end;
  if (!visible) return;
  if (panel == PlaybackPanel::LiDAR) {
    const auto crops = datasets.empty() ? fs::path{} : datasets.parent_path() / "point-cloud-crops";
    state.sensors.DrawLidarToolSidebar(FrameAt(state.cursor), state.scene->frames.at(state.cursor), crops);
    return;
  }
  if (panel == PlaybackPanel::Review || panel == PlaybackPanel::Analysis) {
    DrawAnalysisWorkspace(datasets);
    return;
  }
  const bool controls = ImGui::BeginChild("##Controls", {0.f, 0.f});
  SceneChild end_controls;
  if (!controls) return;
  switch (panel) {
    case PlaybackPanel::Camera:
      if (ImGui::Button("Viewer & models")) RequestCommands(CommandGroup::Camera);
      ImGui::SetItemTooltip("Standalone camera viewer and model library");
      ImGui::Separator();
      state.sensors.DrawCameraToolSidebar(FrameAt(state.cursor), state.cursor ? &FrameAt(state.cursor - 1) : nullptr);
      break;
    case PlaybackPanel::Map:
      if (ImGui::Button("Odometry & reports")) RequestCommands(CommandGroup::Map);
      ImGui::Separator();
      PrepareSceneMap();
      state.mapping->DrawSceneSettings(ImGui::GetFontSize() / 13.f, state.mapping_frames);
      break;
    case PlaybackPanel::ViewOptions: DrawViewOptions(); break;
    default: break;
  }
}

void DrawSceneSidebar(const fs::path& datasets)
{
  const auto panel = state.panels.Current();
  if (!panel) return;
  const auto area = ImGui::GetContentRegionAvail();
  const float font = ImGui::GetFontSize();
  const float divider = std::max(10.f, ImGui::GetStyle().ItemSpacing.x);
  const float available = area.x - divider;
  // Keep the sensor split stationary while switching tools.
  const float minimum = 16.75f * font;
  const float maximum = std::min(27.f * font, available - 20.f * font);
  if (maximum >= minimum) {
    const float target = state.side_panel_fraction ? available * *state.side_panel_fraction :
                         std::clamp(available * .25f, minimum, 19.f * font);
    const float width = std::floor(std::clamp(target, minimum, maximum));
    DrawSceneInspector(datasets, *panel, {width, 0.f});
    ImGui::SameLine(0.f, 0.f);
    DrawPaneDivider("##SceneSideDivider", {divider, area.y}, PaneAxis::Width, width,
                    available, minimum, maximum, state.side_panel_fraction);
    ImGui::SameLine(0.f, 0.f);
  } else {
    // Keep the rail accessible, with the inspector and sensors sharing the remaining column.
    const float total = std::max(2.f, area.y - divider - 2.f * ImGui::GetStyle().ItemSpacing.y);
    const float high = total * .54f;
    const float low = std::min(8.f * font, high);
    const float height = std::floor(std::clamp(total * state.bottom_panel_fraction.value_or(.38f), low, high));
    DrawSceneInspector(datasets, *panel, {area.x, height});
    DrawPaneDivider("##SceneHeightDivider", {area.x, divider}, PaneAxis::Height, height, total,
                    low, high, state.bottom_panel_fraction);
  }
}

void DrawFrameComparison()
{
  auto& pin = *state.pin;
  const bool ready = pin.differences && state.live_result;
  const auto& style = ImGui::GetStyle();
  const auto width = [&](const char* text) {
    return ImGui::CalcTextSize(text).x + 2.f * style.FramePadding.x + style.ItemSpacing.x;
  };
  const float available = ImGui::GetContentRegionAvail().x;
  const auto title = [](char letter, DrivingCameraModel model, const DrivingFrameResult& result) {
    return std::string(1, letter) + "   " + DrivingCameraModelLabel(model) + "   ·   " + std::to_string(result.objects.size());
  };
  auto first = title('A', pin.model, pin.first);
  auto second = ready ? title('B', state.model, *state.live_result) : std::string{};
  const auto delta = ready ? pin.differences->a.objects.size() + pin.differences->b.objects.size() : 0;
  const auto differences = "Differences  " + std::to_string(delta);
  const float controls = width("End comparison") + width("Overlay") + width(differences.c_str());
  const bool compact = available < width(first.c_str()) + width(second.c_str()) + controls;
  if (compact) {
    first = "A   " + std::to_string(pin.first.objects.size());
    if (ready) second = "B   " + std::to_string(state.live_result->objects.size());
  }
  const auto toggle = [&](FrameView view, const char* label) {
    if (view != FrameView::A) ImGui::SameLine();
    const bool selected = view == pin.view;
    ImGui::PushID(static_cast<int>(view));
    if (selected) ImGui::PushStyleColor(ImGuiCol_Button, ImGui::GetStyleColorVec4(ImGuiCol_HeaderActive));
    if (ImGui::Button(label) && !selected) {
      pin.view = view;
      state.selected.clear();
      state.sensors.FocusPedestrianLabelGap();
    }
    if (selected) ImGui::PopStyleColor();
    ImGui::PopID();
  };
  toggle(FrameView::A, first.c_str());
  ImGui::SetItemTooltip("Pinned A · %s\n%zu objects · %.0f ms · %s", DrivingCameraModelLabel(pin.model),
                        pin.first.objects.size(), pin.first.processing_ms,
                        pin.with_history ? "Includes prior frames" : "Single frame");
  if (ready) {
    toggle(FrameView::B, second.c_str());
    ImGui::SetItemTooltip("Current B · %s\n%zu objects · %.0f ms · Single frame",
                          DrivingCameraModelLabel(state.model), state.live_result->objects.size(), state.live_result->processing_ms);
    toggle(FrameView::Overlay, "Overlay");
    ImGui::SetItemTooltip("Show A in purple over the current result B.");
    ImGui::BeginDisabled(delta == 0);
    toggle(FrameView::Differences, differences.c_str());
    ImGui::EndDisabled();
    ImGui::SetItemTooltip("Only A: %zu   Only B: %zu\nSame class and centers within 2 m. No dataset labels used.",
                          pin.differences->a.objects.size(), pin.differences->b.objects.size());
  } else {
    ImGui::SameLine();
    ImGui::AlignTextToFramePadding();
    ImGui::TextDisabled("%s", state.infer_once ? "Showing A until B is ready" : compact ? "Choose a model for B" :
                        "Choose another model in Analysis, then run B.");
  }
  ImGui::SameLine();
  const auto end = compact ? "Clear" : "End comparison";
  const auto gap = ImGui::GetContentRegionAvail().x - width(end) + style.ItemSpacing.x;
  if (gap > 0.f) ImGui::SetCursorPosX(ImGui::GetCursorPosX() + gap);
  if (ImGui::Button(end)) {
    state.pin.reset();
    state.selected.clear();
  }
  ImGui::SetItemTooltip("Release A. Playing or moving to another frame also ends the comparison.");
}

void DrawSceneWorkspace(const fs::path& datasets)
{
  const bool visible = ImGui::BeginChild("##SceneContent", {0.f, 0.f});
  SceneChild end;
  if (!visible) return;
  if (state.panels.Checking() && state.check_tab != CheckTab::Labels) state.pin.reset();
  if (state.pin && !state.panels.Checking()) DrawFrameComparison();
  if (!state.sidebar_hidden) DrawSceneSidebar(datasets);
  DrawPerceptionCanvas();
}

void DrawPerceptionBody(const fs::path& datasets)
{
  DrawSceneRail(true);
  const auto area = ImGui::GetContentRegionAvail();
  if (ActiveSceneToolLabel()) {
    const bool beside = area.x >= 900.f;
    const float width = std::clamp(area.x * .29f, 270.f, 425.f);
    {
      const auto size = beside ? ImVec2{width, 0.f} : ImVec2{0.f, std::min(310.f, area.y * .46f)};
      const bool visible = ImGui::BeginChild("##ToolSensorContext", size);
      SceneChild end;
      if (visible) DrawPerceptionCanvas(true);
    }
    if (beside) ImGui::SameLine();
    const bool visible = ImGui::BeginChild("##SceneToolBody", {0.f, 0.f}, ImGuiChildFlags_Borders);
    SceneChild end;
    if (!visible) return;
    switch (*state.panels.Current()) {
    case PlaybackPanel::Calibration: DrawCalibration(datasets); break;
    case PlaybackPanel::Evaluation: DrawEvaluation(datasets); break;
    default: break;
    }
    return;
  }
  DrawSceneWorkspace(datasets);
}

void DrawGapNavigation(const DrivingTrackHistory& track)
{
  const auto& style = ImGui::GetStyle();
  const auto gaps = track.gaps.size();
  char label[112];
  std::snprintf(label, sizeof(label), "#%s   %zu–%zu   %zu %s", state.selected.c_str(),
                track.intervals.front().first + 1, track.intervals.back().last + 1, gaps, gaps == 1 ? "gap" : "gaps");
  auto room = ImGui::GetCursorScreenPos().x + ImGui::GetContentRegionAvail().x -
              ImGui::GetItemRectMax().x - style.ItemSpacing.x;
  if (room < ImGui::CalcTextSize(label).x) return;
  ImGui::SameLine();
  ImGui::TextDisabled("%s", label);
  ImGui::SetItemTooltip("First and last frames with this ID. A gap is a run without measured boxes between two observations.");
  room -= ImGui::CalcTextSize(label).x;
  const auto cursor = state.cursor;
  if (!track.Observed(cursor)) {
    for (bool forward : {false, true}) {
      const auto target = track.Observation(cursor, forward);
      if (!target) continue;
      char button[48];
      std::snprintf(button, sizeof(button), "%s hit %zu", forward ? "Next" : "Prev", *target + 1);
      const float width = ImGui::CalcTextSize(button).x + 2.f * style.FramePadding.x + style.ItemSpacing.x;
      if (room < width) break;
      room -= width;
      ImGui::SameLine();
      if (ImGui::SmallButton(button)) {
        SetPosition(*target);
        state.playing = false;
      }
      ImGui::SetItemTooltip("Measured box for #%s at frame %zu. Skip missing and predicted positions. (Shift+%s)",
                            state.selected.c_str(), *target + 1, forward ? "]" : "[");
    }
  }
  if (!gaps || room < ImGui::CalcTextSize("Prev gapNext gap").x + 4.f * style.FramePadding.x + 2.f * style.ItemSpacing.x)
    return;
  for (bool forward : {false, true}) {
    const auto target = track.Gap(cursor, forward);
    ImGui::SameLine();
    ImGui::BeginDisabled(!target);
    if (ImGui::SmallButton(forward ? "Next gap" : "Prev gap") && target) {
      SetPosition(*target);
      state.playing = false;
    }
    ImGui::EndDisabled();
    if (target) ImGui::SetItemTooltip("Go to frame %zu  (%s)", *target + 1, forward ? "]" : "[");
  }
}

struct TimelineFrameScale {
  float left, right, bottom, origin, step;
  std::size_t frames;

  std::pair<float, float> Edges(std::size_t first, std::size_t last) const {
    const float begin = first == 0 ? left : origin + (float(first) - .5f) * step;
    const float end = last + 1 == frames ? right : origin + (float(last) + .5f) * step;
    return {begin, end};
  }
};

std::optional<TimelineFrameScale> GetTimelineFrameScale(int frames)
{
  const auto lo = ImGui::GetItemRectMin(), hi = ImGui::GetItemRectMax();
  // Use the same grab centers as the integer frame slider.
  const float width = hi.x - lo.x - 4.f;
  if (width <= 0.f || frames < 1) return {};
  const auto grab = std::min(width, std::max(ImGui::GetStyle().GrabMinSize, width / frames));
  const float step = frames > 1 ? (width - grab) / (frames - 1) : 0.f;
  const float origin = lo.x + 2.f + grab * .5f;
  return TimelineFrameScale{lo.x + 2.f, hi.x - 2.f, hi.y, origin, step, std::size_t(frames)};
}

void DrawTrackStrip(const DrivingTrackHistory& track, const TimelineFrameScale& scale)
{
  const auto hover = ImGui::IsItemHovered();
  const float mouse = ImGui::GetIO().MousePos.x;
  auto* draw = ImGui::GetWindowDrawList();
  for (const auto& interval : track.intervals) {
    ImU32 color{};
    const char* name = "";
    switch (interval.sample) {
      case TrackSample::Fused: color = IM_COL32(76, 237, 203, 255); name = "Camera + LiDAR"; break;
      case TrackSample::Lidar: color = IM_COL32(255, 183, 88, 255); name = "LiDAR"; break;
      case TrackSample::Predicted: color = IM_COL32(151, 167, 189, 255); name = "Predicted or interpolated"; break;
      case TrackSample::Missing: color = IM_COL32(247, 100, 112, 255); name = "Missing from results"; break;
    }
    const auto [x0, x1] = scale.Edges(interval.first, interval.last);
    draw->AddRectFilled({x0, scale.bottom - 5.f}, {x1, scale.bottom - 1.f}, color);
    if (hover && x0 <= mouse && mouse < x1) {
      if (interval.first == interval.last)
        ImGui::SetTooltip("#%s   %s   ·   Frame %zu", state.selected.c_str(), name, interval.first + 1);
      else
        ImGui::SetTooltip("#%s   %s   ·   Frames %zu–%zu", state.selected.c_str(), name, interval.first + 1, interval.last + 1);
    }
  }
}

void DrawIncidentStrip(const DetectionIncident& incident, const TimelineFrameScale& scale)
{
  const auto [x0, x1] = scale.Edges(incident.First(), incident.Last());
  const auto color = IM_COL32(255, 184, 91, 255);
  const float bottom = scale.bottom - 1.f;
  auto* draw = ImGui::GetWindowDrawList();
  draw->AddRectFilled({x0, bottom - 4.f}, {x1, bottom}, color);
  draw->AddLine({x0, bottom - 7.f}, {x0, bottom}, color, 2.f);
  draw->AddLine({x1, bottom - 7.f}, {x1, bottom}, color, 2.f);
  const float mouse = ImGui::GetIO().MousePos.x;
  if (ImGui::IsItemHovered() && mouse >= x0 && mouse <= x1)
    ImGui::SetTooltip("Selected incident · %s %s", incident.frames.size() == 1 ? "frame" : "frames",
                      IncidentFrameLabel(incident).c_str());
}

void DrawSceneTimeline(bool inline_timeline, const DrivingTrackHistory* history)
{
  const auto& scene = *state.scene;
  const int maximum = static_cast<int>(scene.frames.size());
  int position = static_cast<int>(state.cursor + 1);
  if (inline_timeline && !history) ImGui::SameLine();
  const float room = ImGui::GetContentRegionAvail().x;
  const float gap = ImGui::GetStyle().ItemSpacing.x;
  const auto total = std::to_string(maximum);
  const auto widest = "Frame " + total + " / " + total;
  const float field = ImGui::CalcTextSize(widest.c_str()).x + 2.f * ImGui::GetStyle().FramePadding.x;
  const bool separate = room >= field + gap + ImGui::GetFontSize() * 10.f;
  const auto start_jump = [&] {
    state.playing = false;
    state.run_diff.clip.reset();
    std::snprintf(state.frame_input, sizeof(state.frame_input), "%d", position);
    state.entering_frame = state.focus_frame_input = true;
  };
  if (!ImGui::GetIO().WantTextInput && !ImGui::IsPopupOpen(nullptr, ImGuiPopupFlags_AnyPopup) &&
      ImGui::Shortcut(ImGuiMod_Ctrl | ImGuiKey_G, ImGuiInputFlags_RouteGlobal)) start_jump();

  if (separate || !state.entering_frame) {
    std::string label = separate ? "" : "Frame %d / " + total;
    const auto& start = FrameAt(0);
    const auto& current = FrameAt(state.cursor);
    if (start.timestamp_ns && current.timestamp_ns && current.timestamp_domain == start.timestamp_domain) {
      char time[48];
      std::snprintf(time, sizeof(time), "%.2f s", double(*current.timestamp_ns - *start.timestamp_ns) * 1.e-9);
      if (!label.empty()) label += " · ";
      label += time;
    }
    ImGui::SetNextItemWidth(separate ? room - field - gap : -1.f);
    const bool moved = ImGui::SliderInt("##DrivingTimeline", &position, 1, maximum, label.c_str(),
                                        ImGuiSliderFlags_AlwaysClamp | ImGuiSliderFlags_NoInput);
    if (ImGui::IsItemClicked() && ImGui::GetIO().KeyCtrl) {
      position = static_cast<int>(state.cursor + 1);
      start_jump();
    } else if (moved && !state.entering_frame) StepSceneFrame(static_cast<std::size_t>(position - 1));
    if (const auto scale = GetTimelineFrameScale(maximum)) {
      if (ImGui::IsItemHovered() && scale->step > 0.f) {
        const auto hover = std::clamp<int>(int(std::lround((ImGui::GetMousePos().x - scale->origin) / scale->step)) + 1,
                                           1, maximum);
        ImGui::SetTooltip("Frame %d  ·  Go to frame (Ctrl+G)", hover);
      }
      if (const auto* item = SelectedDifference()) {
        const auto [x0, x1] = scale->Edges(item->first, item->last);
        const float y = scale->bottom - 1.f;
        auto* draw = ImGui::GetWindowDrawList();
        if (const auto& clip = state.run_diff.clip) {
          const auto [begin, end] = scale->Edges(clip->first, clip->last);
          draw->AddRectFilled({begin, y - 3.f}, {end, y}, IM_COL32(156, 171, 190, 210));
        }
        draw->AddRectFilled({x0, y - 4.f}, {std::max(x1, x0 + 2.f), y},
                            item->only_a ? IM_COL32(119, 200, 255, 255) : IM_COL32(250, 112, 201, 255));
        if (item->first != item->last) {
          const auto x = scale->origin + item->closest * scale->step;
          draw->AddLine({x, y - 6.f}, {x, y}, IM_COL32(255, 255, 255, 255), 2.f);
        }
      } else if (history) DrawTrackStrip(*history, *scale);
      if (state.selected_incident && state.panels.Checking())
        DrawIncidentStrip(state.detection_incidents->at(*state.selected_incident), *scale);
    }
    if (!separate) return;
    ImGui::SameLine();
  }
  if (!state.entering_frame) {
    const auto caption = "Frame " + std::to_string(position) + " / " + total + "###FrameNumber";
    if (ImGui::Button(caption.c_str(), {field, 0.f})) start_jump();
    ImGui::SetItemTooltip("Go to frame  (Ctrl+G)");
    return;
  }

  const bool focus = std::exchange(state.focus_frame_input, false);
  if (focus) ImGui::SetKeyboardFocusHere();
  ImGui::SetNextItemWidth(separate ? field : -1.f);
  const bool submitted = ImGui::InputText("##JumpToFrame", state.frame_input, sizeof(state.frame_input),
    ImGuiInputTextFlags_CharsDecimal | ImGuiInputTextFlags_EnterReturnsTrue | ImGuiInputTextFlags_AutoSelectAll);
  const auto target = SceneFramePosition(state.frame_input, scene.frames.size());
  if (!target) {
    ImGui::GetWindowDrawList()->AddRect(ImGui::GetItemRectMin(), ImGui::GetItemRectMax(),
                                       IM_COL32(255, 170, 94, 255), ImGui::GetStyle().FrameRounding);
    if (ImGui::IsItemActive() || submitted) {
      const auto edge = ImGui::GetItemRectMax();
      ImGui::SetNextWindowPos({edge.x, ImGui::GetItemRectMin().y - 4.f}, ImGuiCond_Always, {1.f, 1.f});
      ImGui::SetTooltip("Enter a frame from 1 to %d", maximum);
    }
  }
  if (submitted && target) {
    if (*target != state.cursor) StepSceneFrame(*target);
    state.entering_frame = false;
  } else if (submitted) state.focus_frame_input = true;
  else if (ImGui::IsKeyPressed(ImGuiKey_Escape, false) || (!focus && !ImGui::IsItemActive()))
    state.entering_frame = false;
}

void DrawPlaybackTransport(bool inline_timeline)
{
  const auto& scene = *state.scene;
  const bool can_play = !ActiveSceneToolLabel();
  const float scale = ImGui::GetFontSize() / 16.f;
  const auto play_button = [&](const char* label) {
    const auto icon = state.playing || state.run_diff.clip ? lidar_viewer::UiIcon::Pause : lidar_viewer::UiIcon::Play;
    ImGui::PushStyleColor(ImGuiCol_Button, ImGui::GetStyleColorVec4(ImGuiCol_HeaderActive));
    const float width = std::max(76.f * scale, ImGui::CalcTextSize(label).x + 32.f * scale);
    const bool pressed = lidar_viewer::ActionButton("##ScenePlayPause", icon, label,
                                                   {width, ImGui::GetFrameHeight()}, scale);
    ImGui::PopStyleColor();
    return pressed;
  };
  if (scene.frames.size() == 1) {
    if (can_play && CanRunLiveInference(scene) && state.analyze_on_play) {
      if (play_button(state.playing ? "Pause" : "Run models")) TogglePlayback(true);
      return;
    }
    ImGui::AlignTextToFramePadding();
    ImGui::TextDisabled("Single frame");
    return;
  }
  const bool available = CanRunLiveInference(scene);
  const bool keyboard = !state.entering_frame && !ImGui::GetIO().WantTextInput && !ImGui::IsAnyItemActive() &&
                        !ImGui::IsPopupOpen(nullptr, ImGuiPopupFlags_AnyPopup) &&
                        ImGui::IsWindowFocused(ImGuiFocusedFlags_RootAndChildWindows);
  if (can_play) {
    if (play_button(state.playing || state.run_diff.clip ? "Pause" : "Play") || (keyboard && ImGui::IsKeyPressed(ImGuiKey_Space, false)))
      TogglePlayback(available);
    ImGui::SetItemTooltip(state.run_diff.clip ? "Pause A/B clip (Space)" : state.playing ? "Pause (Space)" : available && state.analyze_on_play ?
                          "Play with inference (Space)" : "Play sensor data (Space)");
    SameLineIfFits("Prev");
  }
  ImGui::BeginDisabled(state.cursor == 0);
  const auto step_button = [&](const char* id, lidar_viewer::UiIcon icon, const char* tip) {
    const float size = ImGui::GetFrameHeight();
    const bool pressed = lidar_viewer::ActionButton(id, icon, nullptr, {size, size}, scale);
    ImGui::SetItemTooltip("%s", tip);
    return pressed;
  };
  if (step_button("##ScenePrevious", lidar_viewer::UiIcon::Previous, "Previous frame (Left Arrow)") ||
      (state.cursor > 0 && keyboard && !ImGui::GetIO().KeyMods && ImGui::IsKeyPressed(ImGuiKey_LeftArrow))) {
    StepSceneFrame(state.cursor - 1);
  }
  ImGui::EndDisabled();
  SameLineIfFits("Next");
  ImGui::BeginDisabled(state.cursor + 1 >= scene.frames.size());
  if (step_button("##SceneNext", lidar_viewer::UiIcon::Next, "Next frame (Right Arrow)") ||
      (state.cursor + 1 < scene.frames.size() && keyboard && !ImGui::GetIO().KeyMods && ImGui::IsKeyPressed(ImGuiKey_RightArrow))) {
    StepSceneFrame(state.cursor + 1);
  }
  ImGui::EndDisabled();
  if (can_play) {
    SameLineIfFits("Playback speed");
    ImGui::SetNextItemWidth(69.f * scale);
    if (ImGui::BeginCombo("##PlaybackRate", state.rate == .5f ? "0.5x" : state.rate == 1.f ? "1x" : "2x")) {
      if (ImGui::Selectable("0.5x", state.rate == .5f)) state.rate = .5f;
      if (ImGui::Selectable("1x", state.rate == 1.f)) state.rate = 1.f;
      if (ImGui::Selectable("2x", state.rate == 2.f)) state.rate = 2.f;
      ImGui::EndCombo();
    }
    ImGui::SetItemTooltip("Playback speed");
  }
  const auto* history = state.history.Find(!SelectedDifference() && !state.selected_incident && InspectingSavedAnalysis() && state.replay.Complete()
                                             ? state.replay.Directory() : fs::path{},
                                           scene, state.selected);
  if (history) {
    if (keyboard && (ImGui::IsKeyPressed(ImGuiKey_LeftBracket) || ImGui::IsKeyPressed(ImGuiKey_RightBracket))) {
      const bool forward = ImGui::IsKeyPressed(ImGuiKey_RightBracket);
      const auto target = ImGui::GetIO().KeyShift ? history->Observation(state.cursor, forward) :
                                                   history->Gap(state.cursor, forward);
      if (target) {
        SetPosition(*target);
        state.playing = false;
      }
    }
    DrawGapNavigation(*history);
  }
  DrawSceneTimeline(inline_timeline, history);
}

void RefreshModels(const fs::path& datasets)
{
  state.completed_models.clear();
  if (!state.scene || datasets.empty()) return;
  for (const auto model : DrivingModels) {
    if (!SupportsDrivingModel(*state.scene, model)) continue;
    DrivingPerceptionRun cache;
    cache.Select(*state.scene, datasets.parent_path() / "driving-perception", model);
    if (cache.Complete()) state.completed_models.emplace(model, cache.Directory());
  }
  state.evaluation_fresh = true;
}

void BeginEvaluation(const fs::path& datasets)
{
  const auto root = datasets.parent_path();
  const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
  const auto folder = root / "driving-evaluations" / (std::to_string(stamp) + "-" + std::to_string(lidar_viewer::ProcessId()));
  if (!fs::create_directories(folder)) throw std::runtime_error("Cannot create the comparison folder.");
  const auto output = folder / "result";
  std::vector<std::string> arguments{PythonExecutable().u8string(), "-u", (ToolsDirectory() / "driving_evaluation.py").u8string(),
    state.scene->recording->manifest.u8string(), "--scene", state.scene->scene, "--output", output.u8string(),
    "--runtime-root", (root / "tracking-evaluations").u8string()};
  for (const auto& [model, result] : state.completed_models) {
    if (!InComparison(model, state.comparison_scope, state.model)) continue;
    if (!ExplicitComparison(state.comparison_scope) && UsesTransFusion(model) && !state.include_transfusion) continue;
    arguments.push_back("--run");
    arguments.push_back(result.u8string());
  }
  state.evaluator.StartCommand(arguments, folder / "run.log");
  state.evaluation_file = output / "report.json";
  state.comparison = nullptr;
  state.error.clear();
}

void QueueComparisonModel(const fs::path& datasets)
{
  if (state.comparison_queue.empty()) {
    const auto model = state.model_before_comparison.value_or(state.model);
    state.model_before_comparison.reset();
    state.replay.Select(*state.scene, datasets.parent_path() / "driving-perception", model);
    state.model = model;
    state.result.reset();
    if (std::exchange(state.preparing_differences, false)) {
      StartDifferenceScan(datasets, true);
      return;
    }
    RefreshModels(datasets);
    BeginEvaluation(datasets);
    return;
  }
  const auto model = state.comparison_queue.front();
  state.comparison_queue.erase(state.comparison_queue.begin());
  state.replay.Select(*state.scene, datasets.parent_path() / "driving-perception", model);
  state.replay.Start(*state.scene, state.preparing_differences || !state.cold_comparison);
  state.model = model;
  state.result.reset();
  state.selected.clear();
}

void RunModelComparison(const fs::path& datasets)
{
  RefreshModels(datasets);
  SelectComparisonModel(datasets, std::nullopt);
  state.comparison_queue.clear();
  state.model_before_comparison = state.model;
  for (const auto model : DrivingModels) {
    if (!InComparison(model, state.comparison_scope, state.model)) continue;
    if (!SupportsDrivingModel(*state.scene, model)) continue;
    if (!ExplicitComparison(state.comparison_scope)) {
      if (UsesTransFusion(model) && !state.include_transfusion) continue;
      // Keep the default benchmark bounded when additional detector pairs are available.
      if (model != state.model && (model == DrivingCameraModel::NanoTemporal ||
          (UsesTransFusion(model) && model != DrivingCameraModel::TransFusion))) continue;
    }
    if ((model == DrivingCameraModel::DetailMini || model == DrivingCameraModel::PedestrianMasks) && state.model != model) continue;
    if (model == DrivingCameraModel::VehicleMini && state.comparison_scope == ComparisonScope::All && state.model != model) continue;
    if (state.cold_comparison || !state.completed_models.count(model)) state.comparison_queue.push_back(model);
  }
  state.error.clear();
  QueueComparisonModel(datasets);
}

void StartModelComparison(const fs::path& datasets, ComparisonScope scope = ComparisonScope::All)
{
  state.comparison_scope = scope;
  const auto required = scope == ComparisonScope::Vision ? state.model : DrivingCameraModel::LidarOnly;
  if (!ModelInstalled(required))
    SetUpModel(required, ModelSetupGoal::Compare);
  else if (scope == ComparisonScope::LidarDetectors && !ModelInstalled(DrivingCameraModel::TransFusionOnly))
    SetUpModel(DrivingCameraModel::TransFusionOnly, ModelSetupGoal::Compare);
  else if (scope == ComparisonScope::All && state.include_transfusion && SupportsDrivingModel(*state.scene, DrivingCameraModel::TransFusion) &&
           !ModelInstalled(DrivingCameraModel::TransFusion))
    SetUpModel(DrivingCameraModel::TransFusion, ModelSetupGoal::Compare);
  else RunModelComparison(datasets);
}

void ChooseRecordingButton()
{
  if (PrimaryAction("Browse datasets")) state.tab = Tab::Recordings;
}

void PollEvaluation()
{
  if (!state.evaluator.Running()) return;
  const bool cancelled = state.evaluator.Stopping();
  state.evaluator.Poll();
  if (state.evaluator.Running() || cancelled) return;
  if (state.evaluator.ExitCode().value_or(1) != 0) {
    const auto log = state.evaluator.LogTail(1800);
    throw std::runtime_error(log.empty() ? "Could not evaluate the selected models." : log);
  }
  std::ifstream stream(state.evaluation_file);
  auto report = nlohmann::json::parse(stream);
  if (!state.scene || report.at("type") != "DrivingEvaluation" || report.at("schema_version") != 1 ||
      report.at("scene") != state.scene->scene || report.at("recording_frames") != state.scene->frames.size())
    throw std::runtime_error("The comparison does not match this recording.");
  state.comparison = std::move(report);
}

void BeginEventSearch(const fs::path& datasets)
{
  if (datasets.empty() || !state.replay.Complete()) throw std::runtime_error("Complete a perception run before finding events.");
  const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
  const auto folder = datasets.parent_path() / "driving-events" /
    (std::to_string(stamp) + "-" + std::to_string(lidar_viewer::ProcessId()));
  if (!fs::create_directories(folder)) throw std::runtime_error("Cannot create the driving events folder.");
  state.event_report = folder / "events.json";
  state.event_run = state.replay.Directory();
  state.events = nullptr;
  state.event_finder.StartCommand({PythonExecutable().u8string(), "-u", (ToolsDirectory() / "driving_events.py").u8string(),
    state.scene->recording->manifest.u8string(), "--scene", state.scene->scene, "--run", state.event_run.u8string(),
    "--output", state.event_report.u8string()}, folder / "run.log");
  state.error.clear();
}

void PollEventSearch()
{
  if (!state.event_finder.Running()) return;
  const bool cancelled = state.event_finder.Stopping();
  state.event_finder.Poll();
  if (state.event_finder.Running() || cancelled) return;
  if (state.event_finder.ExitCode().value_or(1) != 0) {
    const auto reason = LastLine(state.event_finder.LogTail(1800));
    throw std::runtime_error(reason.empty() ? "Could not find driving events." : reason);
  }
  std::ifstream input(state.event_report);
  auto report = nlohmann::json::parse(input);
  if (report.at("type") != "DrivingEvents" || report.at("schema_version") != 1 ||
      !fs::equivalent(state.event_run, fs::u8path(report.at("run").get<std::string>())))
    throw std::runtime_error("The driving events do not match the selected run.");
  state.events = std::move(report);
}

void OpenEventFrame(const nlohmann::json& event)
{
  const auto& indexes = state.scene->frames;
  const auto index = event.at("frame").get<std::size_t>();
  const auto found = std::lower_bound(indexes.begin(), indexes.end(), index);
  if (found == indexes.end() || *found != index) throw std::runtime_error("Driving event is outside the selected scene.");
  state.selected = std::to_string(event.at("track_id").get<int>());
  SetPosition(static_cast<std::size_t>(found - indexes.begin()));
  state.result = state.replay.Frame(FrameAt(state.cursor), index);
  if (state.result) {
    const auto object = std::find_if(state.result->objects.begin(), state.result->objects.end(),
      [](const auto& candidate) { return candidate.box.id == state.selected; });
    if (object != state.result->objects.end() && !object->evidence.empty())
      state.sensors.Select(FrameAt(state.cursor), object->evidence.front().channel);
  }
  state.panels.Open(PlaybackPanel::Review);
  state.check_tab = CheckTab::Road;
}

void DrawEventSearch(const fs::path& datasets)
{
  if (!ImGui::CollapsingHeader("Driving events")) return;
  const auto label = std::string("Find events · ") + DrivingCameraModelLabel(state.model);
  ImGui::BeginDisabled(state.event_finder.Running() || !state.replay.Complete());
  if (ImGui::Button(label.c_str())) BeginEventSearch(datasets);
  ImGui::SetItemTooltip("Search nearby pedestrians and cyclists, crossings and vehicles closing ahead.");
  ImGui::EndDisabled();
  if (state.event_finder.Running()) {
    SameLineIfFits("Cancel search");
    if (ImGui::SmallButton("Cancel search")) state.event_finder.Cancel();
    return;
  }
  if (state.events.is_null() || state.event_run != state.replay.Directory()) {
    if (!state.replay.Complete()) ImGui::TextDisabled("Complete the selected model's analysis to search its tracks.");
    return;
  }
  constexpr std::array<std::pair<const char*, const char*>, 4> kinds{{
    {"", "All events"}, {"nearby", "Nearby pedestrian or cyclist"},
    {"crossing", "Crossing the forward corridor"}, {"closing", "Closing vehicle ahead"}}};
  const auto kind = std::find_if(kinds.begin(), kinds.end(), [](const auto& item) { return item.first == state.event_kind; });
  SameLineIfFits("All events");
  ImGui::SetNextItemWidth(226.f);
  if (ImGui::BeginCombo("##DrivingEventsKind", kind == kinds.end() ? kinds.front().second : kind->second)) {
    for (const auto& [key, name] : kinds)
      if (ImGui::Selectable(name, key == state.event_kind)) state.event_kind = key;
    ImGui::EndCombo();
  }
  SameLineIfFits("Copy event report path");
  if (ImGui::SmallButton("Copy event report path")) ImGui::SetClipboardText(state.event_report.u8string().c_str());
  const auto& events = state.events.at("events");
  ImGui::TextDisabled("%zu candidates from observed model tracks", events.size());
  if (events.empty()) return;
  if (!ImGui::BeginTable("##DrivingEvents", 5, ImGuiTableFlags_RowBg | ImGuiTableFlags_BordersInnerH |
        ImGuiTableFlags_ScrollY, {0.f, 185.f})) return;
  for (const auto* column : {"Event", "Object", "Scene frame", "Distance", "Duration"}) ImGui::TableSetupColumn(column);
  ImGui::TableSetupScrollFreeze(0, 1);
  ImGui::TableHeadersRow();
  std::size_t row = 0;
  for (const auto& event : events) {
    const auto type = event.at("kind").get<std::string>();
    if (!state.event_kind.empty() && state.event_kind != type) continue;
    const auto name = std::find_if(kinds.begin(), kinds.end(), [&](const auto& item) { return item.first == type; });
    if (name == kinds.end()) continue;
    const auto& indexes = state.scene->frames;
    const auto position = std::lower_bound(indexes.begin(), indexes.end(), event.at("frame").get<std::size_t>());
    ImGui::PushID(static_cast<int>(row++));
    ImGui::TableNextRow(); ImGui::TableNextColumn();
    if (ImGui::Selectable(name->second, false, ImGuiSelectableFlags_SpanAllColumns)) OpenEventFrame(event);
    ImGui::TableNextColumn(); ImGui::Text("%s #%d", event.at("object_class").get_ref<const std::string&>().c_str(),
                                         event.at("track_id").get<int>());
    ImGui::TableNextColumn(); ImGui::Text("%td", position - indexes.begin() + 1);
    ImGui::TableNextColumn(); ImGui::Text("%.1f m", event.at("distance_m").get<double>());
    ImGui::TableNextColumn(); ImGui::Text("%.1f s", event.at("duration_s").get<double>());
    ImGui::PopID();
  }
  ImGui::EndTable();
}

void OpenComparisonFrame(const fs::path& datasets, DrivingCameraModel model, std::size_t index,
                         std::optional<DrivingCameraModel> baseline = std::nullopt)
{
  const auto& indexes = state.scene->frames;
  const auto found = std::find(indexes.begin(), indexes.end(), index);
  if (found == indexes.end()) throw std::runtime_error("Evaluation frame is outside the selected scene.");
  const auto& run = state.comparison.at("models").at(DrivingCameraModelID(model)).at("directory");
  state.replay.Select(*state.scene, datasets.parent_path() / "driving-perception", model,
                      fs::u8path(run.get<std::string>()));
  StopLiveInference();
  state.model = model;
  SelectComparisonModel(datasets, std::nullopt);
  const auto& models = state.comparison.at("models");
  const auto alternative = std::find_if(DrivingModels.begin(), DrivingModels.end(), [&](const auto candidate) {
    return candidate != model && (!baseline || candidate == *baseline) && models.contains(DrivingCameraModelID(candidate));
  });
  if (alternative != DrivingModels.end())
    SelectComparisonModel(datasets, *alternative,
      fs::u8path(models.at(DrivingCameraModelID(*alternative)).at("directory").get<std::string>()));
  state.selected.clear();
  state.show_reference = true;
  SetPosition(static_cast<std::size_t>(found - indexes.begin()));
  state.panels.Open(PlaybackPanel::Review);
  state.check_tab = CheckTab::Compare;
}

void ScoreRow(const char* label, const nlohmann::json& score)
{
  ImGui::TableNextColumn(); ImGui::TextUnformatted(label);
  ImGui::TableNextColumn();
  if (!score.at("matched").get<std::size_t>() && !score.at("missed").get<std::size_t>() &&
      !score.at("false_positives").get<std::size_t>()) ImGui::TextDisabled("—");
  else ImGui::Text("%.1f%%", score.at("idf1").get<double>() * 100.);
  for (const auto* key : {"switches", "matched", "missed", "false_positives"}) {
    ImGui::TableNextColumn(); ImGui::Text("%zu", score.at(key).get<std::size_t>());
  }
  if (score.contains("false_positive_sources") && score.at("false_positives").get<std::size_t>() &&
      ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) {
    const auto& sources = score.at("false_positive_sources");
    const auto& counts = sources.at("counts");
    ImGui::BeginTooltip();
    ImGui::Text("%zu unmatched boxes across %zu track IDs", score.at("false_positives").get<std::size_t>(),
                sources.at("tracks").get<std::size_t>());
    ImGui::Separator();
    const auto row = [&](const char* key, const char* name) {
      if (counts.contains(key)) ImGui::Text("%s   %zu", name, counts.at(key).get<std::size_t>());
    };
    row("prediction", "Prediction only");
    row("lidar", "LiDAR only");
    row("paired", "Camera + LiDAR");
    row("weak_update", "Low-score track update");
    row("frustum", "Camera-guided 3D proposal");
    row("unknown", "Unknown");
    ImGui::TextDisabled("A track can contribute one box per frame.");
    ImGui::EndTooltip();
  }
  ImGui::TableNextColumn();
  if (score.at("median_position_m").is_null()) ImGui::TextDisabled("—");
  else ImGui::Text("%.2f m", score.at("median_position_m").get<double>());
}

void CaseTimeline(const fs::path& datasets, DrivingCameraModel model, const nlohmann::json& detail)
{
  struct FrameScore {
    bool labeled{}, id_change{};
    std::size_t missed{}, extra{};
  };
  const auto& indexes = state.scene->frames;
  const auto find = [&](std::size_t index) {
    return static_cast<std::size_t>(std::lower_bound(indexes.begin(), indexes.end(), index) - indexes.begin());
  };
  std::vector<FrameScore> frames(indexes.size());
  std::size_t peak = 1;
  for (const auto& issue : detail.at("cases")) {
    const auto position = find(issue.at("frame_index").get<std::size_t>());
    if (position >= frames.size()) continue;
    auto& frame = frames[position];
    frame.labeled = true;
    frame.missed = issue.at("missed");
    frame.extra = issue.at("false_positives");
    peak = std::max(peak, frame.missed + frame.extra);
  }
  for (const auto& change : detail.at("id_switches")) {
    const auto position = find(change.at("after").get<std::size_t>());
    if (position < frames.size()) frames[position].id_change = true;
  }

  constexpr ImU32 Missed = IM_COL32(251, 125, 98, 255), Extra = IM_COL32(99, 187, 236, 255);
  constexpr ImU32 IdChange = IM_COL32(246, 151, 231, 255);
  ImGui::TextColored(ImGui::ColorConvertU32ToFloat4(Missed), "Missed");
  ImGui::SameLine(); ImGui::TextColored(ImGui::ColorConvertU32ToFloat4(Extra), "False positives");
  ImGui::SameLine(); ImGui::TextColored(ImGui::ColorConvertU32ToFloat4(IdChange), "ID change");
  SameLineIfFits("Click a frame to review");
  ImGui::TextDisabled("Click a frame to review");
  if (ImGui::GetContentRegionAvail().x < 30.f) return;
  ImGui::InvisibleButton("##FrameErrors", {ImGui::GetContentRegionAvail().x, 76.f});
  const auto low = ImGui::GetItemRectMin(), high = ImGui::GetItemRectMax();
  auto& draw = *ImGui::GetWindowDrawList();
  draw.AddRectFilled(low, high, IM_COL32(14, 24, 35, 255), 3.f);
  const float bin = (high.x - low.x) / float(frames.size());
  const float baseline = high.y - 4.f;
  const float height_per_error = (baseline - low.y - 6.f) / float(peak);
  for (std::size_t i = 0; i < frames.size(); ++i) {
    const auto& frame = frames[i];
    const float from = low.x + float(i) * bin;
    const float to = from + bin - std::min(.10f * bin, 1.f);
    if (!frame.labeled) {
      draw.AddRectFilled({from, baseline - 5.f}, {to, baseline}, IM_COL32(108, 128, 145, 160));
      continue;
    }
    const float missed_y = baseline - float(frame.missed) * height_per_error;
    const float extra_y = missed_y - float(frame.extra) * height_per_error;
    if (frame.missed) draw.AddRectFilled({from, missed_y}, {to, baseline}, Missed);
    if (frame.extra) draw.AddRectFilled({from, extra_y}, {to, missed_y}, Extra);
    if (frame.id_change) draw.AddRectFilled({from, low.y + 1.f}, {to, low.y + 4.f}, IdChange);
  }
  if (!ImGui::IsItemHovered()) return;
  const auto position = std::min(frames.size() - 1,
    static_cast<std::size_t>(std::max(0.f, ImGui::GetIO().MousePos.x - low.x) / bin));
  const auto& frame = frames[position];
  const float x = low.x + (float(position) + .5f) * bin;
  draw.AddLine({x, low.y}, {x, high.y}, IM_COL32_WHITE);
  if (ImGui::BeginTooltip()) {
    ImGui::Text("Frame %zu / %zu", position + 1, indexes.size());
    if (frame.labeled) ImGui::Text("%zu missed · %zu false positives%s", frame.missed, frame.extra, frame.id_change ? " · ID change" : "");
    else ImGui::TextDisabled("No official reference label");
    ImGui::EndTooltip();
  }
  if (frame.labeled && ImGui::IsItemClicked()) OpenComparisonFrame(datasets, model, indexes[position]);
}

void ComparisonTable(const fs::path& datasets)
{
  ImGui::SetNextItemWidth(105.f);
  const auto label = std::to_string(state.evaluation_range) + " m";
  if (ImGui::BeginCombo("##ScoreRange", label.c_str())) {
    for (int radius : {15, 30, 50}) {
      const auto item = std::to_string(radius) + " m";
      if (ImGui::Selectable(item.c_str(), radius == state.evaluation_range)) state.evaluation_range = radius;
    }
    ImGui::EndCombo();
  }
  SameLineIfFits("Same-class 3D centers within 2 m");
  ImGui::TextDisabled("Same-class horizontal centers within 2 m");
  const auto range = std::to_string(state.evaluation_range);
  const auto& methods = state.comparison.at("scores").at(range);
  bool lidar_comparison = false;
  if (state.comparison.contains("lidar_detection_scores")) {
    const auto& detection = state.comparison.at("lidar_detection_scores").at(range);
    if (detection.contains("none") && detection.contains("transfusion_only")) {
      lidar_comparison = true;
      ImGui::SeparatorText("LiDAR detections");
      ImGui::TextDisabled("Center AP · Missed / Extra at score 0.35+");
      if (ImGui::BeginTable("##LidarDetectionScores", 4, ImGuiTableFlags_RowBg | ImGuiTableFlags_BordersInnerH)) {
        for (const auto* title : {"Class", "CenterPoint", "TransFusion"})
          ImGui::TableSetupColumn(title);
        ImGui::TableSetupColumn("Labels", ImGuiTableColumnFlags_WidthFixed);
        ImGui::TableHeadersRow();
        for (const auto& [category, centerpoint] : detection.at("none").items()) {
          const auto& transfusion = detection.at("transfusion_only").at(category);
          ImGui::TableNextRow();
          ImGui::TableNextColumn(); ImGui::TextUnformatted(category.c_str());
          for (const auto* result : {&centerpoint, &transfusion}) {
            ImGui::TableNextColumn();
            const auto& ap = result->at("center_ap");
            const auto missed = result->at("missed").get<std::size_t>();
            const auto extra = result->at("false_positives").get<std::size_t>();
            if (ap.is_number()) ImGui::Text("%.1f%% · %zu / %zu", 100. * ap.get<double>(), missed, extra);
            else ImGui::Text("— · %zu / %zu", missed, extra);
          }
          ImGui::TableNextColumn(); ImGui::Text("%zu", centerpoint.at("matched").get<std::size_t>() +
                                               centerpoint.at("missed").get<std::size_t>());
        }
        ImGui::EndTable();
      }
      if (state.comparison.contains("lidar_before_geometry")) {
        const auto& before = state.comparison.at("lidar_before_geometry").at(range);
        if (ImGui::TreeNode("Pedestrian geometry check")) {
          for (const auto& [model, baseline] : before.items()) {
            const auto& after = detection.at(model).at("pedestrian");
            ImGui::TextWrapped("%s   Extra %zu to %zu   Missed %zu to %zu",
                model == "none" ? "CenterPoint" : "TransFusion",
                baseline.at("false_positives").get<std::size_t>(), after.at("false_positives").get<std::size_t>(),
                baseline.at("missed").get<std::size_t>(), after.at("missed").get<std::size_t>());
          }
          ImGui::TreePop();
        }
      }
      ImGui::SeparatorText("Tracked objects");
    }
  }
  const auto changes = [&](const char* id, const char* title, const char* description, const nlohmann::json& cases,
                           DrivingCameraModel candidate, DrivingCameraModel baseline, bool resolved = false) {
    if (ImGui::TreeNode(id, "%s  ·  %zu", title, cases.size())) {
      ImGui::TextDisabled("%s", description);
      if (ImGui::BeginTable("##Regressions", 3, ImGuiTableFlags_RowBg | ImGuiTableFlags_ScrollY,
                            {0.f, 154.f})) {
        for (const auto* title : {"Frame", "Error", "Object"}) ImGui::TableSetupColumn(title);
        ImGui::TableHeadersRow();
        ImGui::BeginDisabled(state.replay.Running());
        for (std::size_t i = 0; i < cases.size(); ++i) {
          const auto& row = cases.at(i);
          const auto index = row.at("frame_index").get<std::size_t>();
          const auto& kind = row.at("kind").get_ref<const std::string&>();
          const auto* error = kind == "missed" ? "Miss" : kind == "switch" ? "ID change" : "False positive";
          ImGui::PushID(static_cast<int>(i));
          ImGui::TableNextRow();
          ImGui::TableNextColumn();
          if (ImGui::Selectable(std::to_string(index + 1).c_str(), false, ImGuiSelectableFlags_SpanAllColumns)) {
            OpenComparisonFrame(datasets, candidate, index, baseline);
            if (row.contains("track_id")) state.selected = std::to_string(row.at("track_id").get<int>());
            else state.sensors.FocusReference(row.at("reference_id").get_ref<const std::string&>());
          }
          ImGui::TableNextColumn(); ImGui::Text("%s · %s", resolved ? "Resolved" : "New", error);
          ImGui::TableNextColumn();
          if (row.contains("track_id")) ImGui::Text("#%d", row.at("track_id").get<int>());
          else {
            const auto& reference = row.at("reference_id").get_ref<const std::string&>();
            ImGui::Text("GT %.8s", reference.c_str());
            ImGui::SetItemTooltip("%s", reference.c_str());
          }
          ImGui::PopID();
        }
        ImGui::EndDisabled();
        ImGui::EndTable();
      }
      ImGui::TreePop();
    }
  };
  const auto regressions = [&](const char* key, const char* title, const char* description,
                               DrivingCameraModel candidate, DrivingCameraModel baseline) {
    const auto report = state.comparison.find(key);
    if (report != state.comparison.end()) {
      changes(key, title, description, report->at(std::to_string(state.evaluation_range)), candidate, baseline);
    }
  };
  regressions("temporal_regressions", "Temporal fusion regressions", "New errors compared with YOLOX-s + CenterPoint",
              DrivingCameraModel::MobiusTemporal, DrivingCameraModel::YoloX);
  regressions("frustum_regressions", "Frustum regressions", "New errors in the mask run compared with the box run",
              DrivingCameraModel::MaskFrustum, DrivingCameraModel::Frustum);
  regressions("vehicle_regressions", "Vehicle re-ID regressions", "New errors after enabling appearance-based vehicle re-linking",
              DrivingCameraModel::VehicleMini, DrivingCameraModel::AdaptiveMini);
  // A tracking comparison shares its detectors. Keep the tracker names visible
  // in the score table even when the model column is narrow.
  const auto& compared = state.comparison.at("models");
  std::optional<DrivingPipeline> shared_pipeline;
  bool same_detectors = true, vision_options = false, same_cache = true;
  std::optional<std::pair<std::size_t, std::size_t>> first_cache;
  for (const auto model : DrivingModels) {
    const auto key = DrivingCameraModelID(model);
    if (!methods.contains(key)) continue;
    const auto pipeline = PipelineFor(model);
    if (!shared_pipeline) shared_pipeline = pipeline;
    same_detectors &= pipeline.camera == shared_pipeline->camera && pipeline.lidar == shared_pipeline->lidar &&
                      pipeline.fusion == FusionMethod::Standard;
    vision_options |= pipeline.vision != VisionTracking::Motion3D;
    const auto& timing = compared.at(key);
    const auto hits = std::pair{timing.value("lidar_cache_hits", std::size_t{0}),
                                timing.value("camera_cache_hits", std::size_t{0})};
    if (!first_cache) first_cache = hits;
    same_cache &= hits == *first_cache;
  }
  const bool tracking = same_detectors && vision_options && shared_pipeline.has_value();
  if (tracking)
    ImGui::TextDisabled("%s · %s", CameraName(shared_pipeline->camera), LidarName(shared_pipeline->lidar));
  constexpr const char* columns[]{"Model", "IDF1", "ID switches", "Matched", "Missed", "Extras", "Center error", "p95 replay"};
  if (ImGui::BeginTable("##ModelComparison", 8, ImGuiTableFlags_RowBg | ImGuiTableFlags_BordersInnerH)) {
    ImGui::TableSetupColumn(tracking ? "Tracking" : columns[0], ImGuiTableColumnFlags_WidthStretch,
                            tracking || lidar_comparison ? 1.55f : 1.f);
    for (int i = 1; i < 8; ++i) ImGui::TableSetupColumn(columns[i]);
    ImGui::TableHeadersRow();
    for (const auto model : DrivingModels) {
      const auto key = DrivingCameraModelID(model);
      if (!methods.contains(key)) continue;
      ImGui::TableNextRow();
      ScoreRow(tracking ? VisionTrackingName(PipelineFor(model).vision) : DrivingCameraModelLabel(model), methods.at(key));
      const auto& timing = compared.at(key);
      ImGui::TableNextColumn();
      if ((tracking || lidar_comparison) && !same_cache) {
        ImGui::TextDisabled("—");
        ImGui::SetItemTooltip("The runs have different cache hit counts. Use Cold runs to compare processing time.");
      } else {
        ImGui::Text("%.0f ms", timing.at("p95_ms").get<double>());
        ImGui::SetItemTooltip("Frame processing with %zu LiDAR and %zu camera cache hits for this run.",
            timing.value("lidar_cache_hits", std::size_t{0}), timing.value("camera_cache_hits", std::size_t{0}));
      }
    }
    ImGui::EndTable();
  }
  for (const auto model : DrivingModels) {
    const auto key = DrivingCameraModelID(model);
    if (!methods.contains(key) || !ImGui::TreeNode(DrivingCameraModelLabel(model))) continue;
    const auto& detail = methods.at(key);
    if (detail.contains("center_map") && detail.at("center_map").is_number() && detail.contains("hota")) {
      ImGui::Text("Center mAP %.1f%%  ·  HOTA %.1f%%", detail.at("center_map").get<double>() * 100.,
                  detail.at("hota").get<double>() * 100.);
      ImGui::SetItemTooltip("Tracked boxes, including predictions. AP uses a 2 m center gate.\n"
                            "TrackEval HOTA uses same-class center similarity, decreasing linearly to zero at 4 m.");
    }
    const auto evidence = compared.at(key).find("vision_tracking");
    if (evidence != compared.at(key).end() && evidence->is_object()) {
      ImGui::TextDisabled("Camera evidence used in %zu / %zu ambiguous groups",
                          evidence->value("adjusted_groups", std::size_t{}),
                          evidence->value("candidate_groups", std::size_t{}));
      ImGui::SetItemTooltip("The same camera exposures must support all competing assignments.");
    }
    const auto vision = state.comparison.find("vision_regressions");
    if (vision != state.comparison.end() && vision->contains(key)) {
      auto pipeline = PipelineFor(model);
      pipeline.vision = VisionTracking::Motion3D;
      if (const auto base = ResolvePipeline(pipeline)) {
        const auto& differences = vision->at(key).at(std::to_string(state.evaluation_range));
        const auto& added = differences.at("new");
        const auto& resolved = differences.at("resolved");
        if (added.empty() && resolved.empty())
          ImGui::TextDisabled("Same errors as 3D motion at this range.");
        if (!added.empty())
          changes("##VisionNew", "New errors", "Video-assisted run and 3D motion", added, model, *base);
        if (!resolved.empty())
          changes("##VisionResolved", "Resolved errors", "3D motion and video-assisted run", resolved, *base, model, true);
      }
    }
    if (ImGui::BeginTable("##ClassScores", 7, ImGuiTableFlags_RowBg | ImGuiTableFlags_BordersInnerH)) {
      ImGui::TableSetupColumn("Class");
      for (int i = 1; i < 7; ++i) ImGui::TableSetupColumn(columns[i]);
      ImGui::TableHeadersRow();
      for (const auto& entry : detail.at("classes").items()) {
        ImGui::TableNextRow(); ScoreRow(entry.key().c_str(), entry.value());
      }
      ImGui::EndTable();
    }
    ImGui::BeginDisabled(state.replay.Running());
    CaseTimeline(datasets, model, detail);
    if (!detail.at("id_switches").empty() && ImGui::Button("Review first ID change")) {
      const auto& event = detail.at("id_switches").front();
      OpenComparisonFrame(datasets, model, event.at("after").get<std::size_t>());
      state.selected = std::to_string(event.at("new_id").get<int>());
    }
    if (detail.contains("uncertainty")) {
      const auto& uncertainty = detail.at("uncertainty");
      const auto coverage = [&](const char* state_name, const char* label) {
        const auto& counts = uncertainty.at(state_name);
        const auto total = counts.at("count").get<std::size_t>();
        if (total) ImGui::Text("%s · %zu / %zu matched centers inside the 95%% contour",
                               label, counts.at("inside").get<std::size_t>(), total);
      };
      coverage("observed", "Observed");
      coverage("coasting", "Predicted");
      if (!uncertainty.at("events").empty() && ImGui::SmallButton("Review largest normalized position error")) {
        const auto& event = uncertainty.at("events").front();
        OpenComparisonFrame(datasets, model, event.at("frame_index").get<std::size_t>());
        state.selected = std::to_string(event.at("track_id").get<int>());
      }
    }
    if (ImGui::TreeNode("Frames with the most errors")) {
      const auto& cases = detail.at("cases");
      for (std::size_t i = 0; i < std::min<std::size_t>(10, cases.size()); ++i) {
        const auto& issue = cases.at(i);
        const auto index = issue.at("frame_index").get<std::size_t>();
        const auto row = "Recording frame " + std::to_string(index + 1) + " · " + issue.at("missed").dump() +
            " missed · " + issue.at("false_positives").dump() + " false positives";
        if (ImGui::Selectable(row.c_str())) OpenComparisonFrame(datasets, model, index);
      }
      ImGui::TreePop();
    }
    ImGui::EndDisabled();
    ImGui::TreePop();
  }
}

void DrawEvaluation(const fs::path& datasets)
{
  if (!state.scene) { ChooseRecordingButton(); return; }
  const auto& scene = *state.scene;
  ImGui::Text("Reference coverage   %zu / %zu frames", scene.official_labels, scene.frames.size());
  ImGui::BeginDisabled(!scene.official_labels || !CanPreviewCameraLidar(FrameAt(state.cursor)));
  if (ImGui::Button("Review dataset 3D labels")) {
    state.show_reference = true;
    state.panels.Open(PlaybackPanel::Review);
    state.check_tab = CheckTab::Labels;
  }
  ImGui::EndDisabled();
  if (!state.evaluation_fresh) RefreshModels(datasets);
  const bool comparing = state.replay.Running() || state.evaluator.Running();
  const bool lidar_ready = scene.official_labels && HasLidarPerceptionInput(scene);
  const bool ready = lidar_ready && scene.synchronized_frames;
  const bool transfusion = SupportsDrivingModel(scene, DrivingCameraModel::TransFusion);
  if (transfusion) {
    ImGui::BeginDisabled(!lidar_ready || comparing || SettingUpModel());
    SameLineIfFits("Compare LiDAR");
    if (ImGui::Button("Compare LiDAR")) StartModelComparison(datasets, ComparisonScope::LidarDetectors);
    ImGui::SetItemTooltip("Score CenterPoint and TransFusion on the same scans. Camera input is off.");
    ImGui::EndDisabled();
  }
  ImGui::BeginDisabled(!ready || comparing || SettingUpModel());
  SameLineIfFits("Run model comparison");
  if (PrimaryAction("Run model comparison")) StartModelComparison(datasets);
  if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
    ImGui::SetTooltip("%s", ready ? "Prepares missing models and compares the same labeled frames." :
      "Choose a recording with official 3D labels and synchronized sensor calibration.");
  SameLineIfFits("Compare fusion");
  if (ImGui::Button("Compare fusion")) StartModelComparison(datasets, ComparisonScope::Temporal);
  ImGui::SetItemTooltip("CenterPoint alone, YOLOX-s + CenterPoint and Möbius temporal fusion on the same recording.");
  const auto pipeline = PipelineFor(state.model);
  if (pipeline.camera != CameraDetector::Off && pipeline.fusion == FusionMethod::Standard) {
    SameLineIfFits("Compare tracking");
    if (ImGui::Button("Compare tracking")) StartModelComparison(datasets, ComparisonScope::Vision);
    ImGui::SetItemTooltip("Compare 3D motion, optical flow and FusionSORT cues with the selected camera and LiDAR models.");
  }
  SameLineIfFits("Compare frustums");
  if (ImGui::Button("Compare frustums")) StartModelComparison(datasets, ComparisonScope::Frustum);
  ImGui::SetItemTooltip("Compare the box and object mask frustums on the selected scene.");
  if (SupportsDrivingModel(scene, DrivingCameraModel::VehicleMini)) {
    SameLineIfFits("Compare vehicle IDs");
    if (ImGui::Button("Compare vehicle IDs")) StartModelComparison(datasets, ComparisonScope::Vehicle);
    ImGui::SetItemTooltip("Compare the same tracker's output with and without vehicle appearance recovery.");
  }
  SameLineIfFits("Cold runs");
  ImGui::Checkbox("Cold runs", &state.cold_comparison);
  ImGui::SetItemTooltip("Run all models again without reusing sensor inference.");
  if (transfusion) {
    SameLineIfFits("Include TransFusion");
    ImGui::Checkbox("Include TransFusion", &state.include_transfusion);
  }
  ImGui::EndDisabled();
  if (!state.completed_models.empty()) {
    const std::size_t supported = std::count_if(DrivingModels.begin(), DrivingModels.end(),
                                                [&](auto model) { return SupportsDrivingModel(scene, model); });
    ImGui::TextDisabled("%zu of %zu model runs available", state.completed_models.size(), supported);
  } else ImGui::TextDisabled("Compare CenterPoint, camera confirmation and camera-guided LiDAR proposals.");
  if (SettingUpModel()) {
    ImGui::TextWrapped("%s", state.model_setup->Progress().message.c_str());
    if (ImGui::SmallButton("Cancel model setup")) { state.model_setup_goal.reset(); state.model_setup->Cancel(); }
  }
  if (state.model_before_comparison && state.replay.Running()) {
    ImGui::TextDisabled("%s · %zu / %zu frames", DrivingCameraModelLabel(state.model), state.replay.Count(), scene.frames.size());
    if (ImGui::SmallButton("Stop comparison")) state.replay.Cancel();
  }
  if (state.evaluator.Running()) {
    ImGui::TextDisabled("Scoring the same reference frames for all completed models…");
    if (ImGui::SmallButton("Stop evaluation")) state.evaluator.Cancel();
  }
  DrawEventSearch(datasets);
  if (!state.comparison.is_null()) ComparisonTable(datasets);
}

void LoadAlignmentLandmarks(const fs::path& root, const DrivingSceneData& base)
{
  auto& review = state.alignment;
  if (std::exchange(review.loaded, true)) return;
  try {
    const auto file = DrivingCalibrationLandmarkFile(root, base);
    review.landmarks = ReadDrivingAlignmentLandmarks(file);
    review.file = file;
  } catch (const std::exception& problem) { review.error = problem.what(); }
}

bool UpdateAlignmentLandmarks(std::vector<DrivingAlignmentLandmark> landmarks)
{
  auto& review = state.alignment;
  if (review.file.empty()) return false;
  try {
    auto latest = ReadDrivingAlignmentLandmarks(review.file);
    if (latest != review.landmarks) {
      review.landmarks = std::move(latest);
      review.scored_profile.reset();
      review.selected.reset();
      review.restore.reset();
      review.error = "Saved landmarks changed in another window. Review the updated list and try again.";
      return false;
    }
    SaveDrivingAlignmentLandmarks(review.file, landmarks);
    review.landmarks = std::move(landmarks);
    review.scored_profile.reset();
    review.error.clear();
    review.updated = true;
    return true;
  } catch (const std::exception& problem) { review.error = problem.what(); }
  return false;
}

void DrawAlignmentLandmarks(const DrivingSceneData& base, const DrivingSceneData& active)
{
  auto& review = state.alignment;
  if (!review.error.empty()) ImGui::TextWrapped("%s", review.error.c_str());
  if (review.updated) {
    ImGui::SetNextItemOpen(true);
    review.updated = false;
  }
  const auto title = "Saved landmarks (" + std::to_string(review.landmarks.size()) + ")###AlignmentLandmarks";
  if (!ImGui::CollapsingHeader(title.c_str())) return;
  if (review.landmarks.empty()) {
    ImGui::TextWrapped("Use Measure alignment in the preview and save a landmark after marking its photo position.");
    return;
  }
  if (review.scored_profile != active.recording) {
    review.residuals = MeasureDrivingAlignmentLandmarks(base, active, review.landmarks);
    review.summary = SummarizeDrivingAlignment(review.residuals);
    review.scored_profile = active.recording;
  }
  const auto& summary = review.summary;
  if (summary.common) {
    ImGui::Text("Median  %.2f / %.2f px    P95  %.2f / %.2f px",
                summary.source_median, summary.active_median, summary.source_p95, summary.active_p95);
    ImGui::SetItemTooltip("Source / active calibration");
  }
  ImGui::TextDisabled("%zu / %zu visible in both projections", summary.common, review.landmarks.size());
  ImGui::SetItemTooltip("Statistics compare the same marked pixels. A dash means a different image or an out-of-view return.");
  const auto height = ImGui::GetTextLineHeightWithSpacing() * std::min<std::size_t>(review.landmarks.size() + 2, 9);
  if (ImGui::BeginTable("##SavedLandmarks", 4, ImGuiTableFlags_RowBg | ImGuiTableFlags_ScrollY, {0.f, height})) {
    ImGui::TableSetupScrollFreeze(0, 1);
    ImGui::TableSetupColumn("Frame");
    ImGui::TableSetupColumn("Camera");
    ImGui::TableSetupColumn("Source px");
    ImGui::TableSetupColumn("Active px");
    ImGui::TableHeadersRow();
    const auto value = [](const auto& residual) {
      if (residual) ImGui::Text("%.2f", *residual);
      else ImGui::TextDisabled("—");
    };
    for (std::size_t i = 0; i < review.landmarks.size(); ++i) {
      const auto& mark = review.landmarks[i];
      const auto& residual = review.residuals[i];
      ImGui::TableNextRow();
      ImGui::TableNextColumn();
      ImGui::PushID(static_cast<int>(i));
      const auto label = std::to_string(mark.frame + 1);
      if (ImGui::Selectable(label.c_str(), review.selected == i, ImGuiSelectableFlags_SpanAllColumns)) {
        review.selected = i;
        const bool active_pixels = DrivingAlignmentCamera(active, mark) != nullptr;
        const bool source_pixels = DrivingAlignmentCamera(base, mark) != nullptr;
        if (active_pixels || source_pixels) {
          SetPosition(mark.frame);
          state.calibration.SelectChannel(mark.channel);
          state.preview_source_calibration = !active_pixels && source_pixels;
          review.restore = mark;
          review.error.clear();
        } else review.error = "Choose a calibration profile that uses this landmark's image.";
      }
      ImGui::PopID();
      ImGui::TableNextColumn(); ImGui::TextUnformatted(mark.channel.c_str());
      ImGui::TableNextColumn(); value(residual.source_px);
      ImGui::TableNextColumn(); value(residual.active_px);
    }
    ImGui::EndTable();
  }
  if (review.selected && ImGui::SmallButton("Remove selected landmark")) {
    auto revised = review.landmarks;
    revised.erase(revised.begin() + static_cast<std::ptrdiff_t>(*review.selected));
    if (UpdateAlignmentLandmarks(std::move(revised))) review.selected.reset();
  }
}

void DrawCalibration(const fs::path& datasets)
{
  if (!state.base_scene || !state.scene) { ChooseRecordingButton(); return; }
  const auto& base = *state.base_scene;
  const auto root = datasets.parent_path() / "driving-calibrations";
  LoadAlignmentLandmarks(root, base);
  const bool wide = ImGui::GetContentRegionAvail().x >= 930.f;
  if (!ImGui::BeginTable("##CalibrationViews", wide ? 2 : 1, ImGuiTableFlags_Resizable | ImGuiTableFlags_BordersInnerV)) return;
  if (wide) {
    ImGui::TableSetupColumn("Calibration", ImGuiTableColumnFlags_WidthFixed, 550.f);
    ImGui::TableSetupColumn("Projection", ImGuiTableColumnFlags_WidthStretch);
  }
  ImGui::TableNextColumn();
  try {
    const auto& original = base.recording->frames.at(base.frames.at(state.cursor));
    const auto choice = state.calibration.Draw(root, base, *state.scene, original,
        FrameAt(state.cursor), state.replay.Running() || state.evaluator.Running());
    if (choice) {
      auto selected = SceneWithCalibration(base, choice->profile);
      state.replay.Select(selected, datasets.parent_path() / "driving-perception", state.model);
      state.road.Reset();
      ClearDetectionChecks();
      state.live_scene_manifest.clear();
      state.scene = std::move(selected);
      state.calibration.Select(choice->profile);
      state.comparison = nullptr;
      SelectComparisonModel(datasets, std::nullopt);
      state.completed_models.clear();
      state.evaluation_fresh = false;
      state.error.clear();
      state.selected.clear();
      state.sensors.Reset();
      SetPosition(state.cursor);
    }
  } catch (const std::exception& problem) { state.error = problem.what(); }
  DrawAlignmentLandmarks(base, *state.scene);
  ImGui::TableNextColumn();
  ImGui::PushID("Calibration preview");
  ImGui::SeparatorText("LiDAR projection");
  if (state.calibration.Active()) {
    ImGui::Checkbox("Show source calibration", &state.preview_source_calibration);
  }
  const bool source = state.calibration.Active() && state.preview_source_calibration;
  const auto& preview_scene = source ? base : *state.scene;
  const auto& preview_frame = preview_scene.recording->frames.at(preview_scene.frames.at(state.cursor));
  const auto& channel = state.calibration.Channel();
  const auto camera = std::find_if(preview_frame.cameras.begin(), preview_frame.cameras.end(), [&](const auto& view) {
    return view.channel == channel && view.geometry.has_value();
  });
  if (camera == preview_frame.cameras.end()) ImGui::TextDisabled("This camera has no projection for the selected frame.");
  else {
    const auto key = std::tuple{preview_scene.recording->manifest, preview_frame.token, channel};
    if (state.calibration_preview_key != key) {
      state.calibration_preview.Select(preview_frame, channel);
      state.calibration_preview_key = key;
    }
    const auto& original = base.recording->frames.at(base.frames.at(state.cursor));
    const auto original_camera = std::find_if(original.cameras.begin(), original.cameras.end(), [&](const auto& view) {
      return view.channel == channel && view.geometry.has_value();
    });
    const auto* source_camera = state.calibration.Active() && !source && original_camera != original.cameras.end()
                               ? &*original_camera : nullptr;
    if (state.calibration_preview.Channel() == channel) {
      if (auto restore = std::exchange(state.alignment.restore, {}))
        state.calibration_preview.RestoreCalibrationLandmark(*restore);
      if (auto mark = state.calibration_preview.DrawCalibrationPreview(preview_frame, source_camera)) {
        mark->frame = state.cursor;
        auto revised = state.alignment.landmarks;
        auto existing = std::find_if(revised.begin(), revised.end(), [&](const auto& item) {
          return SameDrivingAlignmentReturn(item, *mark);
        });
        const auto index = static_cast<std::size_t>(existing - revised.begin());
        if (existing == revised.end()) revised.push_back(std::move(*mark));
        else *existing = std::move(*mark);
        if (UpdateAlignmentLandmarks(std::move(revised))) state.alignment.selected = index;
      }
    } else ImGui::TextDisabled("The selected camera image is unavailable.");
  }
  ImGui::PopID();
  ImGui::EndTable();
}
}

SceneActivity DrivingSceneActivity()
{
  if (state.tab != Tab::Scene || state.parking_scene || !state.scene || state.sensors.Loading()) return SceneActivity::Active;
  if (state.run_diff.clip) return SceneActivity::Active;
  if (!state.playing) return SceneActivity::Paused;
  // Only poll the frame already admitted by UpdatePlayback. While the next
  // one is processing, the cursor still points at the last complete frame.
  if (!state.live_active || !state.live.Running() || (state.live_result && !state.processing_frame))
    return SceneActivity::Active;
  const auto pending = state.processing_frame.value_or(state.cursor);
  if (pending >= state.scene->frames.size() || state.live.HasFrame(state.scene->frames[pending]))
    return SceneActivity::Active;
  return SceneActivity::WaitingForResult;
}

void OpenDrivingStudio(bool use_active)
{
  OpenWorkspacePage("Driving perception");
  state.open = true;
  state.use_active = use_active;
  if (use_active) state.parking_scene = false;
  if (use_active || !state.scene) state.tab = Tab::Scene;
}

void OpenDrivingLibrary()
{
  OpenDrivingStudio();
  state.lidar_library.Close();
  state.recording_tool = RecordingTool::Library;
  state.video_review = false;
  state.tab = Tab::Recordings;
}

void OpenDrivingParkingRecordings()
{
  OpenDrivingLibrary();
  ClearDatasetFilters();
  state.dataset_filter = "ParkRecon3D";
}

void OpenDrivingLidarTraining()
{
  OpenDrivingLibrary();
  if (!state.training) state.training = std::make_unique<lidar_viewer::TrainingWorkspace>();
  state.recording_tool = RecordingTool::Training;
}

void OpenDrivingLidarBenchmark()
{
  OpenDrivingLibrary();
  if (!state.benchmark) state.benchmark = std::make_unique<lidar_viewer::BenchmarkWorkspace>();
  state.recording_tool = RecordingTool::Benchmark;
}

void OpenDrivingLidarExamples(bool motion_only)
{
  OpenDrivingLibrary();
  ClearDatasetFilters();
  state.sensor_filter = SensorGroup::LidarOnly;
  state.motion_only = motion_only;
}

void OpenDrivingCameraExamples()
{
  OpenDrivingLibrary();
  ClearDatasetFilters();
  state.sensor_filter = SensorGroup::CameraOnly;
}

void OpenDrivingRecordingPicker(const fs::path& datasets, bool folder)
{
  OpenDrivingLibrary();
  if (state.picker.Active() || state.opening_recording.valid() || state.lidar_library.Pending() || state.acquisition.Running()) return;
  if (folder) state.picker.OpenDirectory(datasets);
  else state.picker.OpenFile(datasets);
}

void OpenDrivingSamplePicker(const fs::path& datasets)
{
  if (state.picker.Active() || state.opening_recording.valid() || state.lidar_library.Pending() || state.acquisition.Running()) return;
  OpenDrivingRecordingPicker(datasets, true);
  state.picking_samples = true;
}

void OpenDrivingPointCloudTools()
{
  OpenDrivingStudio(!state.scene);
  state.scene_shortcut = SceneShortcut::PointCloud;
}

void OpenDrivingFusionTools()
{
  OpenDrivingStudio(!state.scene);
  state.scene_shortcut = SceneShortcut::Fusion;
}

void OpenDrivingMapping()
{
  OpenDrivingStudio(!state.scene);
  state.scene_shortcut = SceneShortcut::Mapping;
}

void OpenDrivingLabels()
{
  OpenDrivingStudio(!state.scene);
  state.scene_shortcut = SceneShortcut::Labels;
}

bool CanRunSceneCommand(SceneCommand command)
{
  if (state.parking_scene) return false;
  if (command == SceneCommand::Evaluation && state.scene && HasLidarEvaluation(*state.scene)) return true;
  if (!state.scene || !state.scene->paired_frames) return false;
  return command != SceneCommand::Alpamayo ||
         (state.sensors.IsScene3D() && !state.alpamayo.Running() && HasCaptureEgoPose(FrameAt(state.cursor)));
}

void RunSceneCommand(SceneCommand command)
{
  if (!CanRunSceneCommand(command)) return;
  if (!WorkspacePageActive("Driving perception")) OpenDrivingStudio();
  state.tab = Tab::Scene;
  if (command == SceneCommand::Alpamayo) state.plan_requested = true;
  else OpenSceneTool(command == SceneCommand::Calibration ? PlaybackPanel::Calibration : PlaybackPanel::Evaluation);
}

void UseDrivingToolContext()
{
  if (state.base_scene && !state.parking_scene) SelectSessionToolContext(state.base_scene->recording,
    state.base_scene->frames.at(state.cursor), state.sensors.Channel());
}

void DrawModelShortcut(float available)
{
  const auto& style = ImGui::GetStyle();
  const auto pipeline = PipelineFor(state.model);
  const bool camera = pipeline.camera != CameraDetector::Off;
  const float padding = style.FramePadding.x * 2.f + style.ItemSpacing.x;
  if (available < padding + ImGui::CalcTextSize("Models").x) return;
  // Reserve the status width even while paused, so starting inference won't shift the views.
  const float status_width = ImGui::CalcTextSize("Running inference…").x + ImGui::GetFontSize();
  const float budget = available - padding - status_width;
  std::string label = camera ? std::string(CameraName(pipeline.camera)) + "  ·  " : "";
  label += LidarName(pipeline.lidar);
  if (!SupportsDrivingModel(*state.scene, state.model)) label = "Choose models";
  else if (OfflineOnly(state.model)) label = "Offline · " + std::string(FusionInfo(pipeline.fusion).name);
  else if (!state.analyze_on_play && !state.live_result && !state.infer_once) label = "Sensors only";
  else if (pipeline.fusion != FusionMethod::Standard) {
    const auto with_fusion = label + "  ·  " + FusionInfo(pipeline.fusion).name;
    if (ImGui::CalcTextSize(with_fusion.c_str()).x <= budget) label = with_fusion;
  }
  const bool editing = state.panels.Checking() && state.check_tab == CheckTab::Labels && state.track_labels;
  if (editing || ImGui::CalcTextSize(label.c_str()).x > budget) label = "Models";

  const bool open = state.panels.Current() == PlaybackPanel::Analysis && !state.sidebar_hidden;
  ImGui::SameLine();
  if (open) ImGui::PushStyleColor(ImGuiCol_Button, ImGui::GetStyleColorVec4(ImGuiCol_HeaderActive));
  if (ImGui::Button((label + "###ObjectModels").c_str())) {
    const bool reveal = state.sidebar_hidden && state.panels.Current() == PlaybackPanel::Analysis;
    state.sidebar_hidden = false;
    if (!reveal) SelectPanel(PlaybackPanel::Analysis);
  }
  if (open) ImGui::PopStyleColor();
  ImGui::SetItemTooltip("Choose detection models\nCamera   %s\nLiDAR      %s\nFusion     %s",
                        CameraName(pipeline.camera), LidarName(pipeline.lidar),
                        camera ? FusionInfo(pipeline.fusion).name : "Off");
}

void DrawDownloadHeader(float space)
{
  auto* summary = state.downloads.Summary();
  if (!summary || !BrowsingDatasets()) return;
  const auto& transfer = *summary;
  const auto& row = transfer.item.row;
  const auto& progress = transfer.progress;
  const float gap = ImGui::GetFontSize();
  const float available = space - 2.f * gap - 2.f * ImGui::GetStyle().FramePadding.x;
  auto fits = [&](const std::string& label) { return ImGui::CalcTextSize(label.c_str()).x <= available; };
  std::string label = DownloadStatus(transfer);
  if (!fits(label)) label = "Status";
  if (!fits(label)) return;
  const auto name = state.downloads.Paused() ? std::string("Downloads  ·  ") : row.dataset + "  ·  ";
  if (fits(name + label)) label = name + label;
  if (const auto count = state.downloads.Waiting()) {
    auto suffix = "  ·  " + std::to_string(count) + (state.downloads.Paused() ? "" : " queued");
    if (fits(label + suffix)) label += suffix;
  } else if (!transfer.Active() && state.downloads.Items().size() > 1) {
    auto summary_label = "Downloads  ·  " + std::to_string(state.downloads.Items().size());
    if (fits(summary_label)) label = summary_label;
  }
  if (transfer.Active()) {
    for (const auto& text : {DatasetProgressText(progress), DownloadSpeed(transfer)}) {
      if (text.empty()) continue;
      if (!fits(label + "    " + text)) break;
      label += "    " + text;
    }
  }
  ImGui::SameLine(0.f, gap);
  if (ImGui::Button((label + "###DatasetStatus").c_str())) state.show_transfer = true;
  if (transfer.Active() && progress.HasProgress()) {
    auto lo = ImGui::GetItemRectMin(), hi = ImGui::GetItemRectMax();
    ImGui::GetWindowDrawList()->AddLine({lo.x, hi.y}, {lo.x + (hi.x - lo.x) * progress.Fraction(), hi.y},
                                       ImGui::GetColorU32(ImGuiCol_CheckMark), 2.f);
  }
  ImGui::SetItemTooltip("%s · %s", row.dataset.c_str(), row.title.c_str());
}

void DrawDrivingHeader(float right)
{
  const float font = ImGui::GetFontSize();
  const float gap = font * .5f;
  ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, {gap, font * .375f});
  const bool paired = state.tab == Tab::Scene && !state.parking_scene && state.scene && state.scene->paired_frames;
  if (right - ImGui::GetCursorPosX() >= font * (paired ? 56.f : 33.f)) {
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted(ProductName);
    ImGui::SameLine(0.f, font * 1.25f);
  }
  const auto tab = [](const char* label, Tab target) {
    const bool selected = state.tab == target;
    ImGui::PushStyleColor(ImGuiCol_Button, selected ? ImGui::GetStyleColorVec4(ImGuiCol_Header) : ImVec4{});
    if (ImGui::Button(label)) {
      if (target == Tab::Recordings) {
        state.recording_tool = RecordingTool::Library;
        state.lidar_library.Close();
        state.video_review = false;
        state.focus_search = true;
      }
      state.tab = target;
    }
    ImGui::PopStyleColor();
    if (selected) {
      const auto lo = ImGui::GetItemRectMin(), hi = ImGui::GetItemRectMax();
      ImGui::GetWindowDrawList()->AddLine({lo.x + 2.f, hi.y}, {hi.x - 2.f, hi.y},
                                          ImGui::GetColorU32(ImGuiCol_CheckMark), 2.f);
    }
  };
  tab("Scene", Tab::Scene);
  ImGui::SameLine(0.f, 2.f);
  tab("Datasets", Tab::Recordings);
  if (auto* summary = state.downloads.Summary(); summary && state.tab == Tab::Scene) {
    const auto& transfer = *summary;
    const auto lo = ImGui::GetItemRectMin(), hi = ImGui::GetItemRectMax();
    if (transfer.Active() && transfer.progress.HasProgress()) {
      const auto width = std::max(2.f, transfer.progress.Fraction() * (hi.x - lo.x));
      ImGui::GetWindowDrawList()->AddLine({lo.x, hi.y}, {lo.x + width, hi.y},
                                         ImGui::GetColorU32(ImGuiCol_CheckMark), 2.f);
    } else if (transfer.phase != DownloadPhase::Cancelled) {
      const auto color = transfer.phase == DownloadPhase::Failed ? ImGuiCol_PlotHistogram : ImGuiCol_CheckMark;
      ImGui::GetWindowDrawList()->AddCircleFilled({hi.x - 3.f, lo.y + 3.f}, 2.5f, ImGui::GetColorU32(color));
    }
    ImGui::SetItemTooltip("%s · %s", transfer.item.row.dataset.c_str(), DownloadStatus(transfer).c_str());
  } else if (state.base_scene && !state.parking_scene)
    ImGui::SetItemTooltip("%s · %s", state.base_scene->dataset.c_str(), state.base_scene->title.c_str());
  const auto space = [&] { return right - (ImGui::GetItemRectMax().x - ImGui::GetWindowPos().x); };

  DrawDownloadHeader(space());
  state.compact_header = true;
  state.status_in_header = false;
  if (state.tab == Tab::Scene && state.parking_scene) {
    ImGui::SameLine();
    ImGui::AlignTextToFramePadding();
    ImGui::TextDisabled("%s", surround::ParkingSceneName());
    if (state.scene) {
      ImGui::SameLine();
      if (ImGui::SmallButton("Close##Parking")) state.parking_scene = false;
      ImGui::SetItemTooltip("Return to the previous recording");
    }
  } else if (state.tab == Tab::Scene && state.scene) {
    const bool has_layout = state.scene->images && state.scene->scans;
    if (has_layout && space() >= 15.f * font) {
      const auto edge = ImGui::GetItemRectMax();
      ImGui::GetWindowDrawList()->AddLine({edge.x + font, edge.y - ImGui::GetFrameHeight() + 2.f},
                                          {edge.x + font, edge.y - 2.f}, ImGui::GetColorU32(ImGuiCol_Separator));
      ImGui::SameLine(0.f, 2.f * font);
      const bool models = state.scene->paired_frames && !ActiveSceneToolLabel();
      const float width = right - ImGui::GetCursorPosX();
      const float shortcut = ImGui::CalcTextSize("Models").x + 2.f * ImGui::GetStyle().FramePadding.x + gap;
      const float status = ImGui::CalcTextSize("Running inference…").x + font;
      const float reserve = width >= 17.f * font + shortcut + status ? shortcut + status : shortcut;
      DrawSceneLayout(width - (models && width >= 14.f * font + shortcut ? reserve : 0.f));
      if (models) DrawModelShortcut(space());
      state.compact_header = false;
    }
    state.status_in_header = DrawPerceptionStatus(std::max(0.f, space()));
  }
  ImGui::PopStyleVar();
}

void DrawDrivingStudio(const fs::path& datasets, const std::shared_ptr<const PreparedSession>& active, std::size_t active_frame)
{
  if (state.recent_file.empty() && !datasets.empty()) {
    state.recent_file = datasets.parent_path() / "driving-recent.json";
    LoadRecentRecording();  // Also restore layouts for command-line and directly opened sessions.
  }
  try {
    state.road.Poll();
    PollPedestrianProposal();
    PollDrivingLabels();
    const bool analyzing = state.replay.Running();
    state.replay.Poll();
    state.live.Poll();
    state.run_diff.Poll();
    if (!state.run_diff.first.empty() && (state.run_diff.first != state.replay.Directory() ||
        !state.comparison_model || state.run_diff.second != state.comparison_replay.Directory())) state.run_diff.Clear();
    PollDetectionChecks();
    PollAlpamayo();
    if (analyzing && !state.replay.Running()) {
      state.evaluation_fresh = false;
      if (state.model_before_comparison) {
        if (state.replay.Complete()) QueueComparisonModel(datasets);
        else {
          const auto original = *state.model_before_comparison;
          state.model_before_comparison.reset();
          state.comparison_queue.clear();
          state.error = state.replay.Status();
          if (std::exchange(state.preparing_differences, false)) {
            state.model = original;
            state.replay.Select(*state.scene, datasets.parent_path() / "driving-perception", original);
            state.result.reset();
          }
        }
      }
    }
    if (state.model_setup && !state.model_setup->Progress().Active()) {
      const auto setup = state.model_setup->Progress();
      state.model_setup.reset();
      if (setup.stage == lidar_viewer::DetectorSetupStage::Failed) state.error = setup.error;
      state.model_checked = false;
      if (const auto goal = std::exchange(state.model_setup_goal, {}); goal && setup.stage == lidar_viewer::DetectorSetupStage::Ready) {
        if (*goal == ModelSetupGoal::Compare)
          StartModelComparison(datasets, state.comparison_scope);
        else if (*goal == ModelSetupGoal::Differences)
          StartDifferenceScan(datasets);
        else if (*goal == ModelSetupGoal::Analyze) {
          state.replay.Select(*state.scene, datasets.parent_path() / "driving-perception", state.model);
          StartPerception();
        }
      }
      if (setup.stage != lidar_viewer::DetectorSetupStage::Ready) state.playing = false;
    }
    PollQueuedDetectionCheck(datasets);
    PollEvaluation();
    PollEventSearch();
    if (std::exchange(state.plan_requested, false)) StartAlpamayo(datasets);
    try {
      PollAcquisition(datasets, active);
      HandleOpen(datasets, active, active_frame);
    } catch (const std::exception& problem) {
      if (!Transferring()) throw;
      state.downloads.Active()->Fail(problem.what());
    }
    if (const auto shortcut = std::exchange(state.scene_shortcut, {})) {
      state.parking_scene = false;
      state.video_review = false;
      state.sidebar_hidden = false;
      state.tab = Tab::Scene;
      if (*shortcut == SceneShortcut::Labels && state.scene) {
        state.playing = false;
        ClearDetectionCase();
        state.sensors.CloseSensorTools();
        state.sensors.ShowScans();
        state.panels.Open(PlaybackPanel::Review);
        state.check_tab = CheckTab::Labels;
      } else if (*shortcut == SceneShortcut::Fusion && state.scene && state.scene->paired_frames) {
        state.panels.Open(PlaybackPanel::Camera);
        state.sensors.OpenFusionTools(FrameAt(state.cursor));
      } else if (state.scene && (*shortcut == SceneShortcut::Mapping ? state.scene->CanMap() : state.scene->scans > 0)) {
        const auto next = *shortcut == SceneShortcut::Mapping ? PlaybackPanel::Map : PlaybackPanel::LiDAR;
        if (state.panels.Current() != next) SelectPanel(next);
      } else state.tab = Tab::Recordings;
    }
    if (state.scan.valid() && state.scan.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
      state.catalog = state.scan.get();
      if (!state.catalog_ready && !datasets.empty())
        state.download_queue_file.Restore(datasets.parent_path() / "dataset-downloads.json", state.catalog, state.downloads);
      state.catalog_ready = true;
      state.open_initial_scene = !state.scene;
      if (std::exchange(state.refresh_queued, false)) Refresh(datasets, active);
    }
  } catch (const std::exception& problem) { state.error = problem.what(); }
  if (BeginWorkspacePage("Driving perception")) {
    const float scale = ImGui::GetFontSize() / 16.f;
    ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, {7.f * scale, 4.f * scale});
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, {8.f * scale, 6.f * scale});
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, {10.f * scale, 8.f * scale});
    if (!state.error.empty()) ImGui::TextWrapped("%s", state.error.c_str());
    if (state.tab == Tab::Scene) {
      try {
        if (!state.parking_scene && !state.scene) OpenInitialScene(datasets);
        if (state.parking_scene) {
          DrawSceneRail(true);
          const bool visible = ImGui::BeginChild("##ParkingScene");
          SceneChild end;
          if (visible) surround::DrawParkingScene(datasets.parent_path(),
                                                  !state.sidebar_hidden && state.parking_analysis);
        } else if (state.scene) {
          UpdatePlayback(datasets);
          HandleIncidentShortcuts();
          if (state.compact_header) DrawSceneLayout(ImGui::GetContentRegionAvail().x);
          if (!state.status_in_header) DrawPerceptionStatus();
          const auto& style = ImGui::GetStyle();
          const float width = ImGui::GetContentRegionAvail().x;
          const bool inline_timeline = (state.selected.empty() || state.selected_incident || SelectedDifference()) &&
                                       width >= 32.f * ImGui::GetFontSize();
          const float transport_rows = state.scene->frames.size() == 1 || inline_timeline ? 1.f :
                                       !ActiveSceneToolLabel() && width < 300.f ? 3.f : 2.f;
          const float transport_height = transport_rows * ImGui::GetFrameHeightWithSpacing() + style.WindowPadding.y * 2.f;
          struct EndChild { ~EndChild() { ImGui::EndChild(); } };
          const auto* tool = ActiveSceneToolLabel();
          {
            const auto child_id = tool ? std::string("##PerceptionTool") + tool : "##PerceptionBody";
            const bool visible = ImGui::BeginChild(child_id.c_str(), {0.f, -transport_height - style.ItemSpacing.y});
            EndChild end;
            if (visible) DrawPerceptionBody(datasets);
          }
          {
            const bool visible = ImGui::BeginChild("##PlaybackTransport", {0.f, transport_height}, ImGuiChildFlags_Borders);
            EndChild end;
            if (visible) DrawPlaybackTransport(inline_timeline);
          }
        } else {
          DrawSceneRail(false);
          const bool visible = ImGui::BeginChild("##Start");
          SceneChild end;
          if (visible) DrawSceneStart();
        }
      } catch (const std::exception& problem) {
        state.error = problem.what();
        state.playing = false;
        state.run_diff.clip.reset();
      }
    } else {
      try {
        DrawSceneRail(false);
        const bool visible = ImGui::BeginChild("##DatasetContent");
        SceneChild end;
        if (visible) DrawCatalog(datasets, active);
      }
      catch (const std::exception& problem) { state.error = problem.what(); }
      if (state.tab == Tab::Recordings) state.playing = false;
      state.run_diff.clip.reset();
    }
    ImGui::PopStyleVar(3);
    EndWorkspacePage();
  } else {
    state.playing = false;
    state.run_diff.clip.reset();
  }
  // Publish one snapshot for the next frame's header, table and popup.
  PollDatasetPreview();
  TickDownload(datasets);
  if (ImGui::GetTime() >= state.retry_queue_sync) {
    try { state.download_queue_file.Sync(state.downloads); }
    catch (const std::exception& problem) {
      state.retry_queue_sync = ImGui::GetTime() + 10.;
      state.error = std::string("Could not save the download queue. ") + problem.what();
    }
  }
}

void ReleaseDrivingStudio()
{
  ReleaseDatasetPreview();
  state.pin.reset();
  SaveRecentRecording();
  ReleaseDashcam();
  state.training.reset();
  state.benchmark.reset();
  state.road.Reset();
  state.sensors.Reset();
  state.calibration_preview.Reset();
  state.playing = false;
  state.picker.Cancel();
  state.replay.Cancel();
  StopLiveInference();
  ClearAlpamayo();
  state.history.Clear();
  state.acquisition.Cancel();
  state.evaluator.Cancel();
  state.event_finder.Cancel();
  ClearDetectionChecks();
  state.pedestrian_proposer.Cancel();
  if (state.model_setup) state.model_setup->Cancel();
}
}
