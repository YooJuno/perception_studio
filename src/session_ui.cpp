#include "perception/lidar_session.hpp"
#include "perception/loop_review.hpp"
#include "perception/session_quality.hpp"
#include "boreas_examples_ui.hpp"
#include "lidar_research_ui.hpp"
#include "mapping_review_ui.hpp"
#include "nuscenes_import_ui.hpp"
#include "nuscenes_track_review_ui.hpp"
#include "session_detection_ui.hpp"
#include "session_review_bundle_ui.hpp"
#include "session_labels.hpp"
#include "camera_lidar_preview.hpp"
#include "track_review.hpp"
#include "tracking_evaluation.hpp"
#include "static_map.hpp"
#include "static_map_ui.hpp"

#include <imgui.h>
#include <lidar_viewer/file_dialog.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <future>
#include <limits>
#include <set>
#include <stdexcept>
#include <utility>

namespace perception {
namespace {
std::shared_ptr<const PreparedSession> active_session;
std::size_t active_frame{};
std::string active_camera;
std::filesystem::path active_review_root;
bool active_lidar_scene{};
std::vector<std::size_t> active_scene_indices;
std::optional<LidarSessionSource> next_lidar_scene;
std::optional<NativeLidarView> remembered_lidar_view;
lidar_viewer::FileDialog picker;
enum class PickInput {Session, NuScenes, Quality, Labels, Tracks, MappingReport, LoopReport};
PickInput pick_input{};
std::future<PreparedSession> loading;
std::shared_ptr<const PreparedSession> pending_session;
std::filesystem::path pending_review_root;
int selected_frame = 1;
std::string requested_frame;
bool pending_lidar_frame{};
bool show_dialog{};
std::string error;

const SessionCamera* PreparedVisionCamera(const SessionFrame& frame, const std::filesystem::path& input)
{
  if (input.empty()) return nullptr;
  const auto normalized = input.lexically_normal();
  const auto labels = active_review_root.empty() ? std::filesystem::path{}
                                                 : SessionLabelDirectory(frame, active_review_root);
  for (const auto& camera : frame.cameras) {
    if (camera.image.lexically_normal() == normalized ||
        (!labels.empty() && (labels / std::filesystem::u8path(camera.channel + ".jpg")).lexically_normal() == normalized)) {
      return &camera;
    }
  }
  return nullptr;
}

struct PreparedVisionMatch {
  const SessionFrame& frame;
  const SessionCamera& camera;
};

std::optional<PreparedVisionMatch> MatchingPreparedVisionFrame(const std::filesystem::path& input, std::string_view token,
    std::int64_t timestamp_ns, std::string_view timestamp_domain, std::string_view coordinates)
{
  if (!active_session || timestamp_domain.empty() || (coordinates != "lidar_flu" && coordinates != "world")) return {};
  const auto& frame = active_session->frames.at(active_frame);
  if (frame.token != token || frame.timestamp_ns != timestamp_ns || frame.timestamp_domain != timestamp_domain ||
      (coordinates == "world" && !frame.world_from_lidar)) return {};
  const auto* camera = PreparedVisionCamera(frame, input);
  if (!camera) return {};
  return PreparedVisionMatch{frame, *camera};
}

void OpenCurrentCameraLidarPreview(std::string_view preferred_camera = {})
{
  try {
    OpenCameraLidarPreview(active_session, active_frame, preferred_camera);
  } catch (const std::exception& problem) {
    error = problem.what();
    selected_frame = static_cast<int>(active_frame + 1);
    show_dialog = true;
  }
}

void DetachPreparedSession()
{
  active_session.reset();
  active_frame = 0;
  active_camera.clear();
  active_review_root.clear();
  active_lidar_scene = false;
  active_scene_indices.clear();
  next_lidar_scene.reset();
}

bool OpenPreparedSessionPicker()
{
  try {
    error.clear();
    pending_session.reset();
    pending_review_root = active_review_root;
    pick_input = PickInput::Session;
    picker.OpenFile(active_session ? active_session->manifest.parent_path() : std::filesystem::current_path());
    return true;
  } catch (const std::exception& problem) {
    error = problem.what();
    selected_frame = active_session ? static_cast<int>(active_frame + 1) : 1;
    show_dialog = true;
    return false;
  }
}

std::filesystem::path DatasetTracklets()
{
  if (!active_session) return {};
  const auto& frame = active_session->frames.at(active_frame);
  for (const auto& root : {active_review_root, LocalSessionLabels(*active_session)}) {
    if (root.empty()) continue;
    const auto tracks = SessionLabelDirectory(frame, root).parent_path() / "tracklets.jsonl";
    std::error_code status;
    if (std::filesystem::is_regular_file(tracks, status)) return tracks;
  }
  return {};
}

std::filesystem::path DrivingDatasets()
{
#ifdef _WIN32
  const auto* data = _wgetenv(L"LOCALAPPDATA");
  return data ? std::filesystem::path(data) / L"Perception Studio/datasets" : std::filesystem::path{};
#else
  const auto* home = std::getenv("HOME");
  if (!home) return {};
#ifdef __APPLE__
  return std::filesystem::path(home) / "Library/Application Support/Perception Studio/datasets";
#else
  return std::filesystem::path(home) / ".local/share/perception-studio/datasets";
#endif
#endif
}

void LoadSessionForDialog(std::filesystem::path path, std::string_view frame = {})
{
  error.clear();
  pick_input = PickInput::Session;
  requested_frame.assign(frame);
  pending_lidar_frame = !frame.empty();
  pending_session.reset();
  pending_review_root.clear();
  loading = std::async(std::launch::async, ReadPreparedSession, std::move(path));
  show_dialog = true;
}

void DrawPreparedScenes(const PreparedSession& session)
{
  const auto& current = session.frames.at(static_cast<std::size_t>(selected_frame - 1)).scene;
  const bool multiple = std::any_of(session.frames.begin(), session.frames.end(),
                                    [&](const auto& frame) {return frame.scene != current;});
  if (!multiple) {
    ImGui::TextUnformatted(current.c_str());
    return;
  }
  ImGui::SetNextItemWidth(300.f);
  if (!ImGui::BeginCombo("Scene", current.c_str())) return;
  std::set<std::string_view> names;
  for (std::size_t index = 0; index < session.frames.size(); ++index) {
    const auto& name = session.frames[index].scene;
    if (names.emplace(name).second && ImGui::Selectable(name.c_str(), name == current)) {
      selected_frame = static_cast<int>(index + 1);
      error.clear();
    }
  }
  ImGui::EndCombo();
}

void DrawDrivingExamples(bool available)
{
  if (!ImGui::BeginMenu("Driving examples", available)) return;
  const auto datasets = DrivingDatasets();
  const std::pair<const char*, std::vector<const char*>> examples[] = {
    {"KITTI · City traffic", {"prepared-city"}},
    {"KITTI · Residential", {"prepared-residential-900", "prepared-residential"}},
    {"KITTI · Highway", {"prepared-highway-900", "prepared-highway-540", "prepared-road-0042"}},
    {"nuScenes · Mini", {"nuscenes-mini/prepared"}},
    {"Boreas Objects · Toronto 01", {"prepared-boreas-continuous-71s", "prepared-boreas-71s"}},
    {"Boreas Objects · Toronto 02", {"prepared-boreas-continuous-59s", "prepared-boreas-59s"}},
    {"Boreas · 2020-11-26 reference", {"prepared-boreas-revisit/reference", "prepared-boreas-revisit-sample/reference"}},
    {"Boreas · 2021-07-27 revisit", {"prepared-boreas-revisit/revisit", "prepared-boreas-revisit-sample/revisit"}},
  };
  for (const auto& [name, folders] : examples) {
    for (const auto* folder : folders) {
      std::error_code status;
      const auto manifest = datasets / folder / "frames.jsonl";
      if (datasets.empty() || !std::filesystem::is_regular_file(manifest, status)) continue;
      if (ImGui::MenuItem(name)) {
        pick_input = PickInput::Session;
        LoadSessionForDialog(manifest);
      }
      break;
    }
  }
  if (!datasets.empty()) {
    if (const auto imported = DrawImportedNuScenes(datasets / "nuscenes-imports")) {
      pick_input = PickInput::Session;
      LoadSessionForDialog(*imported);
    }
    if (ImGui::MenuItem("Download nuScenes Mini...")) OpenNuScenesMiniDownload();
    if (ImGui::MenuItem("Import nuScenes folder...")) {
      try {
        pick_input = PickInput::NuScenes;
        const auto local = datasets / "nuscenes-mini" / "raw";
        picker.OpenDirectory(std::filesystem::is_directory(local) ? local : datasets);
      } catch (const std::exception& problem) {
        error = problem.what();
        show_dialog = true;
      }
    }
  }
  DrawBoreasInstall(datasets);
  ImGui::EndMenu();
}

void CheckFrame(const PreparedSession& session, std::size_t index, const std::filesystem::path& review_root,
                Workspace workspace)
{
  if (index >= session.frames.size() || session.frames.size() > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    throw std::runtime_error("Session frame is outside the frame list");
  }
  if (!review_root.empty() && !std::filesystem::is_directory(review_root)) {
    throw std::runtime_error("The candidate labels folder could not be opened");
  }
  const auto& frame = session.frames[index];
  if (workspace == Workspace::Vision) {
    SessionInput(frame, workspace, review_root);
  } else if (!review_root.empty()) {
    const auto labels = SessionLabelDirectory(frame, review_root) / "scene.json";
    if (std::filesystem::is_regular_file(labels)) ReadSessionLabelScene(labels, frame);
  }
  SessionInput(frame, Workspace::Lidar);
}

LidarSessionSource PrepareScene(const PreparedSession& session, std::size_t index,
                               std::vector<std::size_t>& indices)
{
  const auto& scene = session.frames.at(index).scene;
  std::vector<const SessionFrame*> frames;
  std::vector<std::size_t> scene_indices;
  LidarSessionSource source;
  for (std::size_t item = 0; item < session.frames.size(); ++item) {
    if (session.frames[item].scene != scene) continue;
    if (item == index) source.selected = frames.size();
    frames.push_back(&session.frames[item]);
    scene_indices.push_back(item);
  }
  if (frames.size() < 2) throw std::runtime_error("The selected scene needs at least two LiDAR scans");
  source.frames = MakeLidarFrames(frames, 0, frames.size());
  AttachPreparedMotion(session, *frames.front(), source.frames);
  source.manifest = session.manifest;
  source.name = scene;
  std::vector<std::int64_t> intervals;
  intervals.reserve(frames.size() - 1);
  for (std::size_t item = 1; item < frames.size(); ++item) {
    intervals.push_back(*frames[item]->timestamp_ns - *frames[item - 1]->timestamp_ns);
  }
  const auto median = intervals.begin() + intervals.size() / 2;
  std::nth_element(intervals.begin(), median, intervals.end());
  source.frames_per_second = 1e9 / static_cast<double>(*median);
  indices = std::move(scene_indices);
  return source;
}

void PollFilePicker()
{
  try {
    if (auto picked = picker.Poll()) {
      if (!picked->error.empty()) throw std::runtime_error(picked->error);
      if (!picked->path.empty()) {
        if (pick_input == PickInput::NuScenes) {
          OpenNuScenesImport(picked->path);
          return;
        }
        if (pick_input == PickInput::LoopReport) {
          OpenLoopReview(picked->path);
          return;
        }
        if (pick_input == PickInput::Quality) {
          OpenSessionQuality(picked->path);
          return;
        }
        if (pick_input == PickInput::Tracks) {
          if (!active_session) throw std::runtime_error("Open a prepared recording first");
          OpenTrackReview(active_session, picked->path);
          return;
        }
        if (pick_input == PickInput::MappingReport) {
          if (!active_session) throw std::runtime_error("Open a prepared recording first");
          OpenMappingReport(picked->path, *active_session);
          return;
        }
        if (pick_input == PickInput::Labels) {
          pending_review_root = std::filesystem::absolute(picked->path);
          selected_frame = static_cast<int>(active_frame + 1);
        } else {
          LoadSessionForDialog(std::move(picked->path));
        }
        show_dialog = true;
      }
    }
    if (loading.valid() && loading.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
      const auto frame = std::exchange(requested_frame, {});
      auto new_session = loading.get();
      if (new_session.frames.size() > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::runtime_error("The frame list is too large");
      }
      pending_session = std::make_shared<PreparedSession>(std::move(new_session));
      pending_review_root = LocalSessionLabels(*pending_session);
      selected_frame = 1;
      if (!frame.empty()) {
        const auto found = std::find_if(pending_session->frames.begin(), pending_session->frames.end(),
          [&frame](const SessionFrame& candidate) { return candidate.token == frame; });
        if (found != pending_session->frames.end()) selected_frame = static_cast<int>(found - pending_session->frames.begin()) + 1;
        else error = "The selected scan is missing from this recording";
      }
    }
  } catch (const std::exception& problem) {
    if (pick_input == PickInput::LoopReport) {
      ShowLoopReviewError(problem.what());
      return;
    }
    if (pick_input == PickInput::Quality) {
      ShowSessionQualityError(problem.what());
      return;
    }
    if (pick_input == PickInput::Tracks) {
      ShowTrackReviewError(problem.what());
      return;
    }
    if (pick_input == PickInput::MappingReport) {
      ShowMappingReportError(problem.what());
      return;
    }
    error = problem.what();
    selected_frame = active_session ? static_cast<int>(active_frame + 1) : 1;
    show_dialog = true;
  }
}

void OpenSessionReviewFrame(std::size_t index, Workspace workspace)
{
  SessionInput(active_session->frames.at(index), workspace, active_review_root);
  if (workspace == Workspace::Lidar && active_lidar_scene) {
    next_lidar_scene = PrepareScene(*active_session, index, active_scene_indices);
  }
  active_frame = index;
  active_camera.clear();
}

void OpenQualityFrame(std::shared_ptr<const PreparedSession> session, std::size_t index,
                      Workspace workspace, std::string_view camera)
{
  SessionInput(session->frames.at(index), workspace, {}, camera);
  if (session != active_session) active_review_root = LocalSessionLabels(*session);
  active_session = std::move(session);
  active_frame = index;
  active_camera.assign(camera);
  active_lidar_scene = false;
  active_scene_indices.clear();
  next_lidar_scene.reset();
}
}

void SetPreparedSession(PreparedSession session, std::size_t frame, Workspace workspace,
                        std::filesystem::path review_root, bool open_scene)
{
  CheckFrame(session, frame, review_root, workspace);
  if (open_scene) next_lidar_scene = PrepareScene(session, frame, active_scene_indices);
  active_session = std::make_shared<PreparedSession>(std::move(session));
  active_frame = frame;
  active_camera.clear();
  active_review_root = std::move(review_root);
  active_lidar_scene = open_scene;
}

void OpenPreparedSessionReview(SessionReview view)
{
  if (!active_session) throw std::runtime_error("Open a prepared session first");
  if (view == SessionReview::SceneDetection) {
    OpenSceneDetection(active_session, active_frame);
    return;
  }
  if (view == SessionReview::Labels) {
    if (active_review_root.empty()) throw std::runtime_error("The session has no box labels");
    const auto local = LocalSessionLabels(*active_session);
    const auto& frame = active_session->frames.at(active_frame);
    OpenLabelReview(active_session, active_frame, active_review_root,
                    frame.dataset == "nuscenes" && local != active_review_root ? local : std::filesystem::path{});
    return;
  }
  const auto tracks = DatasetTracklets();
  if (tracks.empty()) throw std::runtime_error("The scene has no dataset tracks");
  const auto revision = LatestTrackReviewFile(tracks.parent_path() / "track-reviews");
  OpenTrackReview(active_session, revision.empty() ? tracks : revision, active_frame);
}

std::optional<LidarSessionSource> PreparedLidarScene()
{
  if (!active_session || !active_lidar_scene) return std::nullopt;
  if (next_lidar_scene) return std::exchange(next_lidar_scene, std::nullopt);
  return PrepareScene(*active_session, active_frame, active_scene_indices);
}

std::optional<FrameHandle> PreparedLidarFrame()
{
  if (!active_session || active_lidar_scene) return std::nullopt;
  const auto& frame = active_session->frames.at(active_frame);
  if (frame.dataset == "nuscenes" && frame.scan.extension() == ".bin") return MakeLidarFrame(frame);
  return std::nullopt;
}

std::string PreparedVisionRecording(const std::filesystem::path& input)
{
  if (!active_session) return {};
  const auto& frame = active_session->frames.at(active_frame);
  const auto* camera = PreparedVisionCamera(frame, input);
  return camera ? frame.scene + " / " + camera->channel : std::string{};
}

void DrawPreparedVisionRecordingReview(const std::filesystem::path& input, std::string_view token,
    std::int64_t timestamp_ns, std::string_view timestamp_domain, std::string_view coordinates, bool busy, float height)
{
  const auto match = MatchingPreparedVisionFrame(input, token, timestamp_ns, timestamp_domain, coordinates);
  if (!match || !CanPreviewCameraLidar(match->frame, match->camera.channel)) return;
  ImGui::BeginDisabled(busy);
  if (ImGui::Button("Review recording...", {-1.f, height})) OpenCurrentCameraLidarPreview(match->camera.channel);
  ImGui::SetItemTooltip("Browse the recording with synchronized camera and LiDAR frames.");
  ImGui::EndDisabled();
}

std::vector<std::array<float, 3>> PreparedVisionLidarPoints(const std::filesystem::path& input,
    std::string_view token, std::int64_t timestamp_ns, std::string_view timestamp_domain, std::string_view coordinates)
{
  const auto match = MatchingPreparedVisionFrame(input, token, timestamp_ns, timestamp_domain, coordinates);
  if (!match) return {};
  const auto& frame = match->frame;
  const auto scan = LoadFramePoints(MakeLidarFrame(frame)).points;
  constexpr std::size_t max_points = 65000;
  const auto stride = std::max(std::size_t{1}, (scan.size() + max_points - 1) / max_points);
  std::vector<std::array<float, 3>> points;
  points.reserve((scan.size() + stride - 1) / stride);
  for (std::size_t index = 0; index < scan.size(); index += stride) {
    const auto& point = scan[index];
    if (!(std::isfinite(point.x) && std::isfinite(point.y) && std::isfinite(point.z))) continue;
    std::array<float, 3> xyz{point.x, point.y, point.z};
    if (coordinates == "world") {
      const auto& pose = *frame.world_from_lidar;
      for (std::size_t axis = 0; axis < xyz.size(); ++axis) {
        const auto row = 4 * axis;
        xyz[axis] = static_cast<float>(pose[row] * point.x + pose[row + 1] * point.y + pose[row + 2] * point.z + pose[row + 3]);
      }
    }
    points.push_back(xyz);
  }
  return points;
}

std::optional<std::string> PreparedLidarProfile()
{
  if (!active_session) return std::nullopt;
  const auto& dataset = active_session->frames.at(active_frame).dataset;
  if (dataset == "kitti-raw" || dataset == "kitti-odometry") return "kitti";
  return std::nullopt;
}

void SyncPreparedLidarFrame(const FrameHandle& frame, std::size_t index)
{
  if (!active_session) return;
  if (active_lidar_scene && index >= active_scene_indices.size()) {
    DetachPreparedSession();
    return;
  }
  const auto session_index = active_lidar_scene ? active_scene_indices[index] : active_frame;
  const auto& selected = active_session->frames[session_index];
  std::error_code status;
  const bool same_scan = frame.path == selected.scan || std::filesystem::equivalent(frame.path, selected.scan, status);
  if (!same_scan || (active_lidar_scene && (frame.scan_timestamp_ns != selected.timestamp_ns || frame.label != selected.token))) {
    DetachPreparedSession();
    return;
  }
  if (active_frame != session_index) active_camera.clear();
  active_frame = session_index;
}

void RememberNativeLidarView(const std::vector<FrameHandle>& frames, std::size_t selected,
                             const std::filesystem::path& source, const std::string& profile)
{
  remembered_lidar_view.reset();
  if (!active_session && selected < frames.size()) remembered_lidar_view = NativeLidarView{frames, selected, source, profile};
}

std::optional<NativeLidarView> TakeNativeLidarView()
{
  if (active_session) {
    remembered_lidar_view.reset();
    return std::nullopt;
  }
  return std::exchange(remembered_lidar_view, std::nullopt);
}

bool DrawPreparedSessionOpenButton(bool busy)
{
  ImGui::BeginDisabled(busy || !CanOpenPreparedRecording());
  const bool open = ImGui::Button("Open prepared recording...");
  ImGui::EndDisabled();
  return open && OpenPreparedRecordingPicker();
}

bool CanOpenPreparedRecording()
{
  return !picker.Active() && !loading.valid();
}

bool OpenPreparedRecordingPicker()
{
  return CanOpenPreparedRecording() && OpenPreparedSessionPicker();
}

std::vector<std::string> WorkspaceSessionInput(Workspace workspace)
{
  if (!active_session) return {};
  if (workspace == Workspace::Vision && !active_camera.empty()) {
    return SessionInput(active_session->frames.at(active_frame), workspace, {}, active_camera);
  }
  return SessionInput(active_session->frames.at(active_frame), workspace, active_review_root);
}

void DrawSessionMenu(bool busy)
{
  const bool available = !busy && !picker.Active() && !loading.valid();
  DrawDrivingExamples(available);
  if (ImGui::MenuItem("Open loop review...", nullptr, false, available)) {
    pick_input = PickInput::LoopReport;
    try {
      picker.OpenFile(active_session ? active_session->manifest.parent_path() : std::filesystem::current_path());
    } catch (const std::exception& problem) {
      ShowLoopReviewError(problem.what());
    }
  }
  if (ImGui::MenuItem("Inspect session quality...", nullptr, false, available && !SessionQualityBusy())) {
    try {
      if (active_session) OpenSessionQuality(active_session);
      else {
        pick_input = PickInput::Quality;
        picker.OpenFile(std::filesystem::current_path());
      }
    } catch (const std::exception& problem) {
      ShowSessionQualityError(problem.what());
    }
  }
  if (!active_session) return;
  const auto& active = active_session->frames.at(active_frame);
  if (CanPreviewCameraLidar(active) && ImGui::MenuItem("Camera + LiDAR preview...", nullptr, false, available)) {
    OpenCurrentCameraLidarPreview();
  }
  if (CanRunLidarResearch(active)) {
    const auto directory = DrivingDatasets();
    if (ImGui::MenuItem("Mapping research...", nullptr, false, available && !directory.empty()))
      OpenLidarResearch(active_session, active_frame, directory.parent_path() / "mapping-research");
  }
  if (CanDetectScene(*active_session, active_frame) && ImGui::MenuItem("Scene detection...", nullptr, false, available)) {
    OpenPreparedSessionReview(SessionReview::SceneDetection);
  }
  if (ImGui::BeginMenu("Tracks", available && !TrackReviewBusy())) {
    try {
      const auto directory = active_session->manifest.parent_path();
      const auto defaults = DefaultTrackReviewFile(*active_session);
      if (ImGui::MenuItem("Review tracks...", nullptr, false, !defaults.empty())) {
        OpenTrackReview(active_session, defaults);
      }
      if (!DatasetTracklets().empty() && ImGui::MenuItem("Review dataset tracks...")) {
        OpenPreparedSessionReview(SessionReview::DatasetTracks);
      }
      if (ImGui::MenuItem("Open tracklets or revision...")) {
        pick_input = PickInput::Tracks;
        picker.OpenFile(directory);
      }
      const auto output = DrivingDatasets().parent_path();
      const auto& frame = active_session->frames.at(active_frame);
      if (CanEvaluateTracking(frame) && ImGui::MenuItem("Tracking evaluation...", nullptr, false, !output.empty())) {
        OpenTrackingEvaluation(frame, output / "tracking-evaluations");
      }
      if (CanCleanStaticScene(frame) && ImGui::MenuItem("Static background...", nullptr, false, !output.empty())) {
        OpenStaticMap(frame.scene, defaults, "studio", output / "static-scenes");
      }
    } catch (const std::exception& problem) {
      ShowTrackReviewError(problem.what());
    }
    ImGui::EndMenu();
  }
  if (!active_review_root.empty() && ImGui::MenuItem("Review 3D labels...", nullptr, false, available)) {
    OpenPreparedSessionReview(SessionReview::Labels);
  }
  if (ImGui::MenuItem("Choose session frame...", nullptr, false, available)) {
    pending_session.reset();
    pending_review_root = active_review_root;
    selected_frame = static_cast<int>(active_frame + 1);
    error.clear();
    show_dialog = true;
  }
  if (ImGui::MenuItem("Open candidate labels folder...", nullptr, false, available)) {
    try {
      error.clear();
      pending_session.reset();
      pending_review_root = active_review_root;
      pick_input = PickInput::Labels;
      picker.OpenDirectory(active_review_root.empty() ? active_session->manifest.parent_path() : active_review_root);
    } catch (const std::exception& problem) {
      error = problem.what();
      selected_frame = static_cast<int>(active_frame + 1);
      show_dialog = true;
    }
  }
  if (!active_review_root.empty() && ImGui::MenuItem("Close candidate labels", nullptr, false, available)) {
    pending_review_root.clear();
    pending_session.reset();
    selected_frame = static_cast<int>(active_frame + 1);
    error.clear();
    show_dialog = true;
  }
  if (ImGui::BeginMenu("Odometry", available)) {
    const auto output = DrivingDatasets().parent_path();
    if (ImGui::MenuItem("Evaluate trajectories...", nullptr, false, !output.empty())) {
      OpenMappingEvaluator(active_session->frames.at(active_frame).scene, output / "odometry-evaluations");
    }
    if (ImGui::MenuItem("Open report...")) {
      pick_input = PickInput::MappingReport;
      try {
        picker.OpenFile(active_session->manifest.parent_path());
      } catch (const std::exception& problem) {
        ShowMappingReportError(problem.what());
      }
    }
    ImGui::EndMenu();
  }
  if (ImGui::MenuItem("Detach session", nullptr, false, available)) {
    DetachPreparedSession();
  }
}

std::optional<Workspace> DrawSessionDialog(Workspace current, bool busy)
{
  PollFilePicker();
  const auto datasets = DrivingDatasets();
  if (!datasets.empty()) {
    if (const auto imported = DrawNuScenesImport(datasets / "nuscenes-imports", busy || loading.valid())) {
      pick_input = PickInput::Session;
      LoadSessionForDialog(*imported);
    }
  }
  DrawLabelReview();
  DrawCameraLidarPreview(datasets.empty() ? std::filesystem::path{} : datasets.parent_path() / "fusion-reports");
  DrawSceneDetection(datasets.empty() ? std::filesystem::path{} : datasets.parent_path() / "detection-runs");
  DrawNuScenesTrackReview(datasets.empty() ? std::filesystem::path{} : datasets.parent_path() / "static-scenes");
  DrawReviewedSceneExport();
  DrawTrackReview();
  DrawLidarResearch(busy || loading.valid());
  DrawLoopReview();
  if (const auto target = DrawMappingReview(active_session, busy, OpenSessionReviewFrame)) return target;
  if (const auto target = DrawTrackingEvaluation(active_session, busy, OpenSessionReviewFrame)) return target;
  DrawStaticMap(active_session, busy || loading.valid(), LoadSessionForDialog);
  if (const auto target = DrawSessionQuality(busy, OpenQualityFrame)) return target;
  if (std::exchange(show_dialog, false)) ImGui::OpenPopup("Prepared session");
  if (!ImGui::BeginPopupModal("Prepared session", nullptr, ImGuiWindowFlags_AlwaysAutoResize)) return std::nullopt;

  std::optional<Workspace> open_workspace;
  if (loading.valid()) ImGui::TextUnformatted("Opening frame list...");
  const auto session = pending_session ? pending_session : active_session;
  if (session && !loading.valid()) {
    DrawPreparedScenes(*session);
    ImGui::SetNextItemWidth(300.f);
    const auto frame_format = "%d / " + std::to_string(session->frames.size());
    if (ImGui::SliderInt("Frame", &selected_frame, 1, static_cast<int>(session->frames.size()), frame_format.c_str())) error.clear();
    const auto index = static_cast<std::size_t>(selected_frame - 1);
    const auto& frame = session->frames.at(index);
    const auto frame_workspace = (pending_session && pending_lidar_frame) || frame.cameras.empty()
      ? Workspace::Lidar : current;
    std::error_code label_status;
    if (!pending_review_root.empty() &&
        std::filesystem::is_regular_file(SessionLabelDirectory(frame, pending_review_root) / "scene.json", label_status)) {
      ImGui::TextDisabled("3D labels available");
    }
    ImGui::TextDisabled("Save any edits before opening a different frame.");
    ImGui::BeginDisabled(busy);
    const bool open_frame = PrimaryAction(frame_workspace == current ? "Open frame" : "Open LiDAR frame");
    SameLineIfFits("Open LiDAR scene");
    const bool open_scene = ImGui::Button("Open LiDAR scene");
    bool preview = false;
    if (!frame.cameras.empty()) {
      const bool available = CanPreviewCameraLidar(frame);
      SameLineIfFits("Camera + LiDAR");
      ImGui::BeginDisabled(!available);
      preview = ImGui::Button("Camera + LiDAR");
      ImGui::EndDisabled();
      if (!available && ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
        ImGui::SetTooltip("A readable scan and a calibrated camera image are needed.");
    }
    if (preview) {
      try {
        OpenCameraLidarPreview(session, index);
        pending_session.reset();
        ImGui::CloseCurrentPopup();
      } catch (const std::exception& problem) {
        error = problem.what();
      }
    } else if (open_frame || open_scene) {
      try {
        const auto target = open_scene ? Workspace::Lidar : frame_workspace;
        CheckFrame(*session, index, pending_review_root, target);
        if (open_scene) next_lidar_scene = PrepareScene(*session, index, active_scene_indices);
        else next_lidar_scene.reset();
        if (pending_session) active_session = std::move(pending_session);
        pending_session.reset();
        active_frame = index;
        active_camera.clear();
        active_review_root = pending_review_root;
        active_lidar_scene = open_scene;
        open_workspace = target;
        ImGui::CloseCurrentPopup();
      } catch (const std::exception& problem) {
        error = problem.what();
      }
    }
    ImGui::EndDisabled();
    SameLineIfFits("Close");
  }
  ImGui::BeginDisabled(loading.valid());
  if (ImGui::Button("Close")) {
    error.clear();
    pending_session.reset();
    ImGui::CloseCurrentPopup();
  }
  ImGui::EndDisabled();
  if (!error.empty()) ImGui::TextWrapped("%s", error.c_str());
  ImGui::EndPopup();
  return open_workspace;
}
}
