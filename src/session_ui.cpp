#include "perception/workspace.hpp"

#include "vehicle_study.hpp"
#include "perception/lidar_session.hpp"
#include "perception/loop_review.hpp"
#include "perception/session_quality.hpp"
#include "av2_import_ui.hpp"
#include "boreas_examples_ui.hpp"
#include "kitti_odometry_ui.hpp"
#include "lidar_research_ui.hpp"
#include "loop_maps_ui.hpp"
#include "mapping_review_ui.hpp"
#include "parkocc_odometry_ui.hpp"
#include "nuscenes_import_ui.hpp"
#include "nuscenes_track_review_ui.hpp"
#include "session_detection_ui.hpp"
#include "failure_review.hpp"
#include "sensor_fault_ab_ui.hpp"
#include "session_review_bundle_ui.hpp"
#include "session_labels.hpp"
#include "camera_lidar_preview.hpp"
#include "driving_studio_ui.hpp"
#include "vector_map_review_ui.hpp"
#include "navsim_review_ui.hpp"
#include "navsim_training_ui.hpp"
#include "surround_tracking_ui.hpp"
#include "waymax_review_ui.hpp"
#include "stride_review_ui.hpp"
#include "drivema_review_ui.hpp"
#include "occupancy_forecast_ui.hpp"
#include "occtrack360_ui.hpp"
#include "occupancy_review_ui.hpp"
#include "track_review.hpp"
#include "tracking_evaluation.hpp"
#include "static_map.hpp"
#include "static_map_ui.hpp"
#include "dynamic_map_review_ui.hpp"

#include <imgui.h>
#include <lidar_viewer/file_dialog.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <fstream>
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
bool active_vision_review{};
std::filesystem::path active_review_root;
bool active_lidar_scene{};
std::vector<std::size_t> active_scene_indices;
std::optional<LidarSessionSource> next_lidar_scene;
std::optional<NativeLidarView> remembered_lidar_view;
lidar_viewer::FileDialog picker;
enum class PickInput {Session, CameraConfirmation, NuScenes, Quality, Labels, Tracks, MappingReport, LoopReport};
PickInput pick_input{};
std::future<PreparedSession> loading;
std::shared_ptr<const PreparedSession> pending_session;
std::filesystem::path pending_review_root;
int selected_frame = 1;
std::string requested_frame;
bool pending_lidar_frame{};
bool show_dialog{};
bool open_driving_scan{};
bool inspect_driving_scan_3d{};
std::string error;

struct PendingPreparedVisionFrame {
  PreparedVisionFrameRequest request;
  std::shared_ptr<const PreparedSession> session;
  std::size_t source_frame, target_frame;
  std::filesystem::path review_root;
  std::string camera;
  bool taken{};
};

std::optional<PendingPreparedVisionFrame> pending_vision_frame;
std::uint64_t next_vision_request_id{};

bool CurrentPreparedVisionRequest(const PendingPreparedVisionFrame& selection)
{
  return selection.session == active_session && selection.source_frame == active_frame &&
         selection.review_root == active_review_root;
}

std::vector<std::string> VisionReviewFrameInput(const SessionFrame& frame, const std::filesystem::path& review_root,
                                              std::string_view camera)
{
  auto args = SessionInput(frame, Workspace::Vision, {}, camera);
  if (review_root.empty()) return args;
  const auto scene = SessionLabelDirectory(frame, review_root) / "scene.json";
  if (std::filesystem::is_regular_file(scene)) {
    ReadSessionLabelScene(scene, frame);
    args.insert(args.end(), {"--scene", scene.u8string()});
  }
  return args;
}

void QueuePreparedVisionFrame(const std::shared_ptr<const PreparedSession>& session, std::size_t source_frame,
    const std::filesystem::path& review_root, std::size_t frame_index, std::string_view camera)
{
  if (session != active_session || source_frame != active_frame || review_root != active_review_root)
    throw std::runtime_error("The active recording changed. Open the input frames again.");
  if (pending_vision_frame) throw std::runtime_error("A recording frame is already opening.");
  const auto& frame = session->frames.at(frame_index);
  if (camera.empty() || !CanPreviewCameraLidar(frame, camera))
    throw std::runtime_error("The selected camera and LiDAR scan are no longer available for this frame.");
  const auto args = VisionReviewFrameInput(frame, review_root, camera);
  auto image = std::filesystem::u8path(args.at(1));
  auto scene = args.size() == 4 && args[2] == "--scene" ? std::filesystem::u8path(args[3]) : std::filesystem::path{};
  std::optional<PreparedVisionScene> identity;
  if (!scene.empty()) identity = PreparedVisionScene{frame.token, *frame.timestamp_ns, frame.timestamp_domain, "lidar_flu"};
  pending_vision_frame = PendingPreparedVisionFrame{
    {++next_vision_request_id, std::move(image), std::move(scene), std::move(identity)},
    session, source_frame, frame_index, review_root, std::string(camera)};
}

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

std::optional<PreparedVisionMatch> MatchingPreparedVisionFrame(const std::filesystem::path& input,
    const std::optional<PreparedVisionScene>& scene = {})
{
  if (!active_session) return {};
  const auto& frame = active_session->frames.at(active_frame);
  if (scene && (scene->timestamp_domain.empty() || frame.token != scene->token ||
      frame.timestamp_ns != scene->timestamp_ns || frame.timestamp_domain != scene->timestamp_domain ||
      (scene->coordinates != "lidar_flu" && scene->coordinates != "world") ||
      (scene->coordinates == "world" && !frame.world_from_lidar))) return {};
  const auto* camera = PreparedVisionCamera(frame, input);
  if (!camera) return {};
  return PreparedVisionMatch{frame, *camera};
}

void OpenCurrentCameraLidarPreview(std::string_view preferred_camera = {},
    std::function<void(std::size_t, std::string_view)> use_in_3d = {})
{
  try {
    OpenCameraLidarPreview(active_session, active_frame, preferred_camera, std::move(use_in_3d));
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
  active_vision_review = false;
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
  static std::filesystem::path vehicle;
  const auto datasets = DrivingDatasets();
  if (!datasets.empty()) {
    static std::future<std::filesystem::path> finding_draft;
    if (ImGui::IsWindowAppearing() && !finding_draft.valid())
      finding_draft = std::async(std::launch::async, LatestVehicleDraft, datasets.parent_path() / "static-scenes");
    if (finding_draft.valid() && finding_draft.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
      try { vehicle = finding_draft.get(); }
      catch (const std::exception&) { vehicle.clear(); }
    }
    const auto reports = datasets.parent_path() / "fusion-reports";
    for (const auto& [label, subfolder] : {std::pair{"nuScenes · Camera + LiDAR recovery","camera-lidar-recovery"},
                                          std::pair{"nuScenes · Camera + LiDAR detection","camera-confirmation"},
                                          std::pair{"Argoverse 2 · Camera + LiDAR detection","av2-camera-confirmation"}}) {
      std::error_code ec;
      std::filesystem::path latest;
      auto newest = std::filesystem::file_time_type::min();
      for (const auto& entry : std::filesystem::directory_iterator(reports / subfolder, ec)) {
        const auto result = entry.path() / "result";
        if (!std::filesystem::is_regular_file(result / "frames.jsonl", ec) ||
            !std::filesystem::is_regular_file(result / "camera_matches.json", ec)) continue;
        const auto time = std::filesystem::last_write_time(result / "report.json", ec);
        if (!ec && time > newest) { newest = time; latest = result; }
      }
      if (!latest.empty() && ImGui::MenuItem(label)) {
        try {
          LoadSessionForDialog(latest / "frames.jsonl");
          pick_input = PickInput::CameraConfirmation;
          show_dialog = false;
        } catch (const std::exception& problem) {
          error = problem.what();
          show_dialog = true;
        }
      }
    }
  }
  if (!datasets.empty() && ImGui::MenuItem("KITTI Odometry...")) OpenKittiOdometry();
  const std::pair<const char*, std::vector<const char*>> examples[] = {
    {"KITTI · City traffic", {"prepared-city"}},
    {"KITTI · Residential loop", {"prepared-residential-loop-07"}},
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
    if (!vehicle.empty() && ImGui::MenuItem("Vehicle pose comparison", nullptr, false, !TrackReviewBusy())) {
      try { OpenVehicleDraft(vehicle, true); }
      catch (const std::exception& issue) { ShowTrackReviewError(issue.what()); }
    }
    if (const auto imported = DrawImportedNuScenes(datasets / "nuscenes-imports")) {
      pick_input = PickInput::Session;
      LoadSessionForDialog(*imported);
    }
    if (ImGui::MenuItem("Download nuScenes Mini...")) OpenNuScenesMiniDownload();
    if (ImGui::MenuItem("Argoverse 2 Sensor…")) OpenArgoverse2Import();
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
                               std::vector<std::size_t>& indices, bool skip_missing = false, bool allow_untimed = false)
{
  const auto& scene = session.frames.at(index).scene;
  std::vector<const SessionFrame*> frames;
  std::vector<std::size_t> scene_indices;
  LidarSessionSource source;
  for (std::size_t item = 0; item < session.frames.size(); ++item) {
    if (session.frames[item].scene != scene) continue;
    std::error_code status;
    if (skip_missing && item != index && !std::filesystem::is_regular_file(session.frames[item].scan, status)) continue;
    if (item == index) source.selected = frames.size();
    frames.push_back(&session.frames[item]);
    scene_indices.push_back(item);
  }
  if (frames.size() < 2) throw std::runtime_error("The selected scene needs at least two LiDAR scans");
  try {
    source.frames = MakeLidarFrames(frames, 0, frames.size());
    AttachPreparedMotion(session, *frames.front(), source.frames);
  } catch (const std::runtime_error&) {
    if (!allow_untimed) throw;
    source.frames.clear();
    for (const auto* frame : frames) source.frames.push_back(MakeLidarFrame(*frame));
    source.manifest = session.manifest;
    source.name = scene;
    indices = std::move(scene_indices);
    return source;
  }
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
      if (pick_input == PickInput::CameraConfirmation) {
        pick_input = PickInput::Session;
        std::size_t index = 0;
        std::ifstream selected(new_session.manifest.parent_path() / "preview-frame.txt");
        if (!(selected >> index) || index >= new_session.frames.size()) index = 0;
        const auto* camera = new_session.frames.at(index).dataset == "argoverse2" ? "ring_front_center" : "CAM_FRONT";
        OpenCameraLidarPreview(std::make_shared<PreparedSession>(std::move(new_session)),index,camera);
        return;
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
  active_vision_review = false;
}

void OpenQualityFrame(std::shared_ptr<const PreparedSession> session, std::size_t index,
                      Workspace workspace, std::string_view camera)
{
  SessionInput(session->frames.at(index), workspace, {}, camera);
  if (session != active_session) active_review_root = LocalSessionLabels(*session);
  active_session = std::move(session);
  active_frame = index;
  active_camera.assign(camera);
  active_vision_review = false;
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
  active_vision_review = false;
  active_review_root = std::move(review_root);
  active_lidar_scene = open_scene;
}

void OpenPreparedSessionReview(SessionReview view)
{
  if (!active_session) throw std::runtime_error("Open a prepared session first");
  if (view == SessionReview::Revisits) {
    const auto directory = DrivingDatasets();
    if (!CanRunLidarResearch(active_session->frames.at(active_frame)) || directory.empty())
      throw std::runtime_error("Choose a supported LiDAR recording and a writable Studio data directory.");
    OpenLidarResearch(active_session, active_frame, directory.parent_path() / "mapping-research", true);
    return;
  }
  if (view == SessionReview::CameraLidar) {
    OpenCameraLidarPreview(active_session, active_frame);
    return;
  }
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

void OpenPreparedRoadLabels(const std::filesystem::path& report)
{
  OpenCameraLidarPreview(active_session, active_frame, {}, {}, report);
}

void OpenPreparedTrackCoverage(const std::filesystem::path& run)
{
  if (!active_session) throw std::runtime_error("Open the recorded nuScenes session first.");
  OpenNuScenesTrackReview(active_session, active_frame, run, true);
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
  try { return MakeLidarFrame(frame); }
  catch (const std::runtime_error&) { return std::nullopt; }
}

void OpenDrivingScan(std::shared_ptr<const PreparedSession> recording, std::size_t frame)
{
  CheckFrame(*recording, frame, {}, Workspace::Lidar);
  OpenQualityFrame(std::move(recording), frame, Workspace::Lidar, {});
  try {
    next_lidar_scene = PrepareScene(*active_session, frame, active_scene_indices, true, true);
    active_lidar_scene = true;
  } catch (const std::runtime_error&) {
    // A single usable scan still opens when the surrounding recording has no common clock.
  }
  open_driving_scan = true;
  inspect_driving_scan_3d = true;
}

bool TakeDrivingScan3DRequest()
{
  return std::exchange(inspect_driving_scan_3d, false);
}

std::optional<PreparedVisionInput> PreparedVisionRecording(const std::filesystem::path& input)
{
  const auto match = MatchingPreparedVisionFrame(input);
  if (!match) return {};
  return PreparedVisionInput{match->frame.scene + " / " + match->camera.channel,
                             active_frame + 1, active_session->frames.size()};
}

bool IsPreparedVisionSceneInput(const std::filesystem::path& input, const std::filesystem::path& scene)
{
  const auto match = MatchingPreparedVisionFrame(input);
  if (!match || active_review_root.empty()) return false;
  const auto labels = SessionLabelDirectory(match->frame, active_review_root) / "scene.json";
  return labels.lexically_normal() == scene.lexically_normal();
}

bool PreparedVisionFrameRequestPending()
{
  return pending_vision_frame.has_value();
}

std::optional<PreparedVisionFrameRequest> TakePreparedVisionFrameRequest()
{
  if (!pending_vision_frame || pending_vision_frame->taken) return {};
  if (!CurrentPreparedVisionRequest(*pending_vision_frame)) {
    pending_vision_frame.reset();
    return {};
  }
  pending_vision_frame->taken = true;
  return pending_vision_frame->request;
}

bool CompletePreparedVisionFrameRequest(std::uint64_t id, bool accepted)
{
  if (!pending_vision_frame || pending_vision_frame->request.id != id || !pending_vision_frame->taken) return false;
  auto selection = std::exchange(pending_vision_frame, std::nullopt);
  if (!accepted || !CurrentPreparedVisionRequest(*selection)) return false;
  active_frame = selection->target_frame;
  active_camera = std::move(selection->camera);
  active_vision_review = true;
  next_lidar_scene.reset();
  active_scene_indices.clear();
  return true;
}

void CancelPreparedVisionFrameRequest()
{
  pending_vision_frame.reset();
}

bool DrawPreparedVisionRecordingReview(const std::filesystem::path& input,
    const std::optional<PreparedVisionScene>& scene, bool busy, float height)
{
  const auto match = MatchingPreparedVisionFrame(input, scene);
  if (!match || !CanPreviewCameraLidar(match->frame, match->camera.channel)) return false;
  ImGui::BeginDisabled(busy);
  if (PrimaryAction("View input frames...", -1.f, height)) {
    OpenCurrentCameraLidarPreview(match->camera.channel,
      [session = active_session, source_frame = active_frame, review_root = active_review_root]
      (std::size_t frame, std::string_view camera) {
        QueuePreparedVisionFrame(session, source_frame, review_root, frame, camera);
      });
  }
  ImGui::SetItemTooltip("Browse the recording with synchronized camera and LiDAR frames.");
  ImGui::EndDisabled();
  return true;
}

std::vector<std::array<float, 3>> PreparedVisionLidarPoints(const std::filesystem::path& input,
    const std::optional<PreparedVisionScene>& scene)
{
  const auto match = MatchingPreparedVisionFrame(input, scene);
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
    if (scene && scene->coordinates == "world") {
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

const SessionFrame* MatchedLidarFrame(const FrameHandle& frame, std::size_t index)
{
  if (!active_session || (active_lidar_scene && index >= active_scene_indices.size())) return nullptr;
  const auto session_index = active_lidar_scene ? active_scene_indices[index] : active_frame;
  const auto& selected = active_session->frames.at(session_index);
  if (frame.scan_timestamp_ns != selected.timestamp_ns || frame.label != selected.token) return nullptr;
  std::error_code status;
  if (frame.path == selected.scan || std::filesystem::equivalent(frame.path, selected.scan, status)) return &selected;
  return nullptr;
}

void SyncPreparedLidarFrame(const FrameHandle& frame, std::size_t index)
{
  if (!MatchedLidarFrame(frame, index)) return;
  const auto session_index = active_lidar_scene ? active_scene_indices[index] : active_frame;
  if (active_frame != session_index) {
    active_camera.clear();
    active_vision_review = false;
  }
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
  const auto& frame = active_session->frames.at(active_frame);
  if (workspace == Workspace::Vision && !active_camera.empty()) {
    if (!active_vision_review) return SessionInput(frame, workspace, {}, active_camera);
    auto args = VisionReviewFrameInput(frame, active_review_root, active_camera);
    args.insert(args.end(), {"--view", "workbench"});
    return args;
  }
  return SessionInput(frame, workspace, active_review_root);
}

namespace {
void InspectQualityInput()
{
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

void DrawMappingTools(bool available)
{
  if (!ImGui::BeginMenu("Mapping and odometry", available)) return;
  if (ImGui::MenuItem("ParkOcc garage odometry…", nullptr, false, !DrivingDatasets().empty())) {
    OpenParkOccOdometry();
  }
  if (active_session) {
    const auto& active = active_session->frames.at(active_frame);
    if (CanRunLidarResearch(active)) {
      const auto directory = DrivingDatasets();
      if (ImGui::MenuItem(LidarResearchLabel(active), nullptr, false, available && !directory.empty()))
        OpenLidarResearch(active_session, active_frame, directory.parent_path() / "mapping-research");
    }
    const auto output = DrivingDatasets().parent_path();
    if (ImGui::MenuItem("Evaluate trajectories...", nullptr, false, !output.empty())) {
      OpenMappingEvaluator(active_session->frames.at(active_frame).scene, output / "odometry-evaluations");
    }
    if (ImGui::MenuItem("Open trajectory report…")) {
      pick_input = PickInput::MappingReport;
      try {
        picker.OpenFile(active_session->manifest.parent_path());
      } catch (const std::exception& problem) {
        ShowMappingReportError(problem.what());
      }
    }
    ImGui::Separator();
  }
  if (ImGui::MenuItem("Open loop review...", nullptr, false, available)) {
    pick_input = PickInput::LoopReport;
    try {
      picker.OpenFile(active_session ? active_session->manifest.parent_path() : std::filesystem::current_path());
    } catch (const std::exception& problem) {
      ShowLoopReviewError(problem.what());
    }
  }
  if (ImGui::MenuItem("Open saved loop maps…", nullptr, false, available && !LoopMapsBusy())) {
    PickSavedLoopMaps(active_session ? active_session->manifest.parent_path() : std::filesystem::current_path());
  }
  ImGui::Separator();
  DrawDynamicMapReviewMenu(available);
  ImGui::EndMenu();
}

void DrawDetectionTools(bool available)
{
  if (!ImGui::BeginMenu("Detection and labels", available)) return;
  if (CanDetectScene(*active_session, active_frame) && ImGui::MenuItem("Scene detection...", nullptr, false, available)) {
    OpenPreparedSessionReview(SessionReview::SceneDetection);
  }
  if (!active_review_root.empty() && ImGui::MenuItem("Review 3D labels...", nullptr, false, available)) {
    OpenPreparedSessionReview(SessionReview::Labels);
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
  ImGui::EndMenu();
}
}

void DrawSessionMenu(bool busy)
{
  const bool available = !busy && !picker.Active() && !loading.valid();
  DrawDrivingExamples(available);
  if (ImGui::MenuItem("Failure review…", nullptr, false, available && !DrivingDatasets().empty())) OpenFailureReview();
  if (ImGui::MenuItem("Surround tracking…", nullptr, false, available)) OpenSurroundTracking();
  if (ImGui::MenuItem("OccTrack360 occupancy tracking…", nullptr, false, available)) OpenOccTrack360();
  const bool recording_menu = active_session && ImGui::BeginMenu("Recording", available);
  if (!active_session || recording_menu) {
    if (active_session) {
      const auto& active = active_session->frames.at(active_frame);
      if (ImGui::MenuItem("Choose session frame...", nullptr, false, available)) {
        pending_session.reset();
        pending_review_root = active_review_root;
        selected_frame = static_cast<int>(active_frame + 1);
        error.clear();
        show_dialog = true;
      }
      if (CanPreviewCameraLidar(active) && ImGui::MenuItem("Camera + LiDAR preview...", nullptr, false, available)) {
        OpenCurrentCameraLidarPreview();
      }
      if (CanPreviewCameraLidar(active) && ImGui::MenuItem("Driving perception…", nullptr, false, available)) {
        OpenDrivingStudio(true);
      }
      if (ImGui::MenuItem("Sensor fault A/B…", nullptr, false, available && !DrivingDatasets().empty() &&
                         CanRunSensorFaultAB(*active_session, active_frame))) {
        OpenSensorFaultAB(active_session, active_frame);
      }
    }
    if (ImGui::MenuItem("Inspect session quality...", nullptr, false, available && !SessionQualityBusy()))
      InspectQualityInput();
    if (active_session) {
      ImGui::Separator();
      if (ImGui::MenuItem("Detach session", nullptr, false, available)) {
        DetachPreparedSession();
      }
      ImGui::EndMenu();
    }
  }
  ImGui::Separator();
  DrawMappingTools(available);
  if (!active_session) return;
  DrawDetectionTools(available);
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
      if (CanCleanStaticScene(frame) && ImGui::MenuItem("Static map and objects…", nullptr, false, !output.empty())) {
        OpenStaticMap(frame.scene, defaults.empty() ? DatasetTracklets() : defaults, "studio", output / "static-scenes");
      }
    } catch (const std::exception& problem) {
      ShowTrackReviewError(problem.what());
    }
    ImGui::EndMenu();
  }
}

namespace {
struct CatalogTool {
  const char* name;
  const char* description;
  bool available;
  std::function<void()> open;
  const char* requires_input{};
};

struct CatalogSection {
  const char* name;
  std::vector<CatalogTool> tools;
};

bool DrawToolGroup(const char* group, const ImGuiTextFilter& search, std::string& issue,
                   const std::vector<CatalogTool>& tools)
{
  const auto matches = [&](const auto& tool) {
    const auto keywords = std::string(tool.name) + " " + tool.description;
    return search.PassFilter(keywords.c_str());
  };
  if (std::none_of(tools.begin(), tools.end(), matches)) return false;
  ImGui::SeparatorText(group);
  for (const auto& tool : tools) {
    if (!matches(tool)) continue;
    ImGui::BeginDisabled(!tool.available);
    if (ImGui::Selectable(tool.name)) {
      issue.clear();
      try { tool.open(); }
      catch (const std::exception& problem) { issue = problem.what(); }
    }
    ImGui::EndDisabled();
    ImGui::PushStyleColor(ImGuiCol_Text, ImGui::GetStyleColorVec4(ImGuiCol_TextDisabled));
    ImGui::TextWrapped("%s", tool.available ? tool.description : tool.requires_input ? tool.requires_input :
      "Unavailable while loading or processing. Check the recording and data directory.");
    ImGui::PopStyleColor();
    ImGui::Spacing();
  }
  return true;
}

void DrawWorkspaceTools(bool busy, const std::filesystem::path& datasets)
{
  if (!BeginWorkspacePage("Workspace tools")) return;
  static ImGuiTextFilter search;
  static std::string issue;
  ImGui::SetNextItemWidth(std::min(360.f, ImGui::GetContentRegionAvail().x));
  if (ImGui::IsWindowAppearing()) ImGui::SetKeyboardFocusHere();
  if (ImGui::InputTextWithHint("##ToolSearch", "Search all tools and datasets", search.InputBuf, sizeof(search.InputBuf))) search.Build();
  if (search.IsActive()) {
    SameLineIfFits("Clear");
    if (ImGui::SmallButton("Clear")) search.Clear();
  }
  if (!issue.empty()) ImGui::TextWrapped("%s", issue.c_str());
  const bool available = !busy && !picker.Active() && !loading.valid();
  const auto* frame = active_session ? &active_session->frames.at(active_frame) : nullptr;
  const bool paired = frame && CanPreviewCameraLidar(*frame);
  const bool detection = active_session && CanDetectScene(*active_session, active_frame);
  const bool labels = active_session && !active_review_root.empty();
  const bool data_available = available && !datasets.empty();
  const auto start_directory = [&] { return frame ? active_session->manifest.parent_path() : std::filesystem::current_path(); };
  const auto choose_input = [&](PickInput input) {
    pick_input = input;
    picker.OpenFile(start_directory());
  };
  const std::vector<CatalogSection> sections{
    {"Recordings & sensors", {
      {"Dataset library", "Add, filter and replay local or public recordings in Driving", available, OpenDrivingLibrary},
      {"Camera viewer", "Open camera imagery, stereo and RGB-D with vision model controls", available,
        [] { OpenStudioView(StudioView::Camera); }},
      {"Point cloud viewer", "Scan alignment, ground segmentation, clustering, detection, tracking and ROI export", available,
        [] { OpenStudioView(StudioView::PointClouds); }},
      {"Camera and LiDAR preview", "Project sensor returns and review object boxes on camera images", available && paired,
        [] { OpenCurrentCameraLidarPreview(); }, "Open a recording with a LiDAR scan, camera image and calibration."},
      {"Open stereo or RGB-D", "Open native stereo, RGB-D or surround camera inputs", available,
        [] { OpenWorkspacePage("Camera datasets", Workspace::Vision); }},
      {"Live sensors", "Connect an Ethernet LiDAR or subscribe to ROS 2", available,
        [] { OpenWorkspacePage("Live sensors", Workspace::Lidar); }},
      {"Examples", "Open example recordings and built-in workflows", available,
        [] { OpenStudioView(StudioView::Examples); }},
    }},
    {"Detection & tracking", {
      {"Scene processing", "Run 3D detection and dataset processing queues", available && detection,
        [] { OpenPreparedSessionReview(SessionReview::SceneDetection); }, "Open a recording with a supported detector and calibrated scans."},
      {"Surround tracking", "Evaluate fused detections, camera overlap and motion filters", available, OpenSurroundTracking},
      {"OccTrack360", "Review labeled occupancy, LiDAR and instance tracks", available, OpenOccTrack360},
    }},
    {"Testing & review", {
      {"Sensor fault A/B", "Compare missing sensors, camera misalignment and delays on a labeled nuScenes scene",
        data_available && frame && CanRunSensorFaultAB(*active_session, active_frame),
        [] { OpenSensorFaultAB(active_session, active_frame); }, "Open a labeled nuScenes recording in Driving, then choose Perception."},
      {"Failure review", "Review missed detections, false positives, track gaps and ID changes",
        data_available, [] { OpenFailureReview(); }},
      {"Session quality", "Inspect sensor pairing, timestamps and available geometry", available && !SessionQualityBusy(),
        InspectQualityInput},
      {"Tracking evaluation", "Compare trajectories with reference tracks and inspect identity metrics",
        data_available && frame && CanEvaluateTracking(*frame) && !TrackReviewBusy(), [&] {
          OpenTrackingEvaluation(*frame, datasets.parent_path() / "tracking-evaluations");
        }, "Open a recording with reference tracks and poses."},
      {"Track review", "Open tracklets or a saved trajectory revision", available && frame && !TrackReviewBusy(),
        [&] { choose_input(PickInput::Tracks); }, "Open the recording that contains the tracks."},
      {"Perception benchmark", "Compare LiDAR processing stages and model performance", available,
        [] { OpenWorkspacePage("Perception benchmark", Workspace::Lidar); }},
    }},
    {"Maps & odometry", {
      {"Map an open point cloud sequence", "Build a map from the current native Scan Viewer input", available,
        [] { OpenStudioView(StudioView::Mapping); }},
      {"Camera mapping", "Open camera odometry, visual 3D maps and reconstructed scenes", available,
        [] { OpenStudioView(StudioView::CameraMapping); }},
      {"Align scans and find revisits", "Inspect loop candidates and register LiDAR scans",
        data_available && frame && CanRunLidarResearch(*frame), [&] {
          OpenLidarResearch(active_session, active_frame, datasets.parent_path() / "mapping-research");
        }, "Open a LiDAR recording with timed scans."},
      {"Loop review", "Inspect proposed loop closures and update the pose graph", available,
        [&] { choose_input(PickInput::LoopReport); }},
      {"Saved loop maps", "Compare initial and optimized 3D maps", available && !LoopMapsBusy(),
        [&] { PickSavedLoopMaps(start_directory()); }},
      {"Static map benchmark", "Measure background map quality and dynamic object removal", available,
        [] { OpenWorkspacePage("Static map benchmark"); }},
      {"KITTI odometry", "Inspect original driving scans and trajectory references", data_available,
        OpenKittiOdometry},
      {"ParkOcc garage odometry", "Review localization across levels in a parking garage", data_available,
        OpenParkOccOdometry},
      {"Elevator-LIO", "Open MID-360 recordings with IMU and per-point timestamps for Elevator LIO", available,
        OpenElevatorLioExamples},
    }},
    {"Trajectories", {
      {"Trajectory analysis", "Compare recorded and predicted vehicle paths", available, OpenTrajectoryAnalysis},
      {"Evaluate trajectories", "Compare LiDAR odometry with the selected recording's poses",
        data_available && frame, [&] { OpenMappingEvaluator(frame->scene, datasets.parent_path() / "odometry-evaluations"); }, "Open a recording with reference poses."},
      {"Saved trajectory report", "Review the errors and poses from a previous odometry run", available,
        [&] { choose_input(PickInput::MappingReport); }},
      {"Closed-loop driving", "Open a Waymax or V-Max rollout and inspect driving metrics", available, OpenWaymaxWorkspace},
    }},
    {"Labels & training", {
      {"Review 3D labels", "Inspect and edit candidate boxes for the current recording", available && labels,
        [] { OpenPreparedSessionReview(SessionReview::Labels); }, "Open a recording with reference labels or saved detections."},
      {"LiDAR samples", "Inspect labeled point clouds and edit the sample library", available,
        [] { OpenStudioView(StudioView::Samples); }},
      {"Train LiDAR detector", "Open the native LitePT and CenterPoint training workspace", available,
        [] { OpenStudioView(StudioView::Training); }},
      {"Camera model library", "Find 2D detection, segmentation and optical flow models", available,
        [] { OpenStudioView(StudioView::Models); }},
      {"Train a planner", "Prepare NAVSIM data and train or evaluate a closed-loop planner", data_available,
        OpenNavsimTraining},
    }},
    {"Research", {
      {"3D machine vision", "Industrial calibration, pose, multi-view fusion and dataset review", available,
        OpenIndustrialWorkspace},
      {"Occupancy review", "Inspect camera and LiDAR inputs alongside voxel predictions and labels", available,
        [] { OpenWorkspacePage("Occupancy review"); }},
      {"Occupancy forecast", "Run and review future 3D occupancy predictions", available,
        [] { OpenWorkspacePage("Occupancy forecast"); }},
      {"Vector map review", "Validate vector map geometry by class and scene", available,
        [] { OpenWorkspacePage("Vector map review"); }},
      {"Spatial reasoning", "Run a STRIDE-QA scene and inspect the camera evidence", available,
        [] { OpenWorkspacePage("Spatial reasoning · STRIDE-QA"); }},
      {"Driving action review", "Inspect DriveMA action predictions alongside source video", available,
        [] { OpenWorkspacePage("Driving action review · DriveMA"); }},
    }},
    {"Settings", {
      {"Application settings", "Set interface appearance, scale and inspector width", available,
        [] { OpenWorkspacePage("Application settings", Workspace::Lidar); }},
    }},
  };
  static std::size_t current{};
  const auto select = [&](std::size_t index) {
    current = index;
    search.Clear();
    issue.clear();
  };
  const float width = ImGui::GetContentRegionAvail().x;
  const bool wide = width > 43.f * ImGui::GetFontSize();
  if (wide) {
    ImGui::BeginChild("##ToolSections", {15.f * ImGui::GetFontSize(), 0.f}, ImGuiChildFlags_Borders);
    for (std::size_t i = 0; i < sections.size(); ++i) {
      if (ImGui::Selectable(sections[i].name, !search.IsActive() && current == i,
                            ImGuiSelectableFlags_None, {0.f, ImGui::GetFrameHeight()})) select(i);
    }
    ImGui::EndChild();
    ImGui::SameLine();
  } else {
    ImGui::SetNextItemWidth(-1.f);
    if (ImGui::BeginCombo("##ToolSection", search.IsActive() ? "Search results" : sections[current].name)) {
      for (std::size_t i = 0; i < sections.size(); ++i)
        if (ImGui::Selectable(sections[i].name, i == current)) select(i);
      ImGui::EndCombo();
    }
  }
  if (ImGui::BeginChild("##ToolEntries")) {
    bool found = false;
    for (std::size_t i = 0; i < sections.size(); ++i) {
      if (!search.IsActive() && current != i) continue;
      const auto& section = sections[i];
      found |= DrawToolGroup(section.name, search, issue, section.tools);
    }
    if (!found) ImGui::TextDisabled("No matching tools. Try a sensor, dataset or task name.");
    if (!search.IsActive() && current == 0) {
      ImGui::Separator();
      if (ImGui::BeginMenu("Recording commands")) {
        DrawSessionMenu(busy);
        ImGui::EndMenu();
      }
    }
  }
  ImGui::EndChild();
  EndWorkspacePage();
}
}

std::optional<Workspace> DrawSessionDialog(Workspace current, bool busy)
{
  PollFilePicker();
  const auto datasets = DrivingDatasets();
  DrawWorkspaceTools(busy, datasets);
  DrawDrivingStudio(datasets, active_session, active_frame);
  if (std::exchange(open_driving_scan, false)) return Workspace::Lidar;
  DrawSurroundTracking(datasets.parent_path());
  if (const auto selected = DrawOccTrack360(datasets.parent_path(),busy || loading.valid() || picker.Active()))
    LoadSessionForDialog(selected->manifest,selected->scan);
  DrawNavsimReview(active_session, datasets.empty() ? std::filesystem::path{} : datasets.parent_path() / "trajectory-reviews");
  DrawVectorMapReview(active_session, datasets.empty() ? std::filesystem::path{} : datasets.parent_path() / "vector-map-reviews");
  DrawWaymaxReview(datasets.empty() ? std::filesystem::path{} : datasets.parent_path() / "waymax");
  DrawStrideReview(datasets.empty() ? std::filesystem::path{} : datasets.parent_path() / "stride-qa");
  DrawDriveMaReview(datasets.empty() ? std::filesystem::path{} : datasets.parent_path() / "drivema");
  DrawOccupancyReview(datasets);
  DrawOccupancyForecast(active_session, datasets.empty() ? std::filesystem::path{} : datasets.parent_path() / "occupancy-forecasts");
  if (!datasets.empty()) {
    if (const auto manifest = DrawKittiOdometry(datasets, busy || loading.valid())) {
      pick_input = PickInput::Session;
      LoadSessionForDialog(*manifest);
    }
    if (const auto imported = DrawNuScenesImport(datasets / "nuscenes-imports", busy || loading.valid())) {
      pick_input = PickInput::Session;
      LoadSessionForDialog(*imported);
    }
    if (const auto imported = DrawArgoverse2Import(datasets,busy || loading.valid() || picker.Active())) {
      pick_input = PickInput::Session;
      LoadSessionForDialog(*imported);
    }
  }
  DrawLabelReview();
  DrawCameraLidarPreview(datasets.empty() ? std::filesystem::path{} : datasets.parent_path() / "fusion-reports");
  DrawFailureReview(datasets.empty() ? std::filesystem::path{} : datasets.parent_path() / "detection-runs");
  DrawSensorFaultAB(datasets.empty() ? std::filesystem::path{} : datasets.parent_path() / "sensor-fault-ab");
  DrawSceneDetection(datasets.empty() ? std::filesystem::path{} : datasets.parent_path() / "detection-runs");
  DrawNuScenesTrackReview(datasets.empty() ? std::filesystem::path{} : datasets.parent_path() / "static-scenes");
  DrawReviewedSceneExport(datasets.empty() ? std::filesystem::path{} : datasets.parent_path() / "road-labels");
  DrawTrackReview(datasets.empty() ? std::filesystem::path{} : datasets.parent_path() / "track-trajectories");
  DrawVehicleReview();
  DrawLidarResearch(busy || loading.valid());
  DrawLoopReview();
  DrawLoopMapDialog(true);
  DrawLoopMapDialog(false);
  if (const auto target = DrawMappingReview(active_session, busy, OpenSessionReviewFrame)) return target;
  if (const auto selected = DrawParkOccOdometry(datasets.parent_path(), busy || loading.valid() || picker.Active())) {
    LoadSessionForDialog(selected->manifest, selected->frame);
  }
  if (const auto target = DrawTrackingEvaluation(active_session, busy, OpenSessionReviewFrame)) return target;
  DrawStaticMap(active_session, busy || loading.valid(), LoadSessionForDialog);
  DrawDynamicMapReview(datasets.empty() ? std::filesystem::path{} : datasets.parent_path() / "dynamic-map-benchmark");
  const auto quality_reports = datasets.empty() ? std::filesystem::path{} : datasets.parent_path() / "quality-reports";
  if (const auto target = DrawSessionQuality(busy,OpenQualityFrame,quality_reports)) return target;
  if (std::exchange(show_dialog, false)) OpenWorkspacePage("Prepared session");
  if (!BeginWorkspacePage("Prepared session")) return std::nullopt;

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
        CloseWorkspacePage();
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
        active_vision_review = false;
        active_review_root = pending_review_root;
        active_lidar_scene = open_scene;
        open_workspace = target;
        CloseWorkspacePage();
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
    CloseWorkspacePage();
  }
  ImGui::EndDisabled();
  if (!error.empty()) ImGui::TextWrapped("%s", error.c_str());
  EndWorkspacePage();
  return open_workspace;
}
}
