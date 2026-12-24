#include "perception/workspace.hpp"

#include "camera_lidar_preview.hpp"
#include "av2_detection_ui.hpp"
#include "av2_import_ui.hpp"
#include "camera_box_support.hpp"
#include "camera_coco_export.hpp"
#include "camera_frame_loader.hpp"
#include "camera_image_labels.hpp"
#include "camera_lidar_playback.hpp"
#include "camera_point_projection.hpp"
#include "fusion_report_job.hpp"
#include "fusion_results.hpp"
#include "image_viewport.hpp"
#include "industrial_image.hpp"
#include "occtrack360_ego_path_view.hpp"
#include "perception/lidar_session.hpp"
#include "perception/session_quality.hpp"
#include "road_label_results.hpp"
#include "review_camera_selection.hpp"
#include "scene.hpp"
#include "session_detection_ui.hpp"
#include "session_labels.hpp"
#include "track_review.hpp"
#include "vehicle_returns.hpp"

#include <imgui.h>
#include <lidar_viewer/file_dialog.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <future>
#include <iterator>
#include <limits>
#include <memory>
#include <set>
#include <stdexcept>
#include <utility>

namespace perception {
namespace {
constexpr char Title[] = "Camera + LiDAR";
constexpr ImU32 FocusTrackColor = IM_COL32(168, 242, 101, 255);

struct ReferenceBoxPreview {
  ReviewBox box;
  double center_error_m{};
  bool projected{};
  std::optional<BoxProjection> image;
};

struct ProjectedBox {
  BoxProjection image;
  ReviewBox source;
  std::optional<double> score;
  ImU32 color{};
  const char* outcome{};
  double range{};
  std::optional<std::size_t> lidar_returns;
  std::optional<FusionCameraEvidence> camera_match;
  std::optional<ReferenceBoxPreview> reference;
  bool dataset_annotation{};
  std::optional<std::vector<std::size_t>> views;
  bool focused{};
};

enum class ComparisonSource { Lidar, Fusion, Camera, Candidate, Dataset };

constexpr ComparisonSource ComparisonSources[]{ComparisonSource::Lidar, ComparisonSource::Fusion,
                                                ComparisonSource::Camera, ComparisonSource::Candidate, ComparisonSource::Dataset};
constexpr ImU32 FalsePositiveColor = IM_COL32(255, 103, 94, 255);
constexpr ImU32 MissedColor = IM_COL32(255, 196, 73, 255);

struct IssueReview {
  FusionIssueFilter filter;
  std::vector<std::size_t> frames;
  std::size_t position{};
  std::vector<FusionBox> boxes;
};

const char* SourceLabel(ComparisonSource source)
{
  switch (source) {
    case ComparisonSource::Lidar: return "LiDAR only";
    case ComparisonSource::Fusion: return "Camera + LiDAR";
    case ComparisonSource::Camera: return "Camera only";
    case ComparisonSource::Candidate: return "Comparison model";
    case ComparisonSource::Dataset: return "Dataset labels";
  }
  return "Dataset labels";
}

ImU32 SourceColor(ComparisonSource source)
{
  switch (source) {
    case ComparisonSource::Lidar: return IM_COL32(83, 190, 255, 255);
    case ComparisonSource::Fusion: return IM_COL32(233, 151, 255, 255);
    case ComparisonSource::Camera: return IM_COL32(94, 224, 210, 255);
    case ComparisonSource::Candidate: return IM_COL32(233, 151, 255, 255);
    case ComparisonSource::Dataset: return IM_COL32(104, 230, 154, 255);
  }
  return IM_COL32_WHITE;
}

const char* IssueLabel(FusionIssueKind kind)
{
  switch (kind) {
    case FusionIssueKind::Missed: return "Missed";
    case FusionIssueKind::FalsePositive: return "False positives";
    case FusionIssueKind::Recovered: return "Recovered";
    case FusionIssueKind::NewlyMissed: return "Newly missed";
  }
  return "Detection issues";
}

ImU32 IssueColor(FusionIssueKind kind)
{
  if (kind == FusionIssueKind::FalsePositive) return FalsePositiveColor;
  if (kind == FusionIssueKind::Recovered) return SourceColor(ComparisonSource::Dataset);
  return MissedColor;
}

struct LoadedRoadReport {
  std::filesystem::path file;
  std::shared_ptr<const RoadLabelReport> labels;
};

struct BoxActions {
  ReviewBox box;
  std::array<float,4> bounds;
  std::string annotation, dataset_track;
  std::optional<double> score;
  std::size_t frame{}, camera{}, points{};
  std::vector<std::size_t> views;
};

struct NextCameraPlaybackFrame {
  std::size_t index;
  double due;
};

struct BoxCameraSelection {
  std::size_t index;
  std::string box_id;
};

struct CameraExportRange {
  std::uint64_t first{}, last{}, first_available{}, last_available{};
  bool all_cameras = true;
};

struct LoadedImageLabels {
  CameraImageLabels views;
  std::vector<std::string> classes;
};

struct CameraLidarPreview {
  std::shared_ptr<const PreparedSession> session;
  std::function<void(std::size_t, std::string_view)> use_in_3d;
  SessionFrame frame;
  std::size_t frame_index{};
  std::optional<std::size_t> previous_frame, next_frame;
  std::optional<NextCameraPlaybackFrame> playback;
  std::optional<BoxCameraSelection> selected_box_camera;
  std::optional<std::uint64_t> camera_request;
  PreviewScan scan;
  std::unique_ptr<studio::render::Renderer> renderer;
  studio::render::Texture texture;
  studio::render::Texture road_texture;
  ImageViewport image_view;
  std::vector<ProjectedPoint> points;
  std::optional<PointProjectionShift> point_shift;
  std::optional<CameraYawFault> yaw_fault;
  std::optional<PointProjectionShift> yaw_shift;
  bool show_yaw_points{};
  CameraExportRange export_range;
  std::shared_ptr<const LoadedImageLabels> image_labels;
  std::set<std::string> hidden_image_label_classes;
  std::shared_ptr<const FusionReport> report;
  std::vector<LoadedRoadReport> road_reports;
  std::optional<RoadLabelFrame> road_frame;
  std::optional<FusionResults> results;
  std::optional<IssueReview> issue;
  Argoverse2DetectionSetup av2_detection;
  std::optional<std::vector<EgoPathSample>> ego_path;
  std::optional<float> rescore_threshold;
  std::vector<ProjectedBox> boxes;
  std::optional<BoxActions> box_actions;
  std::filesystem::path saved_crop;
  std::filesystem::path saved_frame;
  std::filesystem::path image_labels_file;
  std::filesystem::path saved_coco;
  std::filesystem::path dataset_tracks;
  std::filesystem::path results_file;
  std::filesystem::path road_file;
  std::filesystem::path bundled_labels;
  std::filesystem::path failure_predictions, failure_reference, failure_baseline;
  bool failure_review{}, failure_compare_detections{};
  FailurePreviewFocus failure_focus_layer = FailurePreviewFocus::Prediction;
  std::string failure_notice, failure_focus;
  std::optional<LidarDropoutWindow> lidar_dropout;
  std::function<void()> edit_failure_labels;
  std::size_t failure_frame_index{};
  bool show_failure_predictions{}, show_failure_reference{}, show_failure_baseline{};
  std::filesystem::path single_submission, pending_single_submission;
  std::string error;
  std::string boxes_error;
  std::string image_labels_error;
  std::optional<CameraImageLabel> picked_image_label;
  std::string followed_image_label;
  std::string results_error;
  std::string road_error;
  std::string crop_error;
  std::string road_job_scene;
  std::string navigation_notice;
  std::string seek_notice;
  std::string transition_error;
  std::string preferred_camera;
  std::string highlighted_box;
  ImVec2 viewport_size{};
  std::size_t camera{};
  std::uint64_t seek_frame{};
  ComparisonSource source = ComparisonSource::Dataset;
  bool open = true;
  bool can_build_report = false;
  bool can_detect_av2 = false;
  bool pick_comparison = false;
  bool load_camera = true;
  bool requested_camera_detail = false;
  bool points_ready = false;
  bool show_points = true;
  bool mount_only_points = false;
  bool show_boxes = true;
  bool show_image_labels = false;
  bool refocus_image_label = false;
  bool confirming = false;
  bool show_names = true;
  bool show_missed = true;
  bool show_summary = false;
  bool project_boxes = true;
  bool show_road = false;
  bool show_bev = false;
  bool show_ego_path = false;
  bool opening_review = false;
  bool exporting_frame = false;
  bool return_to_quality = false;
};

struct CameraReturn {
  std::shared_ptr<const PreparedSession> session;
  std::size_t frame;
  std::string channel;
  std::function<void(std::size_t,std::string_view)> use_in_3d;
  std::optional<IssueReview> issue;
  std::filesystem::path saved_crop;
  bool points, boxes, names, missed, ego_path, mount_only_points, return_to_quality;
  ImageViewport image_view;
};

struct CachedPreviewReport {
  std::weak_ptr<const PreparedSession> session;
  std::shared_ptr<const FusionReport> report;
  std::filesystem::path results_file, single_submission;
  ComparisonSource source;
  std::vector<LoadedRoadReport> road_reports;
  bool show_road;
};

std::optional<CameraLidarPreview> preview;
std::optional<CachedPreviewReport> cached_report;
std::optional<CameraReturn> camera_return;
lidar_viewer::FileDialog results_picker;
FusionReportJob report_job;

struct PendingImageLabels {
  std::shared_ptr<const PreparedSession> session;
  std::future<LoadedImageLabels> labels;
};

std::optional<PendingImageLabels> pending_image_labels;

struct PendingCocoExport {
  std::shared_ptr<const PreparedSession> session;
  std::future<std::filesystem::path> file;
};

std::optional<PendingCocoExport> pending_coco_export;

void PollImageLabels()
{
  if (!pending_image_labels ||
      pending_image_labels->labels.wait_for(std::chrono::seconds(0)) != std::future_status::ready) return;
  auto pending = std::exchange(pending_image_labels,{});
  try {
    auto labels = pending->labels.get();
    if (preview && preview->session == pending->session) {
      preview->image_labels = std::make_shared<const LoadedImageLabels>(std::move(labels));
    }
  } catch (const std::exception& error) {
    if (preview && preview->session == pending->session) preview->image_labels_error = error.what();
  }
}

void StartImageLabels(CameraLidarPreview& state)
{
  if (!state.show_image_labels || state.image_labels_file.empty() || state.image_labels ||
      !state.image_labels_error.empty() || pending_image_labels) return;
  try {
    pending_image_labels.emplace(PendingImageLabels{state.session,
      std::async(std::launch::async,[session=state.session,file=state.image_labels_file] {
        auto views = ReadCameraImageLabels(file,*session);
        std::set<std::string> classes;
        for (const auto& [key,view] : views) {
          for (const auto& box : view.boxes) classes.insert(box.class_name);
        }
        return LoadedImageLabels{std::move(views),std::vector<std::string>(classes.begin(),classes.end())};
      })});
  } catch (const std::exception& error) { state.image_labels_error = error.what(); }
}

void PollCocoExport()
{
  if (!pending_coco_export ||
      pending_coco_export->file.wait_for(std::chrono::seconds(0)) != std::future_status::ready) return;
  auto pending = std::exchange(pending_coco_export,{});
  try {
    auto file = pending->file.get();
    if (preview && preview->session == pending->session) preview->saved_coco = std::move(file);
  } catch (const std::exception& error) {
    if (preview && preview->session == pending->session) preview->results_error = error.what();
  }
}

CameraFrameLoader& PreviewLoader()
{
  static CameraFrameLoader loader;
  return loader;
}

void SameLineIfWidthFits(float width, float spacing = -1.f)
{
  if (spacing < 0.f) spacing = ImGui::GetStyle().ItemSpacing.x;
  const float right = ImGui::GetCursorScreenPos().x + ImGui::GetContentRegionAvail().x;
  if (ImGui::GetItemRectMax().x + spacing + width <= right) ImGui::SameLine(0.f, spacing);
}

float CheckboxWidth(const char* label)
{
  return ImGui::GetFrameHeight() + ImGui::GetStyle().ItemInnerSpacing.x + ImGui::CalcTextSize(label).x;
}

void DrawPreviewLayers(CameraLidarPreview& state)
{
  const bool has_image_labels = !state.image_labels_file.empty();
  if (state.show_image_labels) state.show_boxes = false;
  if (state.failure_review) {
    SameLineIfWidthFits(CheckboxWidth("LiDAR points"));
    ImGui::Checkbox("LiDAR points", &state.show_points);
    const auto layer = [&](const char* label, bool& visible, const std::filesystem::path& root) {
      if (root.empty()) return;
      SameLineIfWidthFits(CheckboxWidth(label));
      if (ImGui::Checkbox(label, &visible)) {
        state.show_boxes = state.show_failure_predictions || state.show_failure_reference || state.show_failure_baseline;
        state.project_boxes = true;
      }
    };
    layer(state.failure_compare_detections ? "A detections" : "A tracks", state.show_failure_baseline, state.failure_baseline);
    const auto* comparison = state.failure_compare_detections ? "B detections" : "B tracks";
    layer(state.failure_baseline.empty() ? "Detector boxes" : comparison, state.show_failure_predictions, state.failure_predictions);
    layer("Dataset boxes", state.show_failure_reference, state.failure_reference);
    return;
  }
  if (!state.report) {
    constexpr char label[] = "LiDAR points";
    SameLineIfWidthFits(CheckboxWidth(label));
    ImGui::Checkbox(label, &state.show_points);
    if (!state.bundled_labels.empty()) {
      const auto* boxes_label = state.frame.dataset == "argoverse2" ? "Dataset boxes" : "Approved boxes";
      SameLineIfWidthFits(CheckboxWidth(boxes_label));
      if (ImGui::Checkbox(boxes_label, &state.show_boxes)) {
        state.project_boxes = true;
        if (state.show_boxes) state.show_image_labels = false;
      }
    }
    if (has_image_labels) {
      SameLineIfWidthFits(CheckboxWidth("2D labels"));
      if (ImGui::Checkbox("2D labels",&state.show_image_labels) && state.show_image_labels) {
        state.show_boxes = false;
        state.show_bev = false;
        state.show_road = false;
      }
      ImGui::SetItemTooltip("Show saved camera projections of the dataset's 3D labels.");
    }
    return;
  }

  struct LayerChoice {
    const char* label;
    bool points;
    bool boxes;
    bool image_labels;
  };
  static constexpr char points_and_boxes_label[] = "Points + boxes";
  constexpr LayerChoice layers[]{
    {"Image only", false, false, false},
    {"LiDAR points", true, false, false},
    {"3D boxes", false, true, false},
    {points_and_boxes_label, true, true, false},
    {"2D labels", false, false, true},
    {"Points + 2D labels", true, false, true},
  };
  const auto active = std::find_if(std::begin(layers), std::end(layers), [&](const auto& layer) {
    return layer.points == state.show_points && layer.boxes == state.show_boxes && layer.image_labels == state.show_image_labels;
  });
  const float width = ImGui::CalcTextSize(has_image_labels ? "Points + 2D labels" : points_and_boxes_label).x + ImGui::GetFrameHeight() +
                      2.f * ImGui::GetStyle().FramePadding.x;
  SameLineIfWidthFits(width);
  ImGui::SetNextItemWidth(std::clamp(ImGui::GetContentRegionAvail().x, 1.f, width));
  if (ImGui::BeginCombo("##CameraLidarLayers", active->label)) {
    for (const auto& layer : layers) {
      if (layer.image_labels && !has_image_labels) continue;
      if (ImGui::Selectable(layer.label, &layer == active)) {
        state.show_points = layer.points;
        if (state.show_boxes != layer.boxes) state.project_boxes = true;
        state.show_boxes = layer.boxes;
        state.show_image_labels = layer.image_labels;
        if (state.show_image_labels) {
          state.show_bev = false;
          state.show_road = false;
          state.show_summary = false;
        }
      }
    }
    ImGui::EndCombo();
  } else {
    ImGui::SetItemTooltip("Choose what appears over the camera image.");
  }
}

ComparisonSource DetectorSource(FusionDetector detector)
{
  switch (detector) {
    case FusionDetector::Lidar: return ComparisonSource::Lidar;
    case FusionDetector::Fusion: return ComparisonSource::Fusion;
    case FusionDetector::Camera: return ComparisonSource::Camera;
    case FusionDetector::Candidate: return ComparisonSource::Candidate;
  }
  return ComparisonSource::Dataset;
}

FusionDetector SourceDetector(ComparisonSource source)
{
  switch (source) {
    case ComparisonSource::Lidar: return FusionDetector::Lidar;
    case ComparisonSource::Fusion: return FusionDetector::Fusion;
    case ComparisonSource::Camera: return FusionDetector::Camera;
    case ComparisonSource::Candidate: return FusionDetector::Candidate;
    case ComparisonSource::Dataset: break;
  }
  throw std::logic_error("Dataset labels are not detector predictions.");
}

const std::optional<FusionSummaryCounts>& SourceCounts(const FusionSummaryRow& row, ComparisonSource source)
{
  switch (source) {
    case ComparisonSource::Lidar: return row.lidar;
    case ComparisonSource::Fusion: return row.fusion;
    case ComparisonSource::Camera: return row.camera;
    case ComparisonSource::Candidate: return row.candidate;
    case ComparisonSource::Dataset: break;
  }
  static const std::optional<FusionSummaryCounts> empty;
  return empty;
}

const FusionDetectionResult* SelectedDetector(const std::optional<FusionResults>& results, ComparisonSource source)
{
  if (!results || source == ComparisonSource::Dataset) return nullptr;
  return FindFusionDetector(*results, SourceDetector(source));
}

const char* SourceLabel(ComparisonSource source, const std::optional<FusionResults>& results)
{
  if (results && (results->candidate || results->show_detector_names)) {
    if (const auto* detector = SelectedDetector(results, source)) return detector->name.c_str();
  }
  return SourceLabel(source);
}

ComparisonSource EffectiveSource(const CameraLidarPreview& state)
{
  if (!state.issue) return state.source;
  const auto& filter = state.issue->filter;
  return filter.kind == FusionIssueKind::Recovered || filter.kind == FusionIssueKind::NewlyMissed
      ? ComparisonSource::Fusion : DetectorSource(filter.detector);
}

bool AvailableCamera(const SessionCamera& camera)
{
  std::error_code error;
  return camera.calibration == MetadataState::Available && camera.geometry &&
         camera.geometry->image_size[0] > 0 && camera.geometry->image_size[1] > 0 &&
         std::filesystem::is_regular_file(camera.image, error);
}

std::optional<std::size_t> AdjacentFrame(const PreparedSession& session, std::size_t index, bool forward)
{
  while (forward ? index + 1 < session.frames.size() : index > 0) {
    if (forward) ++index;
    else --index;
    if (CanPreviewCameraLidar(session.frames[index])) return index;
  }
  return std::nullopt;
}

std::size_t PreferredCameraIndex(const CameraLidarPreview& state, const std::vector<SessionCamera>& cameras)
{
  const auto preferred = std::find_if(cameras.begin(), cameras.end(), [&](const auto& camera) {
    return camera.channel == state.preferred_camera;
  });
  return preferred == cameras.end() ? 0 : static_cast<std::size_t>(preferred - cameras.begin());
}

void SetCamera(CameraLidarPreview& state, std::size_t camera)
{
  if (state.camera == camera) return;
  state.camera = camera;
  state.image_view.Reset();
  state.refocus_image_label = !state.followed_image_label.empty();
  state.highlighted_box.clear();
  state.texture = {};
  state.playback.reset();
  state.load_camera = true;
  state.project_boxes = true;
  state.transition_error.clear();
}

void ReadPreviewFrameResults(CameraLidarPreview& state)
{
  state.results.reset();
  state.results_error.clear();
  if (!state.report) return;
  try {
    state.results = FindFusionResults(*state.report, state.frame);
  } catch (const std::exception& problem) {
    state.results_error = problem.what();
  }
}

void SetFrame(CameraLidarPreview& state, std::size_t index)
{
  auto frame = state.session->frames.at(index);
  MakeLidarFrame(frame);
  auto& cameras = frame.cameras;
  cameras.erase(std::remove_if(cameras.begin(), cameras.end(), [](const auto& camera) {
    return !AvailableCamera(camera);
  }), cameras.end());
  if (cameras.empty()) throw std::runtime_error("This frame has no calibrated camera image available.");
  const auto camera = PreferredCameraIndex(state, cameras);
  if (frame.scene != state.frame.scene || state.frame.cameras.empty() ||
      state.frame.cameras[state.camera].channel != cameras[camera].channel) {
    state.image_view.Reset();
  }
  if (frame.scene != state.frame.scene || frame.dataset != state.frame.dataset) state.followed_image_label.clear();
  state.refocus_image_label = !state.followed_image_label.empty();
  state.camera = camera;
  if (state.preferred_camera.empty()) state.preferred_camera = cameras[state.camera].channel;

  state.frame = std::move(frame);
  state.frame_index = index;
  state.highlighted_box.clear();
  state.selected_box_camera.reset();
  state.texture = {};
  state.can_build_report = CanDetectScene(*state.session, index);
  state.previous_frame = AdjacentFrame(*state.session, index, false);
  state.next_frame = AdjacentFrame(*state.session, index, true);
  state.navigation_notice.clear();
  state.transition_error.clear();
  state.scan.reset();
  state.ego_path.reset();
  state.load_camera = true;
  state.project_boxes = true;
  ReadPreviewFrameResults(state);
}

std::optional<NextCameraPlaybackFrame> ScheduleCameraPlayback(const CameraLidarPreview& state, double previous_due)
{
  const auto& channel = state.frame.cameras[state.camera].channel;
  for (auto index = state.frame_index + 1; index < state.session->frames.size(); ++index) {
    const auto& next = state.session->frames[index];
    const auto interval = CameraPlaybackInterval(state.frame,next);
    if (!interval) return {};
    if (CanPreviewCameraLidar(next,channel)) {
      return NextCameraPlaybackFrame{index,std::max(previous_due + *interval,ImGui::GetTime() + 1. / 120.)};
    }
  }
  return {};
}

void AdvanceCameraPlayback(CameraLidarPreview& state)
{
  if (!state.playback) return;
  if (state.issue || state.show_summary || state.show_bev || report_job.Active() || results_picker.Active() ||
      ImGui::IsMouseClicked(ImGuiMouseButton_Right)) {
    state.playback.reset();
    return;
  }
  const auto pending = *state.playback;
  if (state.load_camera || state.camera_request || ImGui::GetTime() < pending.due) return;
  try {
    SetFrame(state,pending.index);
    state.playback = ScheduleCameraPlayback(state,pending.due);
  } catch (const std::exception& error) {
    state.playback.reset();
    state.navigation_notice = error.what();
  }
}

void ClearIssueReview(CameraLidarPreview& state)
{
  if (!state.issue) return;
  state.issue.reset();
  SetCamera(state, PreferredCameraIndex(state, state.frame.cameras));
  state.project_boxes = true;
  state.navigation_notice.clear();
}

void SetIssueFrame(CameraLidarPreview& state, IssueReview& issue, std::size_t position)
{
  SetFrame(state, issue.frames.at(position));
  issue.position = position;
  issue.boxes = state.results ? FindFusionIssues(*state.results, issue.filter) : std::vector<FusionBox>{};
  if (issue.boxes.empty()) return;

  const auto visible = [&](const SessionCamera& camera) {
    const ReviewCamera view{camera, *camera.geometry, "session_calibration"};
    return static_cast<std::size_t>(std::count_if(issue.boxes.begin(), issue.boxes.end(), [&](const FusionBox& box) {
      const auto projected = ProjectReviewBox(box.box, view);
      return projected && !projected->edges.empty();
    }));
  };
  const auto& cameras = state.frame.cameras;
  if (visible(cameras[state.camera])) return;
  std::size_t best = state.camera;
  std::size_t best_count{};
  for (std::size_t camera = 0; camera < cameras.size(); ++camera) {
    if (camera == state.camera) continue;
    const auto count = visible(cameras[camera]);
    if (count > best_count) {
      best = camera;
      best_count = count;
    }
  }
  SetCamera(state, best);
}

void OpenIssueReview(CameraLidarPreview& state, FusionIssueFilter filter)
{
  try {
    auto frames = FindFusionIssueFrames(*state.report, *state.session, filter);
    frames.erase(std::remove_if(frames.begin(), frames.end(), [&](std::size_t index) {
      return !CanPreviewCameraLidar(state.session->frames.at(index));
    }), frames.end());
    if (frames.empty()) {
      state.navigation_notice = "No matching frames have a readable scan and a calibrated camera in this recording.";
      return;
    }
    IssueReview issue{std::move(filter), std::move(frames), 0, {}};
    SetIssueFrame(state, issue, 0);
    state.issue = std::move(issue);
    state.show_boxes = true;
    state.show_summary = false;
  } catch (const std::exception& problem) {
    state.navigation_notice = problem.what();
  }
}

std::optional<std::size_t> NextFalsePositive(const CameraLidarPreview& state)
{
  for (std::size_t index = state.frame_index + 1; index < state.session->frames.size(); ++index) {
    const auto& frame = state.session->frames[index];
    if (!CanPreviewCameraLidar(frame)) continue;
    const auto results = FindFusionResults(*state.report, frame);
    if (const auto* detector = SelectedDetector(results, state.source);
        detector && std::any_of(detector->boxes.begin(), detector->boxes.end(), [](const auto& box) {
          return box.false_positive;
        })) return index;
  }
  return std::nullopt;
}

void DrawFramePosition(CameraLidarPreview& state)
{
  const auto* title = state.frame.dataset == "argoverse2" ? Argoverse2RecordingName(state.frame.scene) : nullptr;
  const auto* scene = title ? title : state.frame.scene.c_str();
  const auto count = "Frame " + std::to_string(state.frame_index + 1) + " of " +
                     std::to_string(state.session->frames.size());
  SameLineIfWidthFits(ImGui::CalcTextSize(scene).x + ImGui::CalcTextSize(count.c_str()).x +
                      ImGui::GetStyle().ItemSpacing.x + 2.f*ImGui::GetStyle().FramePadding.x);
  ImGui::AlignTextToFramePadding();
  ImGui::TextWrapped("%s",scene);
  if (title) ImGui::SetItemTooltip("%s",state.frame.scene.c_str());
  SameLineIfFits(count.c_str());
  if (state.issue || state.session->frames.size() == 1) {
    ImGui::TextUnformatted(count.c_str());
    return;
  }
  ImGui::BeginDisabled(results_picker.Active());
  if (ImGui::SmallButton((count + "###CameraFrameJump").c_str())) {
    state.playback.reset();
    state.seek_frame = state.frame_index + 1;
    state.seek_notice.clear();
    ImGui::OpenPopup("##CameraFramePosition");
  }
  ImGui::EndDisabled();
  ImGui::SetItemTooltip("Go to another frame in this recording.");
  if (!ImGui::BeginPopup("##CameraFramePosition")) return;
  ImGui::SetNextItemWidth(120.f);
  if (ImGui::IsWindowAppearing()) ImGui::SetKeyboardFocusHere();
  const bool submitted = ImGui::InputScalar("Frame number",ImGuiDataType_U64,&state.seek_frame,nullptr,nullptr,nullptr,
    ImGuiInputTextFlags_EnterReturnsTrue | ImGuiInputTextFlags_AutoSelectAll);
  const bool valid = state.seek_frame > 0 && state.seek_frame <= state.session->frames.size();
  ImGui::TextDisabled("1 to %zu",state.session->frames.size());
  ImGui::BeginDisabled(!valid);
  const bool jump = PrimaryAction("Go to frame");
  ImGui::EndDisabled();
  if (valid && (submitted || jump)) {
    try {
      SetFrame(state,static_cast<std::size_t>(state.seek_frame - 1));
      ImGui::CloseCurrentPopup();
    } catch (const std::exception& error) { state.seek_notice = error.what(); }
  }
  if (!state.seek_notice.empty()) ImGui::TextWrapped("%s",state.seek_notice.c_str());
  ImGui::EndPopup();
}

void DrawFrameNavigation(CameraLidarPreview& state)
{
  const char* previous_label = state.issue ? "Previous issue" : "Previous frame";
  const char* next_label = state.issue ? "Next issue" : "Next frame";
  const bool has_previous = state.issue ? state.issue->position > 0 : state.previous_frame.has_value();
  const bool has_next = state.issue ? state.issue->position + 1 < state.issue->frames.size()
                                   : state.next_frame.has_value();
  ImGui::BeginDisabled(results_picker.Active());
  ImGui::BeginDisabled(!has_previous);
  const bool previous = ImGui::Button(previous_label);
  ImGui::EndDisabled();
  SameLineIfFits(next_label);
  ImGui::BeginDisabled(!has_next);
  const bool next = ImGui::Button(next_label);
  ImGui::EndDisabled();
  if (!state.issue && !state.show_summary && !state.show_bev && (state.previous_frame || state.next_frame)) {
    const auto* playback_label = state.playback ? "Pause" : "Play";
    SameLineIfFits(playback_label);
    ImGui::BeginDisabled(report_job.Active() || (!state.next_frame && !state.playback));
    if (ImGui::Button(playback_label)) {
      if (state.playback) state.playback.reset();
      else {
        state.preferred_camera = state.frame.cameras[state.camera].channel;
        state.playback = ScheduleCameraPlayback(state,ImGui::GetTime());
        if (!state.playback) state.navigation_notice = "No later frame for this camera in the current recording.";
      }
    }
    ImGui::EndDisabled();
    ImGui::SetItemTooltip("Play this camera at the recorded scan intervals.");
  }
  bool jump = false;
  if (!state.issue && state.report && !GetFusionSummary(*state.report) && SelectedDetector(state.results, state.source)) {
    SameLineIfFits("Next false positive");
    ImGui::BeginDisabled(!state.next_frame);
    jump = ImGui::Button("Next false positive");
    ImGui::EndDisabled();
  }
  ImGui::EndDisabled();

  if (previous || next || jump) {
    state.playback.reset();
    try {
      if (state.issue) {
        const auto position = state.issue->position;
        SetIssueFrame(state, *state.issue, previous ? position - 1 : position + 1);
      } else {
        const auto target = previous ? state.previous_frame : next ? state.next_frame : NextFalsePositive(state);
        if (target) {
          SetFrame(state, *target);
          if (jump) state.show_boxes = true;
        } else {
          state.navigation_notice = "No later frame has a false positive for this detector.";
        }
      }
    } catch (const std::exception& problem) {
      state.navigation_notice = problem.what();
    }
  }
  DrawFramePosition(state);
  if (!state.navigation_notice.empty()) ImGui::TextWrapped("%s", state.navigation_notice.c_str());
}

std::filesystem::path FindDatasetTracks(const CameraLidarPreview& state)
{
  const auto& frame = state.frame;
  std::error_code error;
  if (!state.bundled_labels.empty()) {
    const auto file = SessionLabelDirectory(frame,state.bundled_labels).parent_path() / "tracklets.jsonl";
    if (std::filesystem::is_regular_file(file,error)) return file;
  }
  if (frame.dataset == "argoverse2") {
    // A saved fusion review references the scans of the original AV2 import.
    const auto source = frame.scan.parent_path().parent_path();
    if (std::filesystem::is_regular_file(source / "import.json",error)) {
      const auto file = SessionLabelDirectory(frame,source / "labels").parent_path() / "tracklets.jsonl";
      if (std::filesystem::is_regular_file(file,error)) return file;
    }
  }
  return {};
}

void RefreshBoxes(CameraLidarPreview& state)
{
  state.boxes.clear();
  state.boxes_error.clear();
  if (!state.show_boxes) return;
  try { state.dataset_tracks = FindDatasetTracks(state); }
  catch (const std::runtime_error&) { state.dataset_tracks.clear(); }
  const auto& camera = state.frame.cameras[state.camera];
  const ReviewCamera view{camera, *camera.geometry, "session_calibration"};
  const auto add = [&](const ReviewBox& box, std::optional<double> score, ImU32 color, const char* outcome,
                       std::optional<FusionCameraEvidence> match = {},
                       std::optional<ReferenceBoxPreview> reference = {}, bool dataset_annotation = false,
                       bool focused = false) {
    if (auto projection = ProjectReviewBox(box, view); projection && !projection->edges.empty()) {
      const auto& p = box.center;
      state.boxes.push_back({std::move(*projection),box,score,color,outcome,std::hypot(p[0],p[1],p[2]),{},
                             std::move(match),std::move(reference),dataset_annotation,{},focused});
    }
  };
  const auto camera_match = [&](const FusionBox& box) -> std::optional<FusionCameraEvidence> {
    const auto found = std::find_if(box.camera_evidence.begin(),box.camera_evidence.end(),[&](const auto& hit) {
      return hit.channel == camera.channel;
    });
    return found == box.camera_evidence.end() ? std::nullopt : std::optional<FusionCameraEvidence>(*found);
  };
  const auto matched_reference = [&](const FusionBox& box) -> std::optional<ReferenceBoxPreview> {
    if (!box.match || !state.results) return {};
    const auto& annotations = state.results->dataset.boxes;
    const auto found = std::find_if(annotations.begin(),annotations.end(),[&](const auto& label) {
      return label.box.id == box.match->label_id;
    });
    if (found == annotations.end()) return {};
    return ReferenceBoxPreview{found->box,box.match->center_error_m,false,{}};
  };

  if (state.failure_review) {
    const auto layer = [&](const std::filesystem::path& root, bool visible, ImU32 color, const char* label,
                           FailurePreviewFocus focus_layer) {
      if (!visible || root.empty()) return;
      try {
        const auto saved = LoadLabelReview(state.frame, root, false);
        for (const auto& box : saved.boxes) {
          const bool focus = focus_layer == state.failure_focus_layer && box.id == state.failure_focus;
          add(box, {}, focus ? FocusTrackColor : color, label, {}, {}, false, focus);
        }
      } catch (const std::exception& problem) {
        if (!state.boxes_error.empty()) state.boxes_error += "\n";
        state.boxes_error += problem.what();
      }
    };
    layer(state.failure_baseline, state.show_failure_baseline, IM_COL32(255,181,45,255),
          state.failure_compare_detections ? "A detection" : "A track", FailurePreviewFocus::Baseline);
    const auto* comparison = state.failure_compare_detections ? "B detection" : "B track";
    layer(state.failure_predictions, state.show_failure_predictions, SourceColor(ComparisonSource::Lidar),
          state.failure_baseline.empty() ? "Detector box" : comparison, FailurePreviewFocus::Prediction);
    layer(state.failure_reference, state.show_failure_reference, SourceColor(ComparisonSource::Dataset), "Dataset box",
          FailurePreviewFocus::Reference);
    if (!state.failure_focus.empty())
      std::stable_partition(state.boxes.begin(), state.boxes.end(),
                            [](const auto& box) { return box.focused; });
    return;
  }

  if (!state.results) {
    if (!state.report && !state.bundled_labels.empty()) {
      try {
        const auto saved = LoadLabelReview(state.frame, state.bundled_labels, false);
        const bool official = state.frame.dataset == "argoverse2" && saved.original.value("source","") == "ground_truth";
        if (!saved.archived && !official) throw std::runtime_error("This frame is missing the exported review receipt.");
        const auto color = official ? SourceColor(ComparisonSource::Dataset) : IM_COL32(233, 151, 255, 255);
        for (const auto& box : saved.boxes)
          add(box,{},color,official ? "Dataset label" : "Approved 3D box",{},{},official);
      } catch (const std::exception& problem) { state.boxes_error = problem.what(); }
    }
    return;
  }

  if (state.issue) {
    const auto kind = state.issue->filter.kind;
    for (const auto& row : state.issue->boxes)
      add(row.box,row.score,IssueColor(kind),IssueLabel(kind),camera_match(row),matched_reference(row),
          kind != FusionIssueKind::FalsePositive);
    return;
  }

  const auto color = SourceColor(state.source);
  if (state.source == ComparisonSource::Dataset) {
    for (const auto& row : state.results->dataset.boxes) add(row.box,row.score,color,nullptr,{},{},true);
  } else if (const auto* detector = SelectedDetector(state.results, state.source)) {
    for (const auto& row : detector->boxes) {
      const auto* outcome = row.camera_recovered
        ? (row.false_positive ? "Camera recovery · False positive" : "Camera recovery · Matched dataset label")
        : (row.false_positive ? "False positive" : "Matched dataset label");
      add(row.box, row.score, row.false_positive ? FalsePositiveColor : color,
          outcome,camera_match(row),matched_reference(row));
    }
    if (state.show_missed) {
      for (const auto& box : detector->missed) add(box,{},MissedColor,"Missed dataset label",{},{},true);
    }
  }
}

void LoadPreviewReport(CameraLidarPreview& state, const std::filesystem::path& file, bool open_summary,
                       std::filesystem::path single_submission = {})
{
  auto report = ReadFusionReport(file);
  auto results = FindFusionResults(*report, state.frame);
  const auto selected = EffectiveSource(state);
  const bool keep_source = SelectedDetector(state.results, selected) && SelectedDetector(results, selected);
  ClearIssueReview(state);
  if (results) {
    state.source = keep_source ? selected : results->lidar ? ComparisonSource::Lidar
                 : results->fusion ? ComparisonSource::Fusion
                 : results->camera ? ComparisonSource::Camera : ComparisonSource::Dataset;
  }
  state.report = std::move(report);
  state.results = std::move(results);
  state.results_file = file;
  state.rescore_threshold = Argoverse2RescoreThreshold(*state.report,file.parent_path());
  state.single_submission = std::move(single_submission);
  state.project_boxes = true;
  state.results_error.clear();
  state.navigation_notice.clear();
  if (open_summary) {
    state.show_summary = state.source != ComparisonSource::Dataset && GetFusionSummary(*state.report) != nullptr;
  }
}

void StartPreviewReport(CameraLidarPreview& state, const std::filesystem::path& reports_root,
                        const std::filesystem::path& input = {}, const std::filesystem::path& comparison = {})
{
  if (report_job.Active()) return;
  if (!state.can_build_report) throw std::runtime_error("Open an imported nuScenes recording to prepare a report.");
  if (reports_root.empty()) throw std::runtime_error("The application reports folder is unavailable.");
  std::filesystem::path single_submission;
  const bool provenance = input.filename() == "provenance.json";
  if (provenance && IsNuScenesOfficialEvaluation(input)) {
    if (!state.report || state.results_file.empty()) {
      throw std::runtime_error("Open the matching comparison report before attaching devkit scores.");
    }
    single_submission = state.single_submission;
    report_job.StartEvaluation(state.session->manifest, reports_root, state.results_file, input.parent_path());
  } else if (input.empty() || provenance) {
    report_job.Start(state.session->manifest, reports_root, input.parent_path());
  } else {
    if (comparison.empty()) single_submission = input;
    report_job.StartSubmission(state.session->manifest, reports_root, input, comparison,
                              comparison.empty() ? std::filesystem::path{} : state.results_file);
  }
  state.pending_single_submission = std::move(single_submission);
  state.results_error.clear();
}

void RefreshRoadFrame(CameraLidarPreview& state)
{
  state.road_frame.reset();
  state.road_texture = {};
  state.road_file.clear();
  state.road_error.clear();
  try {
    for (const auto& report : state.road_reports) {
      if (auto frame = FindRoadLabels(*report.labels, state.frame, state.frame.cameras.at(state.camera))) {
        state.road_frame = std::move(frame);
        state.road_file = report.file;
        return;
      }
    }
  } catch (const std::exception& problem) {
    state.road_error = problem.what();
  }
}

void LoadRoadReport(CameraLidarPreview& state, const std::filesystem::path& file)
{
  auto labels = ReadRoadLabelReport(file, *state.session);
  auto& reports = state.road_reports;
  reports.erase(std::remove_if(reports.begin(), reports.end(), [&](const auto& previous) {
    return previous.file == file;
  }), reports.end());
  reports.insert(reports.begin(), {file, std::move(labels)});
  constexpr std::size_t recent_reports = 8;
  if (reports.size() > recent_reports) reports.pop_back();
  state.show_road = true;
  state.show_bev = false;
  state.show_points = false;
  state.show_boxes = state.frame.dataset != "argoverse2" && !state.bundled_labels.empty() && !state.report;
  state.project_boxes = true;
  state.show_summary = false;
  state.results_error.clear();
  RefreshRoadFrame(state);
}

void StartRoadReport(CameraLidarPreview& state, const std::filesystem::path& reports_root)
{
  const auto root = reports_root.parent_path();
  if (state.frame.dataset == "argoverse2")
    report_job.StartArgoverse2RoadLabels(state.session->manifest,root / "datasets",root / "road-labels",state.frame.scene);
  else
    report_job.StartRoadLabels(state.session->manifest, root / "road-labels",
                               root / "datasets" / "nuscenes-road-map-v1.3", state.frame.scene);
  state.road_job_scene = state.frame.scene;
  state.results_error.clear();
}

void PollPreviewReport()
{
  if (!report_job.Active()) return;
  try {
    if (const auto file = report_job.Poll(); file && preview) {
      if (!preview->road_job_scene.empty()) LoadRoadReport(*preview, *file);
      else if (preview->exporting_frame) preview->saved_frame = file->parent_path();
      else if (preview->av2_detection.running) {
        LoadPreviewReport(*preview,*file,true);
        preview->show_road = false;
        preview->show_bev = false;
        preview->show_points = false;
        preview->show_boxes = true;
      } else if (preview->confirming) {
        LoadPreviewReport(*preview, *file, false);
        preview->source = ComparisonSource::Fusion;
        preview->show_missed = false;
        preview->show_summary = false;
        preview->show_boxes = true;
        preview->show_road = false;
        preview->show_bev = false;
      } else LoadPreviewReport(*preview, *file, true, std::exchange(preview->pending_single_submission, {}));
    }
  } catch (const std::exception& problem) {
    if (preview) {
      preview->pending_single_submission.clear();
      preview->results_error = problem.what();
    }
  }
  if (preview && !report_job.Active()) {
    preview->road_job_scene.clear();
    preview->confirming = false;
    preview->av2_detection.running = false;
    preview->exporting_frame = false;
  }
}

void ReadPickedResults(CameraLidarPreview& state, const std::filesystem::path& reports_root)
{
  try {
    const auto picked = results_picker.Poll();
    if (!picked) return;
    const bool compare = std::exchange(state.pick_comparison, false);
    if (!picked->error.empty()) {
      state.results_error = picked->error;
    } else if (!picked->path.empty()) {
      if (!compare && IsRoadLabelReport(picked->path)) {
        LoadRoadReport(state, picked->path);
        return;
      }
      const bool provenance = picked->path.filename() == "provenance.json";
      const bool submission = !provenance && IsNuScenesSubmission(picked->path);
      if (compare) {
        if (!submission) throw std::runtime_error("Choose a second nuScenes prediction JSON to compare.");
        StartPreviewReport(state, reports_root, picked->path, state.single_submission);
      } else if (provenance || submission) {
        StartPreviewReport(state, reports_root, picked->path);
      } else {
        LoadPreviewReport(state, picked->path, false);
      }
    }
  } catch (const std::exception& problem) {
    state.pick_comparison = false;
    state.results_error = problem.what();
  }
}

void DrawIssueReview(CameraLidarPreview& state)
{
  const auto& issue = *state.issue;
  const auto& scope = issue.filter.scene.empty() ? issue.filter.class_name : issue.filter.scene;
  ImGui::TextWrapped("%s   ·   %s   ·   %zu of %zu matching frames", IssueLabel(issue.filter.kind),
                     scope.empty() ? "All frames" : scope.c_str(), issue.position + 1, issue.frames.size());
  SameLineIfFits("Clear filter");
  if (ImGui::Button("Clear filter")) ClearIssueReview(state);
}

const FusionSummary* DrawComparison(CameraLidarPreview& state, const std::filesystem::path& reports_root)
{
  ReadPickedResults(state, reports_root);
  const auto* summary = state.report ? GetFusionSummary(*state.report) : nullptr;
  if (!summary) state.show_summary = false;
  const bool can_build = state.can_build_report && !reports_root.empty();
  const bool av2 = state.frame.dataset == "argoverse2";
  const bool can_build_road = can_build || (av2 && !reports_root.empty());
  if (report_job.Active()) {
    if (state.confirming) {
      const auto status = report_job.SurroundProgress();
      ImGui::TextDisabled("%s",status.empty() ? "Checking synchronized camera images…" : status.c_str());
      SameLineIfFits("Stop");
      if (ImGui::Button("Stop")) report_job.Cancel();
    } else if (state.av2_detection.running) {
      const auto status = report_job.SurroundProgress();
      ImGui::TextDisabled("%s",status.empty() ? "Starting LiDAR detection…" : status.c_str());
      SameLineIfFits("Stop");
      if (ImGui::Button("Stop")) report_job.Cancel();
    } else if (state.exporting_frame) {
      const auto progress = report_job.SurroundProgress();
      ImGui::TextDisabled("%s",progress.empty() ? "Saving camera and LiDAR captures…" : progress.c_str());
      SameLineIfFits("Stop");
      if (ImGui::Button("Stop")) report_job.Cancel();
    } else if (state.road_job_scene.empty()) ImGui::TextDisabled("Preparing report...");
    else {
      const auto status = report_job.SurroundProgress();
      ImGui::TextDisabled("%s",status.empty() ? "Preparing road labels…" : status.c_str());
      SameLineIfFits("Stop");
      if (ImGui::Button("Stop")) report_job.Cancel();
    }
  }
  if (state.show_image_labels) {
    if (!state.results_error.empty()) ImGui::TextWrapped("%s",state.results_error.c_str());
    return nullptr;
  }
  ImGui::BeginDisabled(results_picker.Active() || report_job.Active());
  if (ImGui::Button("Open results...")) {
    try {
      const auto& current = state.results_file.empty() && !state.road_reports.empty() ?
                            state.road_reports.front().file : state.results_file;
      const auto directory = reports_root / "av2-detection";
      results_picker.OpenFile(!current.empty() ? current.parent_path() :
                              av2 && std::filesystem::is_directory(directory) ? directory : std::filesystem::current_path());
      state.pick_comparison = false;
    } catch (const std::exception& problem) {
      state.results_error = problem.what();
    }
  }
  if (ImGui::BeginItemTooltip()) {
    ImGui::TextUnformatted(can_build ? "Open a Studio report, nuScenes prediction JSON, or LCF3D provenance.json."
                                     : "Open a Studio comparison report JSON.");
    if (can_build_road) ImGui::TextUnformatted("You can also open road label reports here.");
    if (can_build) ImGui::TextUnformatted("You can also open devkit evaluation provenance.json.");
    if (!state.results_file.empty()) ImGui::Text("Loaded %s", state.results_file.filename().u8string().c_str());
    ImGui::EndTooltip();
  }
  if (av2 && state.can_detect_av2 && !reports_root.empty()) {
    DrawArgoverse2DetectionSetup(state.av2_detection,state.session->manifest,reports_root / "av2-detection",
                                report_job,state.results_error);
    if (state.rescore_threshold) {
      DrawArgoverse2Rescore(state.av2_detection,state.session->manifest,reports_root / "av2-detection",
                           state.results_file,*state.rescore_threshold,report_job,state.results_error);
    }
  }
  if (can_build && !state.single_submission.empty()) {
    constexpr char compare_label[] = "Compare another...";
    SameLineIfFits(compare_label);
    if (ImGui::Button(compare_label)) {
      try {
        results_picker.OpenFile(state.single_submission.parent_path());
        state.pick_comparison = true;
      } catch (const std::exception& problem) {
        state.results_error = problem.what();
      }
    }
    ImGui::SetItemTooltip("Compare another model or checkpoint on the same recorded frames.");
  }
  const bool av2_can_confirm = av2 && state.can_detect_av2 && !reports_root.empty();
  if ((can_build || av2_can_confirm) && state.results && state.results->lidar && !state.results->fusion &&
      !state.results->camera && (av2_can_confirm || !state.results->candidate) && !state.results_file.empty()) {
    SameLineIfFits("Check with cameras");
    if (ImGui::Button("Check with cameras")) {
      try {
        report_job.StartCameraConfirmation(state.session->manifest,reports_root,state.results_file,av2);
        state.confirming = true;
        state.results_error.clear();
      } catch (const std::exception& problem) { state.results_error = problem.what(); }
    }
    ImGui::SetItemTooltip("Check %s against YOLOX-s in the synchronized cameras.",
                          state.results->lidar->name.c_str());
    if (can_build && state.report && HasCameraRecoveryCandidates(*state.report)) {
      SameLineIfFits("Recover with cameras");
      if (ImGui::Button("Recover with cameras")) {
        try {
          report_job.StartCameraConfirmation(state.session->manifest, reports_root, state.results_file, false, true);
          state.confirming = true;
          state.results_error.clear();
        } catch (const std::exception& problem) { state.results_error = problem.what(); }
      }
      ImGui::SetItemTooltip("Keep LiDAR boxes at 0.35 or above. Recover candidates from 0.15 to 0.35 with same-class camera evidence.");
    }
  }
  if (!state.report && can_build) {
    SameLineIfFits("Load dataset labels");
    if (ImGui::Button("Load dataset labels")) {
      try {
        StartPreviewReport(state, reports_root);
      } catch (const std::exception& problem) {
        state.results_error = problem.what();
      }
    }
  }
  if (can_build_road && !state.road_frame && state.road_job_scene.empty()) {
    constexpr char label[] = "Build road labels";
    SameLineIfFits(label);
    if (ImGui::Button(label)) {
      try {
        StartRoadReport(state, reports_root);
      } catch (const std::exception& problem) {
        state.results_error = problem.what();
      }
    }
    ImGui::SetItemTooltip("%s",av2 ? "Project the original 3D lane markings, crossings and drivable area for this log."
                                  : "First use downloads the 399 MB nuScenes map expansion.");
  } else if (state.road_frame) {
    constexpr char label[] = "Road labels";
    SameLineIfWidthFits(CheckboxWidth(label));
    if (ImGui::Checkbox(label, &state.show_road)) {
      if (!state.show_road) state.show_bev = false;
      else state.show_summary = false;
    }
    if (state.show_road) {
      constexpr char bev_label[] = "BEV mask";
      SameLineIfWidthFits(CheckboxWidth(bev_label));
      ImGui::Checkbox(bev_label, &state.show_bev);
      SameLineIfFits("Copy export path");
      if (ImGui::Button("Copy export path")) ImGui::SetClipboardText(state.road_file.parent_path().u8string().c_str());
      ImGui::SetItemTooltip("Copy the folder with projected labels and drivable-area PNGs.");
    }
  }
  ImGui::EndDisabled();
  if (state.report) {
    if (summary) {
      const char* summary_label = state.show_summary ? "Back to preview" : "Report summary";
      SameLineIfFits(summary_label);
      if (ImGui::Button(summary_label)) state.show_summary = !state.show_summary;
    }
    const auto effective_source = EffectiveSource(state);
    const auto* source_label = SourceLabel(effective_source,state.results);
    const auto& style = ImGui::GetStyle();
    const float text_width = ImGui::CalcTextSize(source_label).x + 2.f*style.FramePadding.x + ImGui::GetFrameHeight();
    const float comparison_width = std::clamp(text_width,185.f,320.f);
    SameLineIfWidthFits(comparison_width);
    ImGui::SetNextItemWidth(std::clamp(ImGui::GetContentRegionAvail().x, 1.f, comparison_width));
    if (ImGui::BeginCombo("##DetectionSource",source_label)) {
      for (const auto source : ComparisonSources) {
        if (source != ComparisonSource::Dataset && !SelectedDetector(state.results, source)) continue;
        if (ImGui::Selectable(SourceLabel(source, state.results), source == effective_source) && source != effective_source) {
          ClearIssueReview(state);
          state.source = source;
          state.project_boxes = true;
          state.navigation_notice.clear();
        }
      }
      ImGui::EndCombo();
    } else if (const auto* detector = SelectedDetector(state.results, effective_source)) {
      ImGui::SetItemTooltip("%s", detector->name.c_str());
    }

    if (state.show_summary) return summary;
    if (state.issue) {
      DrawIssueReview(state);
    } else if (!state.results) {
      if (state.results_error.empty()) ImGui::TextWrapped("The loaded comparison has no entry for this frame.");
    } else if (const auto* detector = SelectedDetector(state.results, state.source)) {
      if (state.show_boxes && !detector->missed.empty()) {
        constexpr char missed_label[] = "Show missed boxes";
        SameLineIfWidthFits(CheckboxWidth(missed_label));
        if (ImGui::Checkbox(missed_label, &state.show_missed)) state.project_boxes = true;
      }
      ImGui::TextDisabled("All views");
      SameLineIfFits("999 matched");
      ImGui::TextColored(ImGui::ColorConvertU32ToFloat4(SourceColor(state.source)), "%zu matched", detector->matched);
      if (ImGui::IsItemHovered() && ImGui::BeginTooltip()) {
        ImGui::TextUnformatted(detector->name.c_str());
        ImGui::Text("Same-class centers within %.2f m", state.results->match_distance_m);
        ImGui::EndTooltip();
      }
      const auto false_positives = std::count_if(detector->boxes.begin(), detector->boxes.end(),
                                                [](const auto& box) { return box.false_positive; });
      const auto draw_count = [](std::size_t count, const char* label, ImU32 color) {
        char text[64];
        std::snprintf(text, sizeof(text), "%zu %s", count, label);
        SameLineIfWidthFits(ImGui::CalcTextSize(text).x);
        ImGui::TextColored(ImGui::ColorConvertU32ToFloat4(color), "%s", text);
      };
      draw_count(static_cast<std::size_t>(false_positives), false_positives == 1 ? "false positive" : "false positives",
                 FalsePositiveColor);
      draw_count(detector->missed.size(), "missed", MissedColor);
    } else if (state.source == ComparisonSource::Dataset) {
      const auto count = state.results->dataset.boxes.size();
      ImGui::Text("%zu dataset box%s in this frame", count, count == 1 ? "" : "es");
    } else {
      ImGui::TextWrapped("%s results are unavailable for this frame.", SourceLabel(state.source, state.results));
    }
  }
  if (!state.results_error.empty()) ImGui::TextWrapped("%s", state.results_error.c_str());
  return nullptr;
}

const char* PairedIssueExplanation(FusionIssueKind kind)
{
  if (kind == FusionIssueKind::Recovered) {
    return "Camera + LiDAR matched a dataset box that LiDAR alone missed in that frame.";
  }
  if (kind == FusionIssueKind::NewlyMissed) {
    return "Camera + LiDAR missed a dataset box that LiDAR alone matched in that frame.";
  }
  return nullptr;
}

bool IssueLink(const char* value, FusionIssueKind kind, FusionDetector detector, const char* scope)
{
  ImGui::PushID(static_cast<int>(kind));
  ImGui::PushID(static_cast<int>(detector));
  ImGui::PushStyleColor(ImGuiCol_TextLink, IssueColor(kind));
  const bool clicked = ImGui::TextLink(value);
  ImGui::PopStyleColor();
  if (const auto* explanation = PairedIssueExplanation(kind)) {
    ImGui::SetItemTooltip("%s\nOpen the matching frames in %s.", explanation, scope);
  } else {
    ImGui::SetItemTooltip("%s for %s in %s. Open the matching frames.", IssueLabel(kind),
                          SourceLabel(DetectorSource(detector)), scope);
  }
  ImGui::PopID();
  ImGui::PopID();
  return clicked;
}

std::optional<FusionIssueFilter> DrawSummaryTable(const char* id, const char* label,
                                                 const std::vector<FusionSummaryRow>& rows, bool by_scene,
                                                 ComparisonSource source,
                                                 const std::vector<ComparisonSource>& comparison, bool changes,
                                                 const std::optional<FusionResults>& results)
{
  const bool detection = source != ComparisonSource::Dataset;
  const bool both = !comparison.empty();
  const int columns = (both ? 1 + static_cast<int>(comparison.size()) : detection ? 4 : 2) + (changes ? 2 : 0);
  const auto flags = ImGuiTableFlags_RowBg | ImGuiTableFlags_BordersInnerH | ImGuiTableFlags_SizingStretchProp;
  if (!ImGui::BeginTable(id, columns, flags)) return std::nullopt;

  ImGui::TableSetupColumn(label);
  if (both) {
    for (const auto mode : comparison) ImGui::TableSetupColumn(SourceLabel(mode, results));
  } else if (detection) {
    ImGui::TableSetupColumn("Matched");
    ImGui::TableSetupColumn("False positives");
    ImGui::TableSetupColumn("Missed");
  } else {
    ImGui::TableSetupColumn("Dataset boxes");
  }
  if (changes) {
    ImGui::TableSetupColumn("Recovered");
    ImGui::TableSetupColumn("Newly missed");
  }
  ImGui::TableHeadersRow();

  std::optional<FusionIssueFilter> request;
  const auto number = [](std::optional<std::size_t> count) {
    ImGui::TableNextColumn();
    if (count) ImGui::Text("%zu", *count);
    else ImGui::TextDisabled("-");
  };
  for (const auto& row : rows) {
    ImGui::TableNextRow();
    ImGui::TableNextColumn();
    const auto* title = by_scene ? Argoverse2RecordingName(row.label) : nullptr;
    ImGui::TextWrapped("%s", title ? title : row.label.c_str());
    ImGui::PushID(row.label.c_str());

    const auto issue_number = [&](std::optional<std::size_t> count, FusionIssueKind kind, FusionDetector mode,
                                  bool inline_count = false) {
      if (!inline_count) ImGui::TableNextColumn();
      if (!count) {
        ImGui::TextDisabled("-");
        return;
      }
      char value[32];
      std::snprintf(value, sizeof(value), "%zu", *count);
      if (inline_count) SameLineIfWidthFits(ImGui::CalcTextSize(value).x, 3.f);
      if (*count == 0) {
        ImGui::TextDisabled("%s", value);
      } else if (IssueLink(value, kind, mode, row.label.c_str())) {
        request = FusionIssueFilter{kind, mode, by_scene ? row.label : std::string{},
                                    by_scene ? std::string{} : row.label};
      }
    };
    const auto detector = [&](const std::optional<FusionSummaryCounts>& count, FusionDetector mode) {
      ImGui::TableNextColumn();
      if (!count) {
        ImGui::TextDisabled("-");
        return;
      }
      ImGui::Text("%zu /", count->matched);
      issue_number(count->false_positives, FusionIssueKind::FalsePositive, mode, true);
      SameLineIfWidthFits(ImGui::CalcTextSize("/").x, 3.f);
      ImGui::TextUnformatted("/");
      issue_number(count->missed, FusionIssueKind::Missed, mode, true);
    };

    if (both) {
      for (const auto mode : comparison) detector(SourceCounts(row, mode), SourceDetector(mode));
    } else if (detection) {
      const auto& count = SourceCounts(row, source);
      const auto mode = SourceDetector(source);
      number(count ? std::optional<std::size_t>(count->matched) : std::nullopt);
      issue_number(count ? std::optional<std::size_t>(count->false_positives) : std::nullopt,
                   FusionIssueKind::FalsePositive, mode);
      issue_number(count ? std::optional<std::size_t>(count->missed) : std::nullopt, FusionIssueKind::Missed, mode);
    } else {
      number(row.reference_boxes);
    }
    if (changes) {
      issue_number(row.changes ? std::optional<std::size_t>(row.changes->recovered) : std::nullopt,
                   FusionIssueKind::Recovered, FusionDetector::Fusion);
      issue_number(row.changes ? std::optional<std::size_t>(row.changes->newly_missed) : std::nullopt,
                   FusionIssueKind::NewlyMissed, FusionDetector::Fusion);
    }
    ImGui::PopID();
  }
  ImGui::EndTable();
  return request;
}

void DrawOfficialMetrics(const FusionOfficialEvaluation& official, const std::optional<FusionResults>& results)
{
  ImGui::TextWrapped("nuScenes devkit %s   ·   %zu sample%s", official.split.c_str(), official.samples,
                     official.samples == 1 ? "" : "s");
  const auto draw_scores = [&results](ComparisonSource source, const FusionOfficialScores& scores) {
    ImGui::TextWrapped("%s   mAP %.2f%%   NDS %.2f%%", SourceLabel(source, results),
                       100.0 * scores.mean_ap, 100.0 * scores.nd_score);
  };
  if (official.lidar) draw_scores(ComparisonSource::Lidar, *official.lidar);
  if (official.fusion) draw_scores(ComparisonSource::Fusion, *official.fusion);
  if (official.camera) draw_scores(ComparisonSource::Camera, *official.camera);
  if (official.candidate) draw_scores(ComparisonSource::Candidate, *official.candidate);
}

void DrawReportSummary(CameraLidarPreview& state, const FusionSummary& summary)
{
  if (!state.results_error.empty()) ImGui::TextWrapped("%s", state.results_error.c_str());
  if (!ImGui::BeginChild("##FusionReportSummary", ImVec2(0.f, 0.f), ImGuiChildFlags_Borders)) {
    ImGui::EndChild();
    return;
  }

  const auto& overall = summary.overall;
  std::vector<ComparisonSource> comparison;
  for (const auto source : ComparisonSources) {
    if (SourceCounts(overall, source)) comparison.push_back(source);
  }
  const auto selected = EffectiveSource(state);
  const auto active = SourceCounts(overall, selected) ? selected
                    : !comparison.empty() ? comparison.front() : ComparisonSource::Dataset;
  const float width = ImGui::GetContentRegionAvail().x;
  if (comparison.size() < 2 || width < 510.f) comparison.clear();
  const bool both = !comparison.empty();
  const bool changes = overall.changes && width >= 550.f;
  std::optional<FusionIssueFilter> request;
  const auto total_link = [&](std::size_t count, const char* suffix, FusionIssueKind kind, FusionDetector detector,
                              bool same_line, float spacing = -1.f) {
    char value[64];
    std::snprintf(value, sizeof(value), "%zu%s", count, suffix);
    if (same_line) SameLineIfWidthFits(ImGui::CalcTextSize(value).x, spacing);
    if (count) {
      if (IssueLink(value, kind, detector, "the report")) request = FusionIssueFilter{kind, detector, {}, {}};
    } else {
      ImGui::TextDisabled("%s", value);
      if (const auto* explanation = PairedIssueExplanation(kind)) ImGui::SetItemTooltip("%s", explanation);
    }
  };
  ImGui::TextWrapped("%zu frame%s   %zu dataset box%s", summary.frames, summary.frames == 1 ? "" : "s",
                     overall.reference_boxes, overall.reference_boxes == 1 ? "" : "es");
  if (!summary.scope.empty()) ImGui::TextWrapped("%s",summary.scope.c_str());
  if (both) {
    ImGui::TextWrapped("Matched / false positives / missed");
    const auto detector_total = [&](const FusionSummaryCounts& count, ComparisonSource source, FusionDetector mode) {
      ImGui::TextWrapped("%s  %zu /", SourceLabel(source, state.results), count.matched);
      if (const auto* detector = SelectedDetector(state.results, source)) {
        ImGui::SetItemTooltip("%s", detector->name.c_str());
      }
      total_link(count.false_positives, "", FusionIssueKind::FalsePositive, mode, true, 3.f);
      SameLineIfWidthFits(ImGui::CalcTextSize("/").x, 3.f);
      ImGui::TextUnformatted("/");
      total_link(count.missed, "", FusionIssueKind::Missed, mode, true, 3.f);
    };
    for (const auto source : comparison) detector_total(*SourceCounts(overall, source), source, SourceDetector(source));
  } else if (active != ComparisonSource::Dataset) {
    const auto& count = *SourceCounts(overall, active);
    const auto mode = SourceDetector(active);
    ImGui::TextWrapped("%s   %zu matched", SourceLabel(active, state.results), count.matched);
    total_link(count.false_positives, count.false_positives == 1 ? " false positive" : " false positives",
               FusionIssueKind::FalsePositive, mode, true);
    total_link(count.missed, " missed", FusionIssueKind::Missed, mode, true);
  }
  if (overall.changes) {
    total_link(overall.changes->recovered, " recovered", FusionIssueKind::Recovered, FusionDetector::Fusion, false);
    total_link(overall.changes->newly_missed, " newly missed", FusionIssueKind::NewlyMissed, FusionDetector::Fusion, true);
  }
  if (summary.official) DrawOfficialMetrics(*summary.official, state.results);
  ImGui::SeparatorText("Scenes");
  if (auto picked = DrawSummaryTable("##FusionSummaryScenes", "Scene", summary.by_scene, true, active, comparison, changes, state.results)) {
    request = std::move(picked);
  }
  ImGui::SeparatorText("Object classes");
  if (auto picked = DrawSummaryTable("##FusionSummaryClasses", "Class", summary.by_class, false, active, comparison, changes, state.results)) {
    request = std::move(picked);
  }
  ImGui::EndChild();
  if (request) OpenIssueReview(state, std::move(*request));
}

void RequestCamera(CameraLidarPreview& state)
{
  state.texture = {};
  state.requested_camera_detail = false;
  state.points.clear();
  state.point_shift.reset();
  state.yaw_shift.reset();
  state.points_ready = false;
  state.error.clear();
  RefreshRoadFrame(state);
  const auto& camera = state.frame.cameras[state.camera];
  try {
    std::optional<FrameHandle> lidar;
    if (!state.scan) lidar = MakeLidarFrame(state.frame);
    state.camera_request = PreviewLoader().Request(camera.image,camera.geometry->image_size,std::move(lidar),state.scan);
  } catch (const std::exception& error) {
    if (state.camera_request) PreviewLoader().Cancel();
    state.camera_request.reset();
    state.playback.reset();
    state.error = error.what();
  }
}

void RequestCameraDetail(CameraLidarPreview& state, const SessionCamera& camera)
{
  if (state.requested_camera_detail || state.camera_request || state.playback || !state.image_view.IsZoomed()) return;
  const auto [width,height] = camera.geometry->image_size;
  if (std::max(state.texture.width,state.texture.height) >= std::max(width,height)) return;
  state.requested_camera_detail = true;
  try {
    state.camera_request = PreviewLoader().Request(camera.image,camera.geometry->image_size,std::nullopt,state.scan,
                                                  CameraImageResolution::Detail);
  } catch (const std::exception&) {}
}

void FinishCamera(CameraLidarPreview& state)
{
  if (!state.camera_request) return;
  auto result = PreviewLoader().Poll(*state.camera_request);
  if (!result) return;
  state.camera_request.reset();
  const bool refining = state.texture.handle != 0;
  if (!refining) {
    state.scan = std::move(result->scan);
    state.error = std::move(result->error);
    if (!state.error.empty()) state.playback.reset();
  }
  if (result->rgba.empty()) return;
  try {
    const auto& rgba = result->rgba;
    if (!state.renderer) state.renderer = studio::render::CreateOpenGLRenderer();
    state.texture = state.renderer->UploadImage({rgba.datastart, rgba.dataend}, rgba.cols, rgba.rows);
  } catch (const std::exception& problem) {
    if (!refining) {
      state.playback.reset();
      state.error = problem.what();
    }
  }
}

bool UsePreviewIn3D(CameraLidarPreview& state)
{
  try {
    const auto& camera = state.frame.cameras.at(state.camera);
    if (!CanPreviewCameraLidar(state.frame, camera.channel)) {
      throw std::runtime_error("This frame needs an available camera image and LiDAR scan.");
    }
    if (!state.error.empty()) throw std::runtime_error(state.error);
    if (!state.texture.handle || !state.scan || state.scan->empty()) {
      throw std::runtime_error("This frame needs a readable camera image and LiDAR scan with points.");
    }
    state.use_in_3d(state.frame_index, camera.channel);
    return true;
  } catch (const std::exception& problem) {
    state.transition_error = problem.what();
    return false;
  }
}

void DrawBoxNames(const std::vector<ProjectedBox>& boxes, ImDrawList& draw, ImVec2 origin, float scale)
{
  const auto end = ImGui::GetItemRectMax();
  std::vector<std::array<float, 4>> used;
  for (const auto& box : boxes) {
    if (box.color == MissedColor) continue;
    const auto& b = box.image.bounds;
    const float center = origin.x + float((b[0] + b[2]) * .5) * scale;
    const float top = origin.y + float(b[1]) * scale;
    char text[96];
    if (box.source.id.rfind("track-", 0) == 0)
      std::snprintf(text,sizeof(text),"%s #%s  %.0f m",box.source.label.c_str(),box.source.id.c_str()+6,box.range);
    else std::snprintf(text,sizeof(text),"%s  %.0f m",
                  box.source.label == "pedestrian" ? "person" : box.source.label.c_str(),box.range);
    const auto size = ImGui::CalcTextSize(text);
    const float w = size.x + 12.f, h = size.y + 6.f;
    if (w > end.x - origin.x || center < origin.x || center > end.x) continue;
    const float x = std::clamp(center - w * .5f, origin.x, end.x - w);
    for (int i = 1; i <= 3; ++i) {
      const float y = top - i * (h + 4.f);
      if (y < origin.y) break;
      if (std::any_of(used.begin(), used.end(), [&](const auto& r) {
        return x < r[2] + 3 && x + w + 3 > r[0] && y < r[3] + 3 && y + h + 3 > r[1];
      })) continue;
      used.push_back({x, y, x + w, y + h});
      draw.AddLine({center, y + h}, {center, top}, box.color, 1.5f);
      draw.AddRectFilled({x, y}, {x + w, y + h}, IM_COL32(11, 19, 30, 238), 4.f);
      draw.AddRect({x, y}, {x + w, y + h}, box.color, 4.f);
      draw.AddText({x + 6.f, y + 3.f}, IM_COL32_WHITE, text);
      break;
    }
  }
}

void DrawBoxes(CameraLidarPreview& state, ImDrawList& draw, ImVec2 origin, float scale, float thickness)
{
  const auto mouse = ImGui::GetMousePos();
  const double x = (mouse.x - origin.x) / scale;
  const double y = (mouse.y - origin.y) / scale;
  ProjectedBox* hovered = nullptr;
  double nearest = std::numeric_limits<double>::infinity();
  const bool inspect = ImGui::IsItemHovered();
  if (inspect && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) state.highlighted_box.clear();
  const auto outline = [&](const BoxProjection& image, ImU32 color, float width) {
    for (const auto& edge : image.edges) {
      draw.AddLine({origin.x + float(edge[0]) * scale, origin.y + float(edge[1]) * scale},
                   {origin.x + float(edge[2]) * scale, origin.y + float(edge[3]) * scale},color,width);
    }
  };
  for (auto& box : state.boxes) {
    outline(box.image,box.color,box.focused ? thickness + 2.f : thickness);
    if (box.source.id == state.highlighted_box) outline(box.image,IM_COL32(245,248,253,255),2.5f);
    if (inspect) {
      const auto& b = box.image.bounds;
      if (x >= b[0] && x <= b[2] && y >= b[1] && y <= b[3]) {
        const auto& geometry = *state.frame.cameras[state.camera].geometry;
        if (const auto depth = DistanceToBoxAtCameraPixel(geometry,box.source,x,y); depth && *depth < nearest) {
          hovered = &box;
          nearest = *depth;
        }
      }
    }
  }
  if (!hovered) return;
  if (auto& reference = hovered->reference) {
    if (!reference->projected) {
      const auto& camera = state.frame.cameras[state.camera];
      reference->image = ProjectReviewBox(reference->box,{camera,*camera.geometry,"session_calibration"});
      reference->projected = true;
    }
    if (reference->image) outline(*reference->image,SourceColor(ComparisonSource::Dataset),2.f);
  }
  if (const auto& match = hovered->camera_match) {
    const auto& b = match->bounds;
    draw.AddRect({origin.x + float(b[0])*scale,origin.y + float(b[1])*scale},
                 {origin.x + float(b[2])*scale,origin.y + float(b[3])*scale},
                 IM_COL32(255,215,79,255),0.f,0,2.f);
  }
  if (state.scan && !hovered->lidar_returns)
    hovered->lidar_returns = CountLidarPointsInReviewBox(hovered->source,*state.scan);
  const auto point_count = hovered->lidar_returns.value_or(0);
  const bool can_track = !report_job.Active() && !state.dataset_tracks.empty() &&
                         (hovered->reference || hovered->dataset_annotation);
  if (ImGui::IsMouseReleased(ImGuiMouseButton_Right)) {
    state.playback.reset();
    if (!hovered->views) hovered->views = CameraViewsOfReviewBox(state.frame,hovered->source);
    const auto annotation = hovered->outcome ? hovered->outcome : hovered->score ? "Detection" : "Dataset label";
    const auto* identity = can_track ? (hovered->reference ? &hovered->reference->box.id : &hovered->source.id) : nullptr;
    const auto& box = hovered->image.bounds;
    const auto [width,height] = state.frame.cameras[state.camera].geometry->image_size;
    const std::array<float,4> bounds{float(box[0]/width),float(box[1]/height),float(box[2]/width),float(box[3]/height)};
    state.box_actions = BoxActions{hovered->source,bounds,annotation,identity ? *identity : std::string{},
                                   hovered->score,state.frame_index,state.camera,point_count,*hovered->views};
    ImGui::OpenPopup("##BoxActions");
  }
  if (ImGui::BeginTooltip()) {
    ImGui::TextUnformatted(hovered->source.label.c_str());
    if (hovered->outcome) ImGui::TextUnformatted(hovered->outcome);
    if (hovered->score) ImGui::Text("Confidence %.3f", *hovered->score);
    if (const auto& match = hovered->camera_match)
      ImGui::Text("Camera confidence %.2f   IoU %.2f",match->confidence,match->overlap);
    if (const auto& reference = hovered->reference) {
      ImGui::Text("Horizontal center error %.2f m",reference->center_error_m);
      if (reference->image && !reference->image->edges.empty())
        ImGui::TextColored(ImGui::ColorConvertU32ToFloat4(SourceColor(ComparisonSource::Dataset)),"Dataset box");
    }
    ImGui::Text("Object ID %s",hovered->source.id.c_str());
    ImGui::Text("Box center %.1f m",hovered->range);
    if (hovered->lidar_returns) ImGui::Text("LiDAR points in box %zu",*hovered->lidar_returns);
    ImGui::TextDisabled("Right-click for object actions");
    ImGui::EndTooltip();
  }
}

void ReturnFromDatasetTrack()
{
  auto saved = std::exchange(camera_return,{});
  if (!saved) return;
  try { OpenCameraLidarPreview(std::move(saved->session),saved->frame,saved->channel,std::move(saved->use_in_3d)); }
  catch (const std::exception& error) {
    ShowTrackReviewError(error.what());
    return;
  }
  if (!preview) return;
  preview->issue = std::move(saved->issue);
  preview->saved_crop = std::move(saved->saved_crop);
  preview->show_points = saved->points;
  preview->show_boxes = saved->boxes;
  preview->show_names = saved->names;
  preview->show_missed = saved->missed;
  preview->show_ego_path = saved->ego_path;
  preview->mount_only_points = saved->mount_only_points;
  preview->return_to_quality = saved->return_to_quality;
  preview->image_view = saved->image_view;
}

void DrawBoxActions(CameraLidarPreview& state, const std::filesystem::path& crop_root, ImVec2 area, ImVec2 source_size)
{
  if (!ImGui::BeginPopup("##BoxActions")) return;
  const auto& selection = state.box_actions;
  if (selection && state.frame_index == selection->frame && state.camera == selection->camera) {
    ImGui::Text("%s · %zu points",selection->box.label.c_str(),selection->points);
    if (ImGui::MenuItem("Zoom to object")) {
      state.image_view.Focus(state.texture,area,selection->bounds,source_size);
      state.highlighted_box = selection->box.id;
    }
    if (state.scan && selection->points && !crop_root.empty() &&
        ImGui::MenuItem("Save object point cloud",nullptr,false,!report_job.Active())) {
      try {
        state.saved_crop = ExportReviewBoxCrop(crop_root,state.frame,selection->box,*state.scan,
          state.frame.cameras[state.camera].channel,selection->annotation,selection->score);
        state.crop_error.clear();
      } catch (const std::exception& error) { state.crop_error = error.what(); }
    }
    if (!selection->dataset_track.empty() && ImGui::MenuItem("Review dataset track...",nullptr,false,!TrackReviewBusy())) {
      try {
        CameraReturn back{state.session,state.frame_index,state.frame.cameras[state.camera].channel,state.use_in_3d,
                          state.issue,state.saved_crop,state.show_points,state.show_boxes,state.show_names,state.show_missed,
                          state.show_ego_path,state.mount_only_points,state.return_to_quality,state.image_view};
        OpenDatasetTrackObservation(state.session,state.dataset_tracks,selection->dataset_track,state.frame_index,
                                    ReturnFromDatasetTrack);
        camera_return = std::move(back);
        state.opening_review = true;
      } catch (const std::exception& error) { state.crop_error = error.what(); }
    }
    if (selection->views.size() > 1 && ImGui::BeginMenu("Projected camera views")) {
      for (const auto index : selection->views) {
        const auto& channel = state.frame.cameras.at(index).channel;
        if (ImGui::MenuItem(channel.c_str(),nullptr,index == state.camera)) {
          state.selected_box_camera = BoxCameraSelection{index,selection->box.id};
        }
      }
      ImGui::EndMenu();
    }
  } else ImGui::CloseCurrentPopup();
  ImGui::EndPopup();
}

constexpr struct RoadStyle {
  const char* label;
  ImU32 color;
} RoadStyles[]{
  {"Lane divider", IM_COL32(255, 217, 79, 255)},
  {"Road divider", IM_COL32(255, 135, 112, 255)},
  {"Crosswalk", IM_COL32(106, 241, 180, 255)},
  {"Drivable edge", IM_COL32(118, 193, 255, 255)},
};

void DrawRoadLegend(const RoadLabelFrame& road, bool bev = false)
{
  if (bev ? road.bev_vectors.empty() : road.segments.empty()) {
    if (bev) return;
    ImGui::TextDisabled("No mapped road features in this camera.");
    return;
  }
  std::array<bool,std::size(RoadStyles)> present{};
  if (bev) {
    for (const auto& segment : road.bev_vectors) present[static_cast<std::size_t>(segment.layer)] = true;
  } else {
    for (const auto& segment : road.segments) present[static_cast<std::size_t>(segment.layer)] = true;
  }
  bool first = true;
  for (std::size_t i = 0; i < std::size(RoadStyles); ++i) {
    if (!present[i]) continue;
    const auto& style = RoadStyles[i];
    if (!first) SameLineIfWidthFits(ImGui::CalcTextSize(style.label).x);
    ImGui::TextColored(ImGui::ColorConvertU32ToFloat4(style.color), "%s", style.label);
    first = false;
  }
  if (bev || std::none_of(road.segments.begin(),road.segments.end(),[](const auto& segment) { return segment.depth_occluded; }))
    return;
  SameLineIfWidthFits(ImGui::CalcTextSize("Depth hint").x);
  ImGui::TextDisabled("Depth hint");
  ImGui::SetItemTooltip("Faint marks have nearer LiDAR returns.");
}

void DrawRoadSegments(const RoadLabelFrame& road, ImDrawList& draw, ImVec2 origin, float scale)
{
  for (const auto& segment : road.segments) {
    const auto& p = segment.pixels;
    const ImVec2 first{origin.x + p[0] * scale, origin.y + p[1] * scale};
    const ImVec2 last{origin.x + p[2] * scale, origin.y + p[3] * scale};
    const auto color = RoadStyles[static_cast<std::size_t>(segment.layer)].color;
    if (segment.depth_occluded) {
      draw.AddCircleFilled({(first.x + last.x) * .5f, (first.y + last.y) * .5f}, 1.3f,
                           (color & ~IM_COL32_A_MASK) | IM_COL32(0, 0, 0, 115));
    } else {
      draw.AddLine(first, last, IM_COL32(8, 12, 19, 225), 3.6f);
      draw.AddLine(first, last, color, 2.f);
    }
  }
}

void DrawRoadMask(CameraLidarPreview& state)
{
  if (!state.road_texture.handle && state.road_error.empty()) {
    try {
      auto mask = industrial::ReadImage(state.road_frame->bev_mask, cv::IMREAD_GRAYSCALE);
      if (mask.cols != 320 || mask.rows != 320)
        throw std::runtime_error("The drivable-area mask has invalid dimensions.");
      // Align ego forward with the screen top and ego left with the screen left.
      cv::transpose(mask, mask);
      cv::flip(mask, mask, -1);
      cv::Mat rgba(mask.size(), CV_8UC4, cv::Scalar(24, 28, 36, 255));
      rgba.setTo(cv::Scalar(76, 161, 211, 255), mask);
      if (!state.renderer) state.renderer = studio::render::CreateOpenGLRenderer();
      state.road_texture = state.renderer->UploadImage({rgba.datastart, rgba.dataend}, rgba.cols, rgba.rows);
    } catch (const std::exception& problem) {
      state.road_error = problem.what();
    }
  }
  if (!state.road_texture.handle) return;
  ImGui::TextUnformatted("Drivable area   ·   80 m × 80 m   ·   Ego forward up");
  DrawRoadLegend(*state.road_frame, true);
  const auto available = ImGui::GetContentRegionAvail();
  const float width = std::min(available.x, available.y);
  if (width <= 0.f) return;
  ImGui::SetCursorPosX(ImGui::GetCursorPosX() + (available.x - width) * .5f);
  ImGui::Image(ImTextureID(state.road_texture.handle), {width, width});
  const auto origin = ImGui::GetItemRectMin();
  const ImVec2 center{origin.x + width * .5f, origin.y + width * .5f};
  auto* draw = ImGui::GetWindowDrawList();
  draw->PushClipRect(origin, ImGui::GetItemRectMax(), true);
  const float scale = width / 80.f;
  for (const auto& vector : state.road_frame->bev_vectors) {
    const auto& p = vector.meters;
    const auto color = RoadStyles[static_cast<std::size_t>(vector.layer)].color;
    draw->AddLine({center.x - p[1] * scale, center.y - p[0] * scale},
                  {center.x - p[3] * scale, center.y - p[2] * scale}, color, 1.5f);
  }
  draw->AddTriangleFilled({center.x, center.y - 7.f}, {center.x - 5.f, center.y + 5.f},
                          {center.x + 5.f, center.y + 5.f}, IM_COL32_WHITE);
  draw->PopClipRect();
}

bool ShowsImageLabel(const CameraLidarPreview& state,const CameraImageLabel& label)
{
  return state.hidden_image_label_classes.count(label.class_name) == 0;
}

void DrawImageLabelFilter(CameraLidarPreview& state)
{
  if (!state.image_labels || state.image_labels->classes.size() < 2) return;
  SameLineIfFits("Classes");
  if (ImGui::SmallButton("Classes")) ImGui::OpenPopup("##ImageLabelClasses");
  ImGui::SetItemTooltip("Filter which 2D labels appear in the viewer.");
  if (!ImGui::BeginPopup("##ImageLabelClasses")) return;
  if (ImGui::SmallButton("All")) state.hidden_image_label_classes.clear();
  ImGui::SameLine();
  if (ImGui::SmallButton("None")) {
    const auto& classes = state.image_labels->classes;
    state.hidden_image_label_classes.insert(classes.begin(),classes.end());
  }
  const auto& classes = state.image_labels->classes;
  const float height = std::min(240.f,ImGui::GetFrameHeightWithSpacing()*static_cast<float>(classes.size()));
  float width = 150.f;
  for (const auto& name : classes) width = std::max(width,CheckboxWidth(name.c_str()) + 24.f);
  width = std::min(width,std::max(1.f,ImGui::GetMainViewport()->WorkSize.x - 32.f));
  if (ImGui::BeginChild("##ImageClassList",{width,height},0,ImGuiWindowFlags_HorizontalScrollbar)) {
    for (const auto& name : classes) {
      bool shown = state.hidden_image_label_classes.count(name) == 0;
      if (ImGui::Checkbox(name.c_str(),&shown)) {
        if (shown) state.hidden_image_label_classes.erase(name);
        else state.hidden_image_label_classes.insert(name);
      }
    }
  }
  ImGui::EndChild();
  ImGui::EndPopup();
}

void DrawImageLabelBoxes(CameraLidarPreview& state, const CameraImageLabelView& view,
                         ImDrawList& draw, ImVec2 origin,float scale)
{
  const auto mouse = ImGui::GetMousePos();
  const bool inspect = ImGui::IsItemHovered();
  double smallest = std::numeric_limits<double>::infinity();
  const CameraImageLabel* hovered = nullptr;
  const auto color = view.approved ? IM_COL32(99,235,168,245) : IM_COL32(78,221,246,245);
  for (const auto& label : view.boxes) {
    if (!ShowsImageLabel(state,label)) continue;
    const auto& box = label.box;
    const ImVec2 first{origin.x + float(box[0])*scale,origin.y + float(box[1])*scale};
    const ImVec2 last{origin.x + float(box[2])*scale,origin.y + float(box[3])*scale};
    const bool followed = label.id == state.followed_image_label;
    draw.AddRect(first,last,followed ? IM_COL32(245,248,253,255) : color,0.f,0,followed ? 2.5f : 1.5f);
    if (inspect && mouse.x >= first.x && mouse.x <= last.x && mouse.y >= first.y && mouse.y <= last.y) {
      const double area = (box[2] - box[0]) * (box[3] - box[1]);
      if (area < smallest) {
        smallest = area;
        hovered = &label;
      }
    }
  }
  if (!hovered) return;
  if (ImGui::IsMouseReleased(ImGuiMouseButton_Right)) {
    state.playback.reset();
    state.picked_image_label = *hovered;
    ImGui::OpenPopup("##ImageLabelActions");
  }
  if (ImGui::BeginTooltip()) {
    ImGui::TextUnformatted(hovered->class_name.c_str());
    ImGui::Text("Object ID %s",hovered->id.c_str());
    ImGui::TextDisabled("Right-click for object actions");
    ImGui::EndTooltip();
  }
}

void FocusImageLabel(CameraLidarPreview& state,const CameraImageLabel& label,ImVec2 area,ImVec2 source_size)
{
  const auto& box = label.box;
  const std::array<float,4> bounds{float(box[0]/source_size.x),float(box[1]/source_size.y),
                                  float(box[2]/source_size.x),float(box[3]/source_size.y)};
  state.image_view.Focus(state.texture,area,bounds,source_size);
}

void DrawImageLabelActions(CameraLidarPreview& state,ImVec2 area,ImVec2 source_size)
{
  if (!ImGui::BeginPopup("##ImageLabelActions")) return;
  const auto& label = state.picked_image_label;
  if (label && ImGui::MenuItem("Zoom to box")) {
    state.followed_image_label.clear();
    FocusImageLabel(state,*label,area,source_size);
  }
  const bool following = label && state.followed_image_label == label->id;
  if (label && ImGui::MenuItem("Follow object",nullptr,following)) {
    state.followed_image_label = following ? std::string{} : label->id;
    state.refocus_image_label = !following;
  }
  std::vector<std::size_t> other_views;
  if (label && state.image_labels) {
    for (std::size_t index = 0; index < state.frame.cameras.size(); ++index) {
      if (index == state.camera) continue;
      const auto& camera = state.frame.cameras[index];
      const auto found = state.image_labels->views.find({state.frame.scene,state.frame.token,camera.channel});
      if (found != state.image_labels->views.end() &&
          std::any_of(found->second.boxes.begin(),found->second.boxes.end(),
                      [&](const auto& box) { return box.id == label->id; })) {
        other_views.push_back(index);
      }
    }
  }
  if (!other_views.empty() && ImGui::BeginMenu("Follow in camera")) {
    for (const auto index : other_views) {
      if (ImGui::MenuItem(state.frame.cameras[index].channel.c_str())) {
        state.followed_image_label = label->id;
        state.selected_box_camera = BoxCameraSelection{index,{}};
      }
    }
    ImGui::EndMenu();
  }
  if (label && ImGui::MenuItem("Review source 3D box…",nullptr,false,!report_job.Active())) {
    try {
      const auto root = LocalSessionLabels(*state.session);
      if (root.empty()) throw std::runtime_error("The original 3D labels are unavailable for this capture.");
      const auto& camera = state.frame.cameras[state.camera].channel;
      OpenProjectedLabelReview(state.session,state.frame_index,root,camera,label->id,
        [session=state.session, use_in_3d=state.use_in_3d, labels=state.image_labels, hidden_classes=state.hidden_image_label_classes,
         points=state.show_points, view=state.image_view, camera, scene=state.frame.scene,
         followed=state.followed_image_label](std::size_t frame, std::string_view selected_camera) {
          OpenCameraLidarPreview(session,frame,selected_camera,use_in_3d);
          preview->show_points = points;
          preview->show_boxes = false;
          preview->show_road = false;
          preview->show_image_labels = !preview->image_labels_file.empty();
          preview->image_labels = labels;
          preview->hidden_image_label_classes = hidden_classes;
          if (selected_camera == camera) preview->image_view = view;
          if (preview->frame.scene == scene) preview->followed_image_label = followed;
          preview->refocus_image_label = !preview->followed_image_label.empty();
        });
      state.opening_review = true;
    } catch (const std::exception& error) { state.results_error = error.what(); }
  }
  ImGui::EndPopup();
}

void DrawImage(CameraLidarPreview& state, const std::filesystem::path& crop_root)
{
  if (!state.texture.handle) return;
  const auto* road = state.show_road && state.road_frame ? &*state.road_frame : nullptr;
  if (road) DrawRoadLegend(*road);
  const auto& camera = state.frame.cameras[state.camera];
  const auto* mount = state.mount_only_points ? MountCalibration(state.frame,camera) : nullptr;
  if (state.show_points && !state.points_ready && state.scan) {
    state.points_ready = true;
    try {
      auto transform = mount ? *mount : camera.geometry->camera_from_lidar;
      if (!mount && state.show_yaw_points && state.yaw_fault &&
          state.yaw_fault->Affects(state.frame_index,camera.channel)) {
        transform = state.yaw_fault->Transform(transform);
        if (!state.yaw_shift)
          state.yaw_shift = MeasurePointProjectionShift(*state.scan,*camera.geometry,transform);
      }
      state.points = ProjectCameraPoints(*state.scan,*camera.geometry,transform);
    }
    catch (const std::exception& error) {
      state.playback.reset();
      state.error = error.what();
    }
  }
  const auto [width, height] = camera.geometry->image_size;
  const ImVec2 source_size{float(width),float(height)};
  const CameraImageLabelView* image_labels = nullptr;
  const CameraImageLabel* followed = nullptr;
  if (state.show_image_labels) {
    if (!state.image_labels_error.empty()) {
      ImGui::TextWrapped("%s",state.image_labels_error.c_str());
    } else if (state.image_labels) {
      const auto found = state.image_labels->views.find({state.frame.scene,state.frame.token,camera.channel});
      if (found != state.image_labels->views.end()) image_labels = &found->second;
      const auto* count_label = image_labels && image_labels->approved ? "Approved 2D labels" : "Projected 2D labels";
      const auto total = image_labels ? image_labels->boxes.size() : std::size_t{0};
      if (image_labels && !state.hidden_image_label_classes.empty()) {
        const auto visible = std::count_if(image_labels->boxes.begin(),image_labels->boxes.end(),
                                           [&](const auto& box) { return ShowsImageLabel(state,box); });
        ImGui::TextDisabled("%s  %zu / %zu",count_label,static_cast<std::size_t>(visible),total);
      } else ImGui::TextDisabled("%s  %zu",count_label,total);
      DrawImageLabelFilter(state);
    } else {
      ImGui::TextDisabled("Loading projected 2D labels…");
    }
    if (image_labels && !state.followed_image_label.empty()) {
      const auto object = std::find_if(image_labels->boxes.begin(),image_labels->boxes.end(),[&](const auto& row) {
        return row.id == state.followed_image_label;
      });
      if (object != image_labels->boxes.end()) followed = &*object;
    }
    if (!state.followed_image_label.empty()) {
      std::string status = "Object missing from this view";
      if (followed) {
        status = ShowsImageLabel(state,*followed) ? "Following " + followed->class_name : "Object hidden by class filter";
      }
      SameLineIfWidthFits(ImGui::CalcTextSize(status.c_str()).x);
      ImGui::TextDisabled("%s",status.c_str());
    }
  }
  double first{}, span = 1.;
  if (state.show_points && !state.points.empty()) {
    const auto [near, far] = std::minmax_element(state.points.begin(), state.points.end(),
      [](const auto& a, const auto& b) { return a.range < b.range; });
    first = near->range;
    span = std::max(.001, far->range - first);
    ImGui::TextWrapped("%sLiDAR range %.1f to %.1f m, amber to cyan", mount ? "Mount only  |  " : "", first, far->range);
  } else if (state.show_points && state.error.empty()) {
    ImGui::TextWrapped("%sNo LiDAR returns project into this camera image.",mount ? "Mount only  |  " : "");
  }

  const auto available = ImGui::GetContentRegionAvail();
  const float fit = std::min(available.x / width, available.y / height);
  if (fit <= 0.f) return;
  const ImVec2 size{width * fit, height * fit};
  if (followed && ShowsImageLabel(state,*followed) && std::exchange(state.refocus_image_label,false)) {
    FocusImageLabel(state,*followed,size,source_size);
  }
  ImGui::SetCursorPosX(ImGui::GetCursorPosX() + (available.x - size.x) * .5f);
  const auto view = state.image_view.Draw(state.texture,size,ImGuiButtonFlags_MouseButtonLeft,source_size);
  if (!view) return;
  RequestCameraDetail(state,camera);
  if (!state.show_points && !state.show_boxes && !image_labels && !road) return;

  const auto [origin,scale] = *view;
  const auto clip_min = ImGui::GetItemRectMin(), clip_max = ImGui::GetItemRectMax();
  const float radius = std::clamp(size.x / 700.f, 1.f, 2.f);
  auto* draw = ImGui::GetWindowDrawList();
  draw->PushClipRect(clip_min,clip_max,true);
  if (road) DrawRoadSegments(*road, *draw, origin, scale);
  if (state.show_points) {
    for (const auto& p : state.points) {
      const double t = (p.range - first) / span;
      const float x = origin.x + p.x * scale, y = origin.y + p.y * scale;
      if (x + radius < clip_min.x || x - radius > clip_max.x || y + radius < clip_min.y || y - radius > clip_max.y) continue;
      const auto color = IM_COL32(255 - int(t * 145), 173 + int(t * 42), 54 + int(t * 197), 235);
      draw->AddRectFilled({x - radius, y - radius}, {x + radius, y + radius}, color);
    }
  }
  if (state.show_boxes) {
    DrawBoxes(state,*draw,origin,scale,state.issue ? 2.5f : 1.5f);
    if (state.show_names && ((state.results && state.results->fusion) || !state.failure_baseline.empty()) && !state.issue)
      DrawBoxNames(state.boxes, *draw, origin, scale);
  }
  if (image_labels) DrawImageLabelBoxes(state,*image_labels,*draw,origin,scale);
  draw->PopClipRect();
  DrawBoxActions(state,crop_root,size,source_size);
  DrawImageLabelActions(state,size,source_size);
}

void DrawCameraContent(CameraLidarPreview& state, const std::filesystem::path& crop_root)
{
  if (state.load_camera || (state.camera_request && !state.texture.handle)) {
    ImGui::TextDisabled("Loading camera frame…");
    return;
  }
  if (!state.show_ego_path) {
    DrawImage(state,crop_root);
    return;
  }
  if (!state.ego_path) state.ego_path = SampleEgoHistory(*state.session,state.frame_index);
  const auto area = ImGui::GetContentRegionAvail();
  const auto spacing = ImGui::GetStyle().ItemSpacing;
  const bool beside = area.x >= 640.f;
  const float plot_width = std::min(area.x,270.f);
  const float plot_height = std::min(250.f,area.y*(beside ? .82f : .53f));
  const float camera_height = beside ? area.y : area.y-plot_height-2.f*ImGui::GetTextLineHeightWithSpacing()-spacing.y;
  if (camera_height > 88.f) {
    const float camera_width = beside ? area.x-plot_width-spacing.x : area.x;
    if (ImGui::BeginChild("##Camera beside recorded path",{camera_width,camera_height},ImGuiChildFlags_None,
                          ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse)) DrawImage(state,crop_root);
    ImGui::EndChild();
    if (beside) ImGui::SameLine();
  }
  ImGui::BeginGroup();
  if (HasCaptureEgoPose(state.frame)) DrawRecordedEgoPath(*state.ego_path,plot_width,plot_height);
  else DrawRecordedEgoPath(*state.ego_path,plot_width,plot_height,"LiDAR +X","LiDAR +Y");
  ImGui::EndGroup();
}

void DrawYawOverlay(CameraLidarPreview& state, const SessionCamera& camera)
{
  if (!state.yaw_fault || !state.show_points || !state.texture.handle) return;
  const auto& yaw = *state.yaw_fault;
  if (!yaw.Affects(state.frame_index,camera.channel)) {
    constexpr char inactive[] = "No yaw fault in this view";
    SameLineIfFits(inactive);
    ImGui::TextDisabled("%s",inactive);
    ImGui::SetItemTooltip("Injected on %s, frames %zu–%zu.",yaw.channel.c_str(),yaw.first,yaw.first + yaw.length - 1);
    return;
  }
  char label[64];
  std::snprintf(label,sizeof(label),"Simulate yaw %+.2f°",yaw.yaw_deg);
  SameLineIfWidthFits(CheckboxWidth(label));
  if (ImGui::Checkbox(label,&state.show_yaw_points)) {
    state.playback.reset();
    state.mount_only_points = false;
    state.points.clear();
    state.points_ready = false;
  }
  ImGui::SetItemTooltip("Only the point projection changes. Images, boxes and saved calibration stay fixed.");
  if (yaw.excluded) {
    constexpr char excluded[] = "Camera excluded from B";
    SameLineIfFits(excluded);
    ImGui::TextDisabled("%s",excluded);
  }
  if (state.show_yaw_points && state.yaw_shift && state.yaw_shift->common_returns) {
    char shift[64];
    std::snprintf(shift,sizeof(shift),"Yaw shift P95  %.1f px",state.yaw_shift->p95_px);
    SameLineIfFits(shift);
    ImGui::TextUnformatted(shift);
    ImGui::SetItemTooltip("%zu returns visible in both projections at least 1 m deep. Source-image pixels.",
                          state.yaw_shift->common_returns);
  }
}

void DrawPointAlignment(CameraLidarPreview& state, const SessionCamera& camera)
{
  const auto* mount = MountCalibration(state.frame,camera);
  if (!state.show_points || !state.texture.handle || !mount) return;
  constexpr char label[] = "Point alignment";
  SameLineIfFits(label);
  if (ImGui::SmallButton(label)) {
    state.playback.reset();
    ImGui::OpenPopup("##PointAlignment");
  }
  ImGui::SetItemTooltip("Compare the point overlay with and without ego motion between the two captures.");
  if (ImGui::BeginPopup("##PointAlignment")) {
    const auto select = [&](const char* title, bool mount_only) {
      if (ImGui::MenuItem(title,nullptr,!state.show_yaw_points && state.mount_only_points == mount_only)) {
        state.mount_only_points = mount_only;
        state.show_yaw_points = false;
        state.points.clear();
        state.points_ready = false;
      }
    };
    select("Ego motion compensated",false);
    select("Mount calibration only",true);
    if (!state.point_shift && state.scan) {
      try { state.point_shift = MeasurePointProjectionShift(*state.scan,*camera.geometry,*mount); }
      catch (const std::exception&) { state.point_shift.emplace(); }
    }
    if (state.point_shift && state.point_shift->common_returns) {
      ImGui::Separator();
      ImGui::Text("Point shift P95  %.1f px",state.point_shift->p95_px);
      ImGui::SetItemTooltip("%zu returns in both projections, at least 1 m deep. Distance in source-image pixels.",
                            state.point_shift->common_returns);
    }
    ImGui::EndPopup();
  }
}

void DrawCameraCocoExport(CameraLidarPreview& state)
{
  if (!state.show_image_labels || !state.image_labels || state.image_labels->views.empty()) return;
  constexpr char label[] = "Export COCO";
  SameLineIfFits(label);
  ImGui::BeginDisabled(pending_coco_export.has_value());
  if (ImGui::SmallButton(label)) {
    try {
      state.results_error.clear();
      pending_coco_export.emplace(PendingCocoExport{state.session,
        std::async(std::launch::async,[session=state.session,labels=state.image_labels] {
          return ExportCameraCoco(*session,labels->views);
        })});
    } catch (const std::exception& error) { state.results_error = error.what(); }
  }
  ImGui::EndDisabled();
  ImGui::SetItemTooltip("Save a COCO bounding-box JSON beside the recording. Reviewed bundles use approved labels.");
  if (!state.saved_coco.empty()) {
    SameLineIfFits("Copy COCO path");
    if (ImGui::SmallButton("Copy COCO path")) ImGui::SetClipboardText(state.saved_coco.u8string().c_str());
  }
}

void DrawCameraFrameExport(CameraLidarPreview& state, const std::filesystem::path& reports_root)
{
  if (reports_root.empty() || !state.texture.handle || !state.scan || state.scan->empty()) return;
  const auto& frames = state.session->frames;
  const auto same_scene = [&](std::size_t index) {
    return frames[index].scene == state.frame.scene && frames[index].dataset == state.frame.dataset;
  };
  const auto start = [&](bool all_cameras, const SessionFrame& first, const std::string& last = {}) {
    try {
      const bool has_comparison = last.empty() ? state.results.has_value() : bool(state.report);
      const auto comparison = has_comparison ? state.results_file : std::filesystem::path{};
      report_job.StartCameraFrameExport(state.session->manifest,reports_root,first.scene,first.token,
        state.frame.cameras[state.camera].channel,comparison,all_cameras,last);
      state.exporting_frame = true;
      state.results_error.clear();
      return true;
    } catch (const std::exception& error) {
      state.results_error = error.what();
      return false;
    }
  };
  const auto index = state.frame_index;
  const bool multiple_frames = (index > 0 && same_scene(index - 1)) ||
                               (index + 1 < frames.size() && same_scene(index + 1));
  constexpr char label[] = "Export frame";
  SameLineIfFits(label);
  ImGui::BeginDisabled(report_job.Active() || results_picker.Active());
  if (ImGui::SmallButton(label)) {
    state.playback.reset();
    if (state.frame.cameras.size() > 1 || multiple_frames) ImGui::OpenPopup("##FrameExport");
    else start(false,state.frame);
  }
  ImGui::EndDisabled();
  ImGui::SetItemTooltip("Save source images, LiDAR scans, calibration and available 3D labels.");
  bool choose_range = false;
  if (ImGui::BeginPopup("##FrameExport")) {
    if (ImGui::MenuItem("Current camera")) start(false,state.frame);
    if (state.frame.cameras.size() > 1) {
      const auto all = "All " + std::to_string(state.frame.cameras.size()) + " cameras";
      if (ImGui::MenuItem(all.c_str())) start(true,state.frame);
    }
    choose_range = multiple_frames && ImGui::MenuItem("Frame range…");
    ImGui::EndPopup();
  }
  if (choose_range) {
    auto first = index, last = index;
    while (first > 0 && same_scene(first - 1)) --first;
    while (last + 1 < frames.size() && same_scene(last + 1)) ++last;
    state.export_range = {index + 1,index + std::min<std::size_t>(19,last - index) + 1,first + 1,last + 1,true};
    ImGui::OpenPopup("##ClipExport");
  }
  if (ImGui::BeginPopup("##ClipExport")) {
    auto& range = state.export_range;
    ImGui::Text("Available frames %llu to %llu",static_cast<unsigned long long>(range.first_available),
                static_cast<unsigned long long>(range.last_available));
    ImGui::SetNextItemWidth(100.f);
    ImGui::InputScalar("First frame",ImGuiDataType_U64,&range.first);
    ImGui::SetNextItemWidth(100.f);
    ImGui::InputScalar("Last frame",ImGuiDataType_U64,&range.last);
    if (ImGui::RadioButton("All available cameras",range.all_cameras)) range.all_cameras = true;
    if (ImGui::RadioButton("Current camera",!range.all_cameras)) range.all_cameras = false;
    const bool valid = range.first >= range.first_available && range.last <= range.last_available && range.first <= range.last;
    ImGui::BeginDisabled(!valid || report_job.Active());
    if (ImGui::Button("Export clip") && start(range.all_cameras,frames[range.first - 1],frames[range.last - 1].token)) {
      ImGui::CloseCurrentPopup();
    }
    ImGui::EndDisabled();
    ImGui::EndPopup();
  }
  if (!state.saved_frame.empty()) {
    constexpr char path_label[] = "Copy capture path";
    SameLineIfFits(path_label);
    if (ImGui::SmallButton(path_label)) ImGui::SetClipboardText(state.saved_frame.u8string().c_str());
  }
}
}

bool CanPreviewCameraLidar(const SessionFrame& frame, std::string_view camera_channel)
{
  if (!std::any_of(frame.cameras.begin(), frame.cameras.end(), [&](const auto& camera) {
        return (camera_channel.empty() || camera.channel == camera_channel) && AvailableCamera(camera);
      })) return false;
  try {
    MakeLidarFrame(frame);
    return true;
  } catch (const std::exception&) {
    return false;
  }
}

void OpenCameraLidarPreview(std::shared_ptr<const PreparedSession> session, std::size_t frame_index,
                            std::string_view preferred_camera,
                            std::function<void(std::size_t, std::string_view)> use_in_3d,
                            const std::filesystem::path& road_labels)
{
  if (!session) throw std::runtime_error("A prepared recording is needed for camera and LiDAR preview.");
  CameraLidarPreview next;
  next.session = std::move(session);
  next.use_in_3d = std::move(use_in_3d);
  next.preferred_camera.assign(preferred_camera);
  std::error_code status;
  const auto image_labels = next.session->manifest.parent_path() / "projected-labels.jsonl";
  const auto bundle = next.session->manifest.parent_path() / "bundle.json";
  if (std::filesystem::is_regular_file(image_labels,status)) {
    next.image_labels_file = image_labels;
  } else if (std::filesystem::is_regular_file(bundle,status) &&
             std::filesystem::is_regular_file(SessionLabelDirectory(next.session->frames.at(frame_index),
               next.session->manifest.parent_path() / "labels") / "cameras.json",status)) {
    next.image_labels_file = bundle;
  }
  if (next.session->frames.at(frame_index).dataset == "argoverse2" ||
      std::filesystem::is_regular_file(next.session->manifest.parent_path() / "bundle.json", status))
    next.bundled_labels = LocalSessionLabels(*next.session);
  SetFrame(next, frame_index);
  if (!preferred_camera.empty() && next.frame.cameras.at(next.camera).channel != preferred_camera)
    throw std::runtime_error("The selected camera image is no longer available for this frame.");
  if (preview) ReleaseCameraLidarPreviewImages();
  if (auto cached = std::exchange(cached_report, {}); cached && cached->session.lock() == next.session) {
    next.report = std::move(cached->report);
    next.results_file = std::move(cached->results_file);
    if (next.report) next.rescore_threshold = Argoverse2RescoreThreshold(*next.report,next.results_file.parent_path());
    next.single_submission = std::move(cached->single_submission);
    next.source = cached->source;
    next.road_reports = std::move(cached->road_reports);
    next.show_road = cached->show_road;
    if (next.show_road && !next.road_reports.empty()) {
      next.show_points = false;
      next.show_boxes = next.frame.dataset != "argoverse2" && !next.bundled_labels.empty() && !next.report;
    }
    ReadPreviewFrameResults(next);
  }
  const auto saved = next.session->manifest.parent_path();
  next.can_detect_av2 = std::filesystem::is_regular_file(saved / "import.json",status);
  const auto capture_comparison = saved / "frame-comparison.json";
  if (!next.report && road_labels.empty() && std::filesystem::is_regular_file(capture_comparison,status)) {
    try { LoadPreviewReport(next,capture_comparison,false); }
    catch (const std::exception& problem) { next.results_error = problem.what(); }
  }
  if (!next.report && road_labels.empty() && std::filesystem::is_regular_file(saved / "camera_matches.json", status)
      && std::filesystem::is_regular_file(saved / "report.json", status)) {
    try {
      LoadPreviewReport(next, saved / "report.json", false);
      if (next.results && next.results->fusion) {
        next.source = ComparisonSource::Fusion;
        next.show_missed = false;
      }
    } catch (const std::exception& problem) { next.results_error = problem.what(); }
  }
  if (!road_labels.empty()) LoadRoadReport(next, road_labels);
  else if (next.road_reports.empty()) {
    const auto bundle_report = next.session->manifest.parent_path() / BundledRoadReport;
    std::error_code error;
    if (std::filesystem::is_regular_file(bundle_report, error)) {
      try {
        LoadRoadReport(next, bundle_report);
      } catch (const std::exception& problem) {
        next.results_error = problem.what();
      }
    }
  }
  preview = std::move(next);
}

void OpenCameraLidarTimingReview(std::shared_ptr<const PreparedSession> session, std::size_t frame_index,
                                 std::string_view camera)
{
  if (!session || camera.empty() || !CanPreviewCameraLidar(session->frames.at(frame_index),camera)) {
    throw std::runtime_error("This capture needs its calibrated camera image and LiDAR scan.");
  }
  OpenCameraLidarPreview(std::move(session),frame_index,camera);
  if (preview->frame.cameras[preview->camera].channel != camera) {
    ReleaseCameraLidarPreviewImages();
    throw std::runtime_error("The requested camera image is unavailable.");
  }
  preview->show_points = true;
  preview->show_boxes = false;
  preview->show_road = false;
  preview->return_to_quality = true;
}

void OpenFailureCameraLidar(std::shared_ptr<const PreparedSession> session, std::size_t frame_index,
                           const std::filesystem::path& predictions, bool show_reference,
                           std::function<void()> edit_labels,
                           std::string_view preferred_camera, std::string_view notice, const std::filesystem::path& baseline,
                           std::string_view focus, std::optional<CameraYawFault> yaw_fault,
                           FailurePreviewFocus focus_layer, std::optional<LidarDropoutWindow> lidar_dropout,
                           bool compare_detections)
{
  if (!baseline.empty() || yaw_fault) {
    // A/B outputs belong to one scene. Navigation and frame numbers follow that scene.
    const auto& scene = session->frames.at(frame_index).scene;
    auto scoped = std::make_shared<PreparedSession>();
    scoped->manifest = session->manifest;
    const auto requested = frame_index;
    for (std::size_t index = 0; index < session->frames.size(); ++index) {
      const auto& capture = session->frames[index];
      if (capture.scene != scene) continue;
      if (index == requested) frame_index = scoped->frames.size();
      scoped->frames.push_back(capture);
    }
    session = std::move(scoped);
  }
  const auto reference = LocalSessionLabels(*session);
  const bool focus_baseline = focus_layer == FailurePreviewFocus::Baseline && !focus.empty() && !baseline.empty();
  const bool focus_reference = focus_layer == FailurePreviewFocus::Reference && !focus.empty();
  const auto& focus_root = focus_reference ? reference : focus_baseline ? baseline : predictions;
  if (!focus.empty() && !focus_root.empty()) {
    const auto& capture = session->frames.at(frame_index);
    const auto labels = LoadLabelReview(capture, focus_root, false);
    const auto found = std::find_if(labels.boxes.begin(), labels.boxes.end(),
                                    [&](const auto& box) { return box.id == focus; });
    if (found != labels.boxes.end()) {
      if (const auto* camera = ProjectedCamera(capture, *found, preferred_camera))
        preferred_camera = camera->channel;
    }
  }
  OpenCameraLidarPreview(std::move(session), frame_index, preferred_camera);
  preview->failure_predictions = predictions;
  preview->failure_baseline = baseline;
  preview->failure_focus_layer = focus_layer;
  preview->show_failure_baseline = focus_baseline || (compare_detections && !baseline.empty());
  preview->failure_reference = reference;
  preview->failure_review = true;
  preview->failure_compare_detections = compare_detections;
  preview->failure_notice = notice;
  preview->lidar_dropout = lidar_dropout;
  preview->yaw_fault = std::move(yaw_fault);
  preview->failure_focus = focus;
  preview->edit_failure_labels = std::move(edit_labels);
  preview->failure_frame_index = frame_index;
  preview->report.reset();
  preview->results.reset();
  preview->issue.reset();
  preview->show_road = preview->show_bev = false;
  preview->show_failure_predictions = !focus_baseline && (!baseline.empty() || !show_reference || reference.empty());
  preview->show_failure_reference = (focus_reference || ((focus.empty() || compare_detections) && show_reference)) &&
                                   !reference.empty();
  preview->show_points = focus.empty() || (focus_reference && predictions.empty());
  preview->show_image_labels = false;
  preview->show_boxes = true;
  preview->project_boxes = true;
}

void DrawCameraLidarPreview(const std::filesystem::path& reports_root)
{
  PollPreviewReport();
  PollImageLabels();
  PollCocoExport();
  if (!preview) {
    if (cached_report && cached_report->session.expired()) cached_report.reset();
    return;
  }
  auto& state = *preview;
  if (std::exchange(state.open, false)) OpenWorkspacePage(Title);
  const bool fusion_view = state.results && state.results->fusion;
  if (!BeginWorkspacePage(Title)) return;
  if (!state.failure_notice.empty()) {
    std::string notice = state.failure_notice;
    if (!state.failure_focus.empty()) {
      const bool baseline = state.failure_focus_layer == FailurePreviewFocus::Baseline;
      const bool reference = state.failure_focus_layer == FailurePreviewFocus::Reference;
      if (reference) notice += "    Selected reference object";
      else {
        notice += baseline ? "    Selected A " : "    Selected B ";
        notice += state.failure_compare_detections ? "detection " : "track ";
        notice += state.failure_focus;
      }
      if (!(reference ? state.show_failure_reference : baseline ? state.show_failure_baseline : state.show_failure_predictions))
        notice += " (layer hidden)";
      else if (std::none_of(state.boxes.begin(), state.boxes.end(), [](const auto& box) { return box.focused; }))
        notice += " (outside this view or missing)";
    }
    ImGui::TextWrapped("%s", notice.c_str());
  }

  if (auto selected = std::exchange(state.selected_box_camera,{})) {
    state.preferred_camera = state.frame.cameras.at(selected->index).channel;
    SetCamera(state,selected->index);
    state.highlighted_box = std::move(selected->box_id);
  }
  AdvanceCameraPlayback(state);
  DrawFrameNavigation(state);
  if (state.lidar_dropout) {
    const auto& window = *state.lidar_dropout;
    const auto frame = state.frame_index + 1;
    if (frame < window.first_frame) {
      ImGui::TextDisabled("B: LiDAR active · Outage starts at frame %zu", window.first_frame);
    } else if (frame - window.first_frame < window.frame_count) {
      ImGui::TextColored({1.f, .76f, .35f, 1.f}, "B: LiDAR missing · %zu of %zu frames · Recorded points are for reference",
                         frame - window.first_frame + 1, window.frame_count);
    } else {
      ImGui::TextDisabled("B: LiDAR restored at frame %zu", window.first_frame + window.frame_count);
    }
  }
  if (state.frame.cameras.size() > 1) {
    ImGui::SetNextItemWidth(std::clamp(ImGui::GetContentRegionAvail().x, 1.f, 210.f));
    if (ImGui::BeginCombo("##CameraLidarChannel", state.frame.cameras[state.camera].channel.c_str())) {
      for (std::size_t i = 0; i < state.frame.cameras.size(); ++i) {
        ImGui::PushID(static_cast<int>(i));
        if (ImGui::Selectable(state.frame.cameras[i].channel.c_str(), state.camera == i)) {
          state.preferred_camera = state.frame.cameras[i].channel;
          SetCamera(state, i);
        }
        ImGui::PopID();
      }
      ImGui::EndCombo();
    }
  } else {
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted(state.frame.cameras.front().channel.c_str());
  }
  if (state.frame.cameras[state.camera].channel != state.preferred_camera && ImGui::IsItemHovered()) {
    ImGui::SetTooltip(state.issue ? "Preferred camera %s" : "%s is unavailable for this frame.",
                      state.preferred_camera.c_str());
  }
  DrawPreviewLayers(state);
  StartImageLabels(state);
  if ((fusion_view || !state.failure_baseline.empty()) && state.show_boxes && !state.issue) {
    SameLineIfWidthFits(CheckboxWidth("Labels"));
    ImGui::Checkbox("Labels", &state.show_names);
    ImGui::SetItemTooltip("Object type and distance from the LiDAR to the 3D box center.");
  }
  const bool has_pose = state.frame.timestamp_ns && !state.frame.timestamp_domain.empty() &&
                        (state.frame.world_from_lidar || HasCaptureEgoPose(state.frame));
  if ((state.show_ego_path || has_pose) && !state.show_bev && !state.show_summary) {
    constexpr auto path_label = "Ego history";
    SameLineIfWidthFits(CheckboxWidth(path_label));
    ImGui::Checkbox(path_label,&state.show_ego_path);
    ImGui::SetItemTooltip("Show recorded positions through this frame in vehicle or LiDAR coordinates.");
  }
  bool use_in_3d = false;
  if (state.use_in_3d) {
    constexpr char use_label[] = "Use in 3D";
    SameLineIfFits(use_label);
    ImGui::BeginDisabled(report_job.Active() || results_picker.Active() || state.load_camera || state.camera_request.has_value());
    use_in_3d = ImGui::Button(use_label);
    ImGui::EndDisabled();
    ImGui::SetItemTooltip("Show this recording frame and camera in the 3D workspace.");
  }
  if (state.edit_failure_labels && state.frame_index == state.failure_frame_index) {
    SameLineIfFits("Edit 3D labels…");
    if (ImGui::Button("Edit 3D labels…")) {
      try {
        state.edit_failure_labels();
        EndWorkspacePage();
        return;
      } catch (const std::exception& problem) { state.transition_error = problem.what(); }
    }
  }
  bool close = false;
  if (!state.failure_review) {
    const auto* close_label = state.return_to_quality ? "Back to quality" : "Close";
    SameLineIfFits(close_label);
    ImGui::BeginDisabled(report_job.Active());
    close = ImGui::Button(close_label);
    ImGui::EndDisabled();
  }
  if (close || (use_in_3d && UsePreviewIn3D(state))) {
    CloseWorkspacePage();
    EndWorkspacePage();
    if (close && state.return_to_quality) ResumeSessionQuality();
    return;
  }
  if (!state.transition_error.empty()) ImGui::TextWrapped("%s", state.transition_error.c_str());

  if (std::exchange(state.load_camera, false)) RequestCamera(state);
  FinishCamera(state);
  if (const auto* summary = state.failure_review ? nullptr : DrawComparison(state, reports_root)) {
    DrawReportSummary(state, *summary);
    EndWorkspacePage();
    return;
  }
  if (state.show_bev && state.road_frame) {
    DrawRoadMask(state);
    if (!state.road_error.empty()) ImGui::TextWrapped("%s", state.road_error.c_str());
    EndWorkspacePage();
    return;
  }
  if (!state.road_error.empty()) ImGui::TextWrapped("%s", state.road_error.c_str());
  if (std::exchange(state.project_boxes, false)) RefreshBoxes(state);
  if (!state.boxes_error.empty()) ImGui::TextWrapped("%s", state.boxes_error.c_str());
  if (state.issue && state.show_boxes) {
    ImGui::TextWrapped("%zu of %zu matching boxes in this camera", state.boxes.size(), state.issue->boxes.size());
  }
  const auto& camera = state.frame.cameras[state.camera];
  if (camera.timestamp_ns && state.frame.timestamp_ns && !camera.timestamp_domain.empty() &&
      camera.timestamp_domain == state.frame.timestamp_domain) {
    const auto delta_ms = (static_cast<long double>(*camera.timestamp_ns) - *state.frame.timestamp_ns) / 1.e6L;
    ImGui::TextWrapped("Camera - LiDAR time %+.1f ms", static_cast<double>(delta_ms));
  }
  DrawPointAlignment(state,camera);
  DrawYawOverlay(state,camera);
  DrawCameraFrameExport(state,reports_root);
  DrawCameraCocoExport(state);
  if (state.show_image_labels && !state.followed_image_label.empty()) {
    SameLineIfFits("Stop following");
    if (ImGui::SmallButton("Stop following")) state.followed_image_label.clear();
  }
  if (state.image_view.IsZoomed()) {
    SameLineIfFits("Reset zoom");
    if (ImGui::SmallButton("Reset zoom")) state.image_view.Reset();
  }
  if (!state.error.empty() && state.error != state.transition_error) ImGui::TextWrapped("%s", state.error.c_str());
  if (!state.saved_crop.empty()) {
    SameLineIfFits("Copy saved crop path");
    if (ImGui::SmallButton("Copy saved crop path")) ImGui::SetClipboardText(state.saved_crop.u8string().c_str());
    ImGui::SetItemTooltip("Saved points.pcd and object.json.");
  }
  if (!state.crop_error.empty()) ImGui::TextWrapped("%s",state.crop_error.c_str());
  const auto crop_root = reports_root.empty() ? std::filesystem::path{} : reports_root.parent_path() / "object-crops";
  DrawCameraContent(state,crop_root);
  if (state.opening_review) CloseWorkspacePage();
  EndWorkspacePage();
}

void ReleaseCameraLidarPreviewImages()
{
  results_picker.Cancel();
  report_job.Cancel();
  if (preview && preview->camera_request) PreviewLoader().Cancel();
  if (preview && (preview->report || !preview->road_reports.empty())) {
    cached_report = CachedPreviewReport{preview->session, std::move(preview->report), std::move(preview->results_file),
                                        std::move(preview->single_submission), preview->source,
                                        std::move(preview->road_reports), preview->show_road};
  }
  preview.reset();
}
}
