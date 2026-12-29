#include "driving_sensor_view.hpp"
#include "driving_road_review.hpp"
#include "driving_live_lidar.hpp"
#include "driving_pane_divider.hpp"

#include "perception/driving_ground.hpp"
#include "perception/lidar_session.hpp"
#include "perception/runtime_paths.hpp"
#include "perception/workspace.hpp"
#include "pinhole_camera.hpp"
#include "session_labels.hpp"
#include "session_detector_models.hpp"
#include "review_camera_selection.hpp"

#include <Eigen/Geometry>
#include <imgui.h>
#include <lidar_viewer/config.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <numeric>
#include <utility>

namespace perception {
namespace {
constexpr ImU32 Fused = IM_COL32(76, 237, 203, 255);
constexpr ImU32 Lidar = IM_COL32(255, 183, 88, 255);
constexpr ImU32 Predicted = IM_COL32(151, 167, 189, 255);
constexpr ImU32 Filtered = IM_COL32(252, 146, 144, 255);
constexpr ImU32 Selected = IM_COL32(130, 192, 255, 255);
constexpr ImU32 Frustum = IM_COL32(194, 161, 255, 255);
constexpr ImU32 Reference = IM_COL32(245, 248, 252, 150);
constexpr ImU32 CaseReference = IM_COL32(255, 201, 89, 255);
constexpr ImU32 DetailColor = IM_COL32(255, 187, 91, 255);
constexpr ImU32 Comparison = IM_COL32(250, 111, 201, 245);

constexpr ImU32 Paint = IM_COL32(83, 192, 255, 225);
constexpr ImU32 PaintHit = IM_COL32(222, 250, 255, 255);

struct CameraGalleryRow {
  std::size_t first, count;
  float height, width;
};

std::vector<CameraGalleryRow> ArrangeCameraGallery(const std::vector<float>& aspects, std::size_t begin, ImVec2 space,
                                                  const ImVec2& spacing, float caption)
{
  const auto images = aspects.size() - begin;
  std::vector<CameraGalleryRow> best;
  float best_area = -1.f;
  for (std::size_t columns = std::min<std::size_t>(4, images); columns > 0; --columns) {
    const auto rows = (images + columns - 1) / columns;
    const auto base = images / rows, extra = images % rows;
    std::vector<CameraGalleryRow> candidate;
    float total_height = 0.f, total_area = 0.f;
    std::size_t first = begin;
    for (std::size_t row = 0; row < rows; ++row) {
      const auto count = base + (row < extra ? 1 : 0);
      float aspect = 0.f;
      for (std::size_t i = first; i < first + count; ++i) aspect += aspects[i];
      const float width = space.x - (count - 1) * spacing.x;
      if (width < 2.f) break;
      const float height = width / aspect;
      candidate.push_back({first, count, height, width});
      first += count;
      total_height += height;
      total_area += width * height;
    }
    if (candidate.size() != rows) continue;
    const float available_height = std::max(72.f, space.y - rows * caption - (rows - 1) * spacing.y);
    const float scale = std::min(1.f, available_height / total_height);
    const float area = total_area * scale * scale;
    if (area <= best_area) continue;
    for (auto& row : candidate) {
      row.height *= scale;
      row.width = row.width * scale + (row.count - 1) * spacing.x;
    }
    best_area = area;
    best = std::move(candidate);
  }
  return best;
}

float GalleryImageArea(const std::vector<CameraGalleryRow>& rows, float gap)
{
  float area = 0.f;
  for (const auto& row : rows) area += row.height * (row.width - (row.count - 1) * gap);
  return area;
}

ImU32 RoadColor(const RoadObject& object)
{
  if (!object.Signal()) return IM_COL32(200, 168, 255, 255);
  if (object.state == "red") return IM_COL32(255, 108, 108, 255);
  if (object.state == "yellow") return IM_COL32(255, 216, 81, 255);
  if (object.state == "green") return IM_COL32(109, 245, 161, 255);
  return IM_COL32(217, 226, 235, 255);
}

void ComparisonEdge(ImDrawList& draw, ImVec2 start, ImVec2 end)
{
  const float dx = end.x - start.x, dy = end.y - start.y;
  const float length = std::hypot(dx, dy);
  if (!std::isfinite(length) || length < .5f) return;
  const int pieces = std::clamp(static_cast<int>(std::min(length, 420.f) / 7.f), 1, 60);
  for (int i = 0; i < pieces; ++i) {
    const float a = float(i) / float(pieces), b = (float(i) + .63f) / float(pieces);
    draw.AddLine({start.x + a * dx, start.y + a * dy}, {start.x + b * dx, start.y + b * dy}, Comparison, 1.7f);
  }
}

const char* EvidenceLabel(const DrivingObject& object)
{
  if (object.surface_review) return "Filtered";
  if (object.interpolated) return "Gap fill";
  if (object.backfilled) return "Restored";
  if (object.coasting) return "Predicted";
  if (object.vehicle_relink || object.vehicle_shape_relink) return "ID recovered";
  if (object.vehicle_surface) return "Range update";
  if (object.detail_link) return "Rejoined";
  if (object.detail_extension) return "Extended";
  if (object.pair_separation) return "Pair";
  if (object.detail_returns) return "Detail";
  if (object.previous_sweep) return "Two scans";
  if (object.sparse_probability) return "Sparse";
  if (object.mask_depth) return "Mask depth";
  return object.frustum ? "Frustum" : object.evidence.empty() ? "LiDAR" : "Fused";
}

void DrawMaskDepthEvidence(const DrivingMaskDepthEvidence& depth)
{
  if (depth.earlier_scans)
    ImGui::TextDisabled("LiDAR %zu current · %zu from %zu earlier scans", depth.current, depth.earlier, depth.earlier_scans);
  else ImGui::TextDisabled("LiDAR %zu current", depth.current);
  ImGui::SetItemTooltip("Current LiDAR rays: %zu hit the surface · %zu passed through the box.",
                        depth.surface_rays, depth.through_rays);
}

ImU32 EvidenceColor(const DrivingObject& object)
{
  if (object.surface_review) return Filtered;
  if (object.vehicle_relink) return Fused;
  return object.coasting ? Predicted : object.frustum ? Frustum : object.evidence.empty() ? Lidar : Fused;
}

const char* CameraName(const SessionCamera& camera)
{
  const std::string_view name = camera.channel;
  if (name == "CAM_FRONT" || name == "ring_front_center" || name == "image_02" || name == "front_center") return "Front";
  if (name == "CAM_FRONT_LEFT" || name == "ring_front_left" || name == "front_left") return "Front left";
  if (name == "CAM_FRONT_RIGHT" || name == "ring_front_right" || name == "front_right") return "Front right";
  if (name == "ring_side_left" || name == "side_left") return "Side left";
  if (name == "ring_side_right" || name == "side_right") return "Side right";
  if (name == "CAM_BACK" || name == "ring_rear_center" || name == "rear_center") return "Rear";
  if (name == "CAM_BACK_LEFT" || name == "ring_rear_left") return "Rear left";
  if (name == "CAM_BACK_RIGHT" || name == "ring_rear_right") return "Rear right";
  return camera.channel.c_str();
}

bool Readable(const SessionCamera& camera)
{
  std::error_code status;
  return camera.geometry && std::filesystem::is_regular_file(camera.image, status);
}

Eigen::Matrix4d EgoFromLidar(const SessionFrame& frame)
{
  using Matrix = Eigen::Matrix<double, 4, 4, Eigen::RowMajor>;
  if (!frame.world_from_ego || !frame.world_from_lidar) return Eigen::Matrix4d::Identity();
  return Eigen::Map<const Matrix>(frame.world_from_ego->data()).inverse() *
         Eigen::Map<const Matrix>(frame.world_from_lidar->data());
}

bool Within(ImVec2 p, ImVec2 low, ImVec2 high)
{
  return p.x >= low.x && p.x <= high.x && p.y >= low.y && p.y <= high.y;
}

const SessionCameraGeometry* SharedImageGeometry(const SessionCamera& camera, const SessionCamera* source)
{
  if (!source || !source->geometry || source->image != camera.image ||
      source->geometry->image_size != camera.geometry->image_size) return nullptr;
  return &*source->geometry;
}

std::array<double, 3> PositionContour(const std::array<double, 3>& covariance)
{
  const auto& [xx, xy, yy] = covariance;
  const double half_gap = std::hypot((xx - yy) * .5, xy);
  const double average = (xx + yy) * .5;
  constexpr double Gaussian95 = 5.991464547;
  return {std::sqrt(Gaussian95 * (average + half_gap)), std::sqrt(Gaussian95 * std::max(0., average - half_gap)),
          .5 * std::atan2(2. * xy, xx - yy)};
}

ImU32 RoadColor(RoadLayer layer)
{
  switch (layer) {
    case RoadLayer::LaneDivider: return IM_COL32(140, 174, 198, 150);
    case RoadLayer::RoadDivider: return IM_COL32(246, 209, 116, 200);
    case RoadLayer::Crossing: return IM_COL32(82, 210, 187, 210);
    case RoadLayer::DrivableBoundary: return IM_COL32(108, 144, 236, 190);
  }
  return IM_COL32_WHITE;
}
}

const SessionCamera* DrivingSensorView::FindCamera(const SessionFrame& frame) const
{
  auto camera = std::find_if(frame.cameras.begin(), frame.cameras.end(), [&](const auto& item) {
    return item.channel == preferred_ && HasDrivingCameraImage(item);
  });
  if (camera == frame.cameras.end()) camera = std::find_if(frame.cameras.begin(), frame.cameras.end(), [](const auto& item) {
    return std::string_view(CameraName(item)) == "Front" && Readable(item);
  });
  if (camera == frame.cameras.end()) camera = std::find_if(frame.cameras.begin(), frame.cameras.end(), Readable);
  if (camera == frame.cameras.end()) camera = std::find_if(frame.cameras.begin(), frame.cameras.end(), HasDrivingCameraImage);
  return camera == frame.cameras.end() ? nullptr : &*camera;
}

std::uint64_t DrivingSensorView::RequestFrame(CameraFrameLoader& loader, const SessionFrame& frame,
                                             const SessionCamera* camera, const PreviewScan& scan) const
{
  std::optional<FrameHandle> lidar;
  CameraFrameExtras extras;
  if (!scan && HasDrivingScan(frame)) {
    if (frame.capture) extras.capture = frame;
    else {
      try { lidar = MakeLidarFrame(frame); }
      catch (const std::exception&) { if (!camera) throw; }
    }
  }
  const auto geometry = camera ? camera->geometry : std::nullopt;
  const auto overlay = mount_only_ && camera && MountCalibration(frame, *camera) ? CameraPointOverlay::MountOnly
                                                                                 : CameraPointOverlay::CaptureAligned;
  const auto resolution = follow_id_.empty() && !detail_index_ ? CameraImageResolution::Playback : CameraImageResolution::Detail;
  extras.gallery = GalleryVisible();
  extras.color_scan = CameraColorsVisible();
  if (extras.gallery || extras.color_scan) {
    extras.cameras = frame.cameras;
    for (auto& view : extras.cameras) if (!HasDrivingCameraImage(view)) view.image.clear();
  }
  return loader.Request(camera ? camera->image : std::filesystem::path{}, geometry ? geometry->image_size : std::array<int, 2>{},
                        lidar, scan, resolution, image_points_ ? geometry : std::nullopt, overlay, std::move(extras));
}

void DrivingSensorView::Prefetch(const SessionFrame& frame)
{
  const bool detail = !follow_id_.empty();
  const bool camera_rgb = CameraColorsVisible();
  const bool gallery = GalleryVisible();
  if (prefetch_ && prefetch_->frame == &frame && prefetch_->points == image_points_ &&
      prefetch_->mount == mount_only_ && prefetch_->detail == detail && prefetch_->gallery == gallery &&
      prefetch_->camera_rgb == camera_rgb)
    return;
  const auto* camera = FindCamera(frame);
  if (prefetch_loader_) prefetch_loader_->Cancel();
  prefetch_ = PrefetchedFrame{&frame, camera, image_points_, mount_only_, detail, gallery, camera_rgb, {}};
  if (!camera && !HasDrivingScan(frame)) return;
  try {
    if (!prefetch_loader_) prefetch_loader_ = std::make_unique<CameraFrameLoader>();
    prefetch_->request = RequestFrame(*prefetch_loader_, frame, camera);
  } catch (const std::exception&) {
    // The foreground request reports decode errors if this frame is selected.
  }
}

void DrivingSensorView::Select(const SessionFrame& frame, std::string_view wanted)
{
  if (!wanted.empty()) {
    preferred_ = wanted;
    camera_gallery_ = false;
  }
  if (pedestrian_label_gap_ && (frame.scene != scene_ || frame.token != token_ ||
      (!wanted.empty() && wanted != pedestrian_label_gap_->camera))) FocusPedestrianLabelGap();
  if (!follow_id_.empty() && frame.scene != scene_) {
    follow_id_.clear();
    viewport_.Reset();
  }
  if (frame.scene != scene_ || frame.token != token_ || frame.scan != scan_path_) {
    if (detail_index_) viewport_.Reset();
    detail_index_.reset();
    scan_.reset();
    sample_.reset();
    sample_annotations_.reset();
    capture_imu_.reset();
    ShowPointLabels(false);
    calibration_sample_.reset();
  }
  scan_path_ = frame.scan;
  scene_ = frame.scene;
  token_ = frame.token;
  texture_ = {};
  gallery_texture_ = {};
  camera_tiles_.clear();
  cloud_view_.SetCameraColors({});
  projection_.clear();
  projection_shift_.reset();
  request_.reset();
  error_.clear();
  if (loader_) loader_->Cancel();
  const auto* camera = FindCamera(frame);
  auto prefetched = std::exchange(prefetch_, {});
  if (!camera) {
    camera_ = frame.cameras.size();
    shown_channel_.clear();
    error_ = "Camera unavailable for this frame";
  } else {
    if (shown_channel_ != camera->channel || image_path_ != camera->image) {
      viewport_.Reset();
      if (calibration_sample_) calibration_sample_->observed_pixel.reset();
    }
    image_path_ = camera->image;
    shown_channel_ = camera->channel;
    camera_ = static_cast<std::size_t>(camera - frame.cameras.data());
  }
  if (prefetched && prefetched->frame == &frame && prefetched->camera == camera && prefetched->request &&
      prefetched->points == image_points_ && prefetched->mount == mount_only_ &&
      prefetched->gallery == GalleryVisible() && prefetched->camera_rgb == CameraColorsVisible() &&
      (prefetched->detail || (follow_id_.empty() && !detail_index_))) {
    loader_.swap(prefetch_loader_);
    request_ = prefetched->request;
    Poll();
    return;
  }
  if (prefetch_loader_) prefetch_loader_->Cancel();
  try {
    if (!loader_) loader_ = std::make_unique<CameraFrameLoader>();
    if (camera || (!scan_ && HasDrivingScan(frame))) request_ = RequestFrame(*loader_, frame, camera, scan_);
  } catch (const std::exception& error) { error_ = error.what(); }
}

void DrivingSensorView::Reset()
{
  show_map_ = map_output_ = false;
  if (tool_tab_ == ToolTab::Map) tool_tab_ = ToolTab::Closed;
  ClearDetectionFocus();
  scene_view_.Reset();
  cloud_view_.Reset();
  imu_.Reset();
  live_frame_ = {};
  live_sequence_ = 0;
  live_connected_ = roi_tools_open_ = false;
  camera_tools_.Reset();
  camera_gallery_ = false;
  previous_frame_ = nullptr;
  if (loader_) loader_->Cancel();
  if (prefetch_loader_) prefetch_loader_->Cancel();
  prefetch_.reset();
  viewport_.Reset();
  request_.reset();
  texture_ = {};
  gallery_texture_ = {};
  camera_tiles_.clear();
  renderer_.reset();
  scan_.reset();
  sample_.reset();
  sample_annotations_.reset();
  capture_imu_.reset();
  ShowPointLabels(false);
  lidar_detector_.reset();
  lidar_options_.enabled = false;
  lidar_tracker_.reset();
  lidar_tracking_scene_.clear();
  lidar_setup_.reset();
  submitted_scan_.reset();
  raw_lidar_result_.reset();
  lidar_result_.reset();
  lidar_detection_error_.clear();
  lidar_selection_.clear();
  ground_scan_.reset();
  ground_.reset();
  leveled_scan_.reset();
  leveled_ground_.reset();
  projection_.clear();
  projection_shift_.reset();
  calibration_sample_.reset();
  saved_calibration_sample_.reset();
  scan_path_.clear();
  image_path_.clear();
  check_alignment_ = false;
  mount_only_ = false;
  road_pick_ = 0;
  follow_context_ = false;
  follow_id_.clear();
  detail_index_.reset();
  pedestrian_label_gap_.reset();
  pedestrian_proposal_.reset();
  zoom_to_pedestrian_gap_ = false;
  preferred_.clear();
  shown_channel_.clear();
  token_.clear();
  scene_.clear();
  error_.clear();
}

void DrivingSensorView::BeginLive()
{
  Reset();
  SetSensors(false, true);
  tool_tab_ = ToolTab::Live;
  live_frame_.dataset = "live_lidar";
  live_frame_.scene = "Live LiDAR";
  live_frame_.timestamp_domain = "live_sensor";
}

void DrivingSensorView::OpenLidarTools(const SessionFrame* frame)
{
  show_map_ = map_output_ = false;
  if (layout_ == CameraLayout && has_lidar_) {
    layout_ = SplitLayout;
    if (frame && CameraColorsVisible()) Select(*frame);
  }
  tool_tab_ = ToolTab::LiDAR;
}

void DrivingSensorView::OpenFusionTools(const SessionFrame& frame)
{
  cloud_view_.EndPointerTools();
  show_map_ = map_output_ = false;
  layout_ = SplitLayout;
  tool_tab_ = ToolTab::Camera;
  image_points_ = true;
  Select(frame);
}

void DrivingSensorView::OpenMapTools(const SessionFrame& frame)
{
  const bool show_gallery = GalleryVisible();
  const bool use_rgb = CameraColorsVisible();
  cloud_view_.EndPointerTools();
  layout_ = has_camera_ ? SplitLayout : LidarLayout;
  tool_tab_ = ToolTab::Map;
  show_map_ = true;
  if (show_gallery != GalleryVisible() || use_rgb != CameraColorsVisible()) Select(frame);
}

void DrivingSensorView::OpenLiveTools()
{
  cloud_view_.EndPointerTools();
  tool_tab_ = ToolTab::Live;
}

void DrivingSensorView::CloseSensorTools()
{
  cloud_view_.EndPointerTools();
  tool_tab_ = ToolTab::Closed;
}

void DrivingSensorView::DrawLive(DrivingLiveLidar& live, const std::filesystem::path& export_root)
{
  const bool connected = live.Connected();
  if (live_connected_ && !connected) BeginLive();
  live_connected_ = connected;
  Poll();
  if (!scan_ || PrepareLidarPlaybackFrame(live_frame_, live_sequence_, 0.)) {
    if (auto latest = live.TakeLatest()) {
      live_sequence_ = static_cast<std::size_t>(latest->sequence);
      live_frame_.timestamp_ns = latest->frame.receipt_timestamp_ns.value_or(
        latest->frame.timestamp_ns.value_or(0));
      imu_.UseFrame(latest->frame.imu);
      scan_ = std::make_shared<std::vector<KittiPoint>>(std::move(latest->frame.points));
    }
  }
  DrawSensorTools(live_frame_, live_sequence_, export_root, false, &live);
  if (ImGui::BeginChild("##LivePointCloud", {0.f, 0.f}, ImGuiChildFlags_Borders)) {
    if (scan_) {
      const auto ego = Eigen::Matrix4d::Identity();
      UpdateGroundEstimate(ego);
      DrawMap(live_frame_, live_sequence_, ego, nullptr, lidar_selection_, nullptr, nullptr, nullptr, ground_.value_or(0.));
    } else {
      ImGui::TextDisabled("%s", live.Connected() ? "Waiting for the first LiDAR scan" :
                                                   "Connect a sensor using Live on the left.");
    }
  }
  ImGui::EndChild();
}

void DrivingSensorView::Poll()
{
  cloud_view_.Poll();
  if (lidar_setup_ && lidar_detector_ && lidar_setup_->Progress().stage == lidar_viewer::DetectorSetupStage::Ready) {
    lidar_setup_.reset();
    lidar_detector_->Start(lidar_viewer::ProjectResourcePath("python"), lidar_options_.model, lidar_options_.cpu_threads);
  }
  if (map_load_.valid() && map_load_.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
    try {
      auto map = map_load_.get();
      if (loading_map_ == map_file_) road_map_ = std::move(map);
    } catch (const std::exception& error) {
      if (loading_map_ == map_file_) map_error_ = error.what();
    }
  }
  if ((show_road_map_ || IsScene3D()) && !map_file_.empty() && !road_map_ && map_error_.empty() && !map_load_.valid()) {
    loading_map_ = map_file_;
    map_load_ = std::async(std::launch::async, [file = loading_map_] { return ReadDrivingRoadMap(file); });
  }
  if (!request_) return;
  auto result = loader_->Poll(*request_);
  if (!result) return;
  request_.reset();
  if (result->scan != scan_) {
    sample_ = std::move(result->sample);
    sample_annotations_ = std::move(result->annotations);
    capture_imu_ = std::move(result->imu);
  }
  scan_ = std::move(result->scan);
  cloud_view_.SetCameraColors(std::move(result->colors));
  projection_ = std::move(result->projection);
  projection_shift_ = result->projection_shift;
  if (!shown_channel_.empty() || !result->error.empty()) error_ = std::move(result->error);
  camera_tiles_ = std::move(result->thumbnails);
  if (result->rgba.empty() && result->gallery.empty()) return;
  try {
    if (!renderer_) renderer_ = studio::render::CreateOpenGLRenderer();
    const auto& rgb = result->gallery.empty() ? result->rgba : result->gallery;
    auto& target = result->gallery.empty() ? texture_ : gallery_texture_;
    target = renderer_->UploadImage({rgb.datastart, rgb.dataend}, rgb.cols, rgb.rows);
  } catch (const std::exception& error) { error_ = error.what(); }
}

void DrivingSensorView::SetRoadMap(const std::filesystem::path& file)
{
  if (file == map_file_) return;
  map_file_ = file;
  road_map_.reset();
  map_error_.clear();
}

std::optional<DrivingAlignmentLandmark> DrivingSensorView::DrawCalibrationPreview(const SessionFrame& frame,
                                                                                const SessionCamera* source_camera)
{
  std::string unselected;
  Poll();
  DrawCamera(frame, nullptr, unselected, nullptr, nullptr, false, nullptr, source_camera);
  return std::exchange(saved_calibration_sample_, {});
}

void DrivingSensorView::RestoreCalibrationLandmark(const DrivingAlignmentLandmark& mark)
{
  if (mark.token != token_ || mark.channel != shown_channel_ || mark.image != image_path_) return;
  calibration_sample_ = CalibrationSample{mark.scan_index, mark.lidar_xyz, mark.pixel};
  check_alignment_ = true;
}

void DrivingSensorView::DrawCalibrationCheck(const SessionFrame& frame, const SessionCamera& camera,
                                            const SessionCamera* source_camera)
{
  ImGui::Checkbox("Measure alignment", &check_alignment_);
  ImGui::SetItemTooltip("Pick one LiDAR return and its corresponding landmark in this image.");
  if (!check_alignment_) return;

  if (calibration_sample_) {
    SameLineIfFits("Clear measurement");
    if (ImGui::SmallButton("Clear measurement")) calibration_sample_.reset();
  }
  const char* hint = "Right-click the same landmark in the photo.";
  if (!calibration_sample_) hint = image_points_ ? "Right-click a visible LiDAR return." : "Turn on LiDAR on image to pick a return.";
  ImGui::TextDisabled("%s", hint);
  if (!calibration_sample_) return;
  const auto& geometry = *camera.geometry;
  const Eigen::Map<const Eigen::Vector3d> xyz(calibration_sample_->lidar_xyz.data());
  ImGui::TextDisabled("Return %zu  ·  %.2f m", calibration_sample_->scan_index, xyz.norm());
  if (!calibration_sample_->observed_pixel) return;
  const auto [x, y] = *calibration_sample_->observed_pixel;
  SameLineIfFits("Save landmark");
  if (ImGui::SmallButton("Save landmark"))
    saved_calibration_sample_ = DrivingAlignmentLandmark{0, calibration_sample_->scan_index, frame.token, camera.channel,
        camera.image, geometry.image_size, calibration_sample_->lidar_xyz, *calibration_sample_->observed_pixel};
  const auto measure = [&](const char* label, const PinholeCamera& projection, ImU32 color) {
    if (const auto projected = projection.Project(xyz)) {
      const double du = projected->x - x, dv = projected->y - y;
      ImGui::TextColored(ImGui::ColorConvertU32ToFloat4(color), "%s  %.2f px  (dx %+.2f, dy %+.2f)",
                         label, std::hypot(du, dv), du, dv);
    } else ImGui::TextDisabled("%s  ·  Outside the image", label);
  };
  ImGui::TextDisabled("Marked pixel  (%.1f, %.1f)", x, y);
  measure("Capture aligned", PinholeCamera(geometry, geometry.camera_from_lidar), Fused);
  if (const auto* mount = MountCalibration(frame, camera))
    measure("Mount only", PinholeCamera(geometry, *mount), Lidar);
  if (const auto* source = SharedImageGeometry(camera, source_camera))
    measure("Source capture aligned", PinholeCamera(*source, source->camera_from_lidar), Comparison);
  else if (source_camera) ImGui::TextDisabled("Source comparison needs the same image pixels.");
}

void DrivingSensorView::DrawCalibrationMarkers(const SessionFrame& frame, const SessionCamera& camera,
                                              const SessionCamera* source_camera, const ImagePlacement& placement)
{
  if (!check_alignment_) return;
  const auto& geometry = *camera.geometry;
  const auto [width, height] = geometry.image_size;
  const auto mouse = ImGui::GetMousePos();
  const double x = (mouse.x - placement.origin.x) / placement.scale;
  const double y = (mouse.y - placement.origin.y) / placement.scale;
  if (ImGui::IsItemHovered() && ImGui::IsMouseClicked(ImGuiMouseButton_Right) &&
      x >= 0 && x < width && y >= 0 && y < height) {
    if (!calibration_sample_) {
      double nearest = 8.;
      const ProjectedPoint* picked = nullptr;
      if (image_points_) for (const auto& point : projection_) {
        if (point.range > range_) continue;
        const double distance = placement.scale * std::hypot(point.x - x, point.y - y);
        if (distance < nearest) {
          nearest = distance;
          picked = &point;
        }
      }
      if (scan_ && picked && picked->scan_index < scan_->size()) {
        const auto& point = (*scan_)[picked->scan_index];
        calibration_sample_ = CalibrationSample{picked->scan_index, {point.x, point.y, point.z}, {}};
      }
    } else calibration_sample_->observed_pixel = std::array{x, y};
  }
  if (!calibration_sample_) return;

  auto* draw = ImGui::GetWindowDrawList();
  const auto screen = [&](double u, double v) {
    return ImVec2{placement.origin.x + float(u) * placement.scale, placement.origin.y + float(v) * placement.scale};
  };
  const Eigen::Map<const Eigen::Vector3d> xyz(calibration_sample_->lidar_xyz.data());
  std::optional<ImVec2> observed;
  if (calibration_sample_->observed_pixel) {
    const auto [u, v] = *calibration_sample_->observed_pixel;
    observed = screen(u, v);
    draw->AddCircle(*observed, 5.f, IM_COL32_WHITE, 0, 1.6f);
  }
  const auto mark = [&](const PinholeCamera& projection, ImU32 color) {
    if (const auto projected = projection.Project(xyz)) {
      const auto p = screen(projected->x, projected->y);
      if (observed) draw->AddLine(*observed, p, color, 1.5f);
      draw->AddCircleFilled(p, 3.f, color);
      draw->AddCircle(p, 4.f, IM_COL32(15, 18, 23, 230));
    }
  };
  if (observed) {
    if (const auto* source = SharedImageGeometry(camera, source_camera))
      mark(PinholeCamera(*source, source->camera_from_lidar), Comparison);
  }
  const auto* mount = mount_only_ ? MountCalibration(frame, camera) : nullptr;
  mark(PinholeCamera(geometry, mount ? *mount : geometry.camera_from_lidar), mount ? Lidar : Fused);
}

void DrivingSensorView::DrawCameraGallery(const SessionFrame& frame)
{
  if (camera_tiles_.empty()) {
    ImGui::TextDisabled("%s", request_ ? "Loading cameras…" : error_.empty() ? "No camera images" : error_.c_str());
    return;
  }
  const auto space = ImGui::GetContentRegionAvail();
  const auto& style = ImGui::GetStyle();
  const float caption = ImGui::GetTextLineHeightWithSpacing();
  std::vector<float> aspects;
  aspects.reserve(camera_tiles_.size());
  for (const auto& tile : camera_tiles_)
    aspects.push_back(tile.area.area() ? float(tile.area.width) / tile.area.height : 4.f / 3.f);
  const auto rows = ArrangeCameraGallery(aspects, 0, space, style.ItemSpacing, caption);
  std::string view;
  const auto tile_image = [&](std::size_t i, float height) {
    const auto& tile = camera_tiles_[i];
    if (tile.index >= frame.cameras.size()) return;
    const auto& camera = frame.cameras[tile.index];
    ImGui::PushID(static_cast<int>(tile.index));
    if (ImGui::InvisibleButton("##CameraTile", {height * aspects[i], height + caption})) view = camera.channel;
    const auto low = ImGui::GetItemRectMin(), high = ImGui::GetItemRectMax();
    const ImVec2 image_min{low.x, low.y + caption};
    auto* draw = ImGui::GetWindowDrawList();
    draw->PushClipRect(low, high, true);
    draw->AddText(low, ImGui::GetColorU32(ImGuiCol_Text), CameraName(camera));
    if (gallery_texture_.handle && tile.area.area() > 0) {
      const auto& box = tile.area;
      const ImVec2 uv0{(box.x + .5f) / gallery_texture_.width, (box.y + .5f) / gallery_texture_.height};
      const ImVec2 uv1{(box.x + box.width - .5f) / gallery_texture_.width,
                       (box.y + box.height - .5f) / gallery_texture_.height};
      draw->AddImage(ImTextureID(gallery_texture_.handle), image_min, high, uv0, uv1);
    } else {
      draw->AddRectFilled(image_min, high, IM_COL32(13, 22, 31, 255), 4.f);
      draw->AddText({image_min.x + 8.f, image_min.y + 8.f}, ImGui::GetColorU32(ImGuiCol_TextDisabled), "Image unavailable");
    }
    draw->PopClipRect();
    if (ImGui::IsItemHovered()) {
      draw->AddRect(image_min, high, ImGui::GetColorU32(ImGuiCol_SliderGrab));
      ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
      ImGui::SetItemTooltip("Open %s in the camera pane", CameraName(camera));
    }
    ImGui::PopID();
  };
  const auto draw_rows = [&](const std::vector<CameraGalleryRow>& layout, float width) {
    const float origin = ImGui::GetCursorPosX();
    for (const auto& row : layout) {
      ImGui::SetCursorPosX(origin + (width - row.width) * .5f);
      for (std::size_t i = row.first; i < row.first + row.count; ++i) {
        if (i > row.first) ImGui::SameLine(0.f, style.ItemSpacing.x);
        tile_image(i, row.height);
      }
    }
  };

  std::vector<CameraGalleryRow> side;
  float portrait_height = 0.f, portrait_width = 0.f, side_width = 0.f;
  if (aspects.size() >= 5 && aspects.front() < .9f && space.x >= 440.f && space.y >= 160.f) {
    portrait_height = std::min(space.y - caption, space.x * .34f / aspects.front());
    portrait_width = portrait_height * aspects.front();
    side = ArrangeCameraGallery(aspects, 1, {space.x - portrait_width - style.ItemSpacing.x, space.y},
                                style.ItemSpacing, caption);
    for (const auto& row : side) side_width = std::max(side_width, row.width);
  }
  const auto gap = style.ItemSpacing.x;
  if (!side.empty() && portrait_width * portrait_height + GalleryImageArea(side, gap) > GalleryImageArea(rows, gap)) {
    ImGui::SetCursorPosX(ImGui::GetCursorPosX() + (space.x - portrait_width - gap - side_width) * .5f);
    tile_image(0, portrait_height);
    ImGui::SameLine(0.f, gap);
    ImGui::BeginGroup();
    draw_rows(side, side_width);
    ImGui::EndGroup();
  } else {
    draw_rows(rows, space.x);
  }
  if (!view.empty()) {
    viewport_.Reset();
    Select(frame, view);
  }
}

void DrivingSensorView::DrawCamera(const SessionFrame& frame, const DrivingFrameResult* prediction, std::string& selected,
                                   const std::vector<ReviewBox>* reference, const DrivingFrameResult* comparison, bool controls,
                                   const RoadObservation* road, const SessionCamera* source_camera)
{
  ProjectedView focus;
  if (controls && !detection_focus_ && !selected.empty() && prediction) {
    for (const auto& object : prediction->objects) if (object.box.id == selected) {
      focus = BestProjectedView(frame, object.box, shown_channel_);
      break;
    }
  }
  if (!follow_id_.empty()) {
    if (follow_id_ != selected || !controls) follow_id_.clear();
    if (follow_id_.empty() || !focus.camera) viewport_.Reset();
    else if (focus.camera->channel != shown_channel_) Select(frame, focus.camera->channel);
  }
  if ((!controls || !camera_gallery_) && (camera_ >= frame.cameras.size() || (!controls && !frame.cameras[camera_].geometry))) {
    ImGui::TextWrapped("%s", error_.c_str());
    return;
  }
  if (controls) {
    const char* channel = camera_gallery_ ? "All cameras" : CameraName(frame.cameras[camera_]);
    const float label_width = ImGui::CalcTextSize(channel).x + 2.f * ImGui::GetStyle().FramePadding.x;
    const float width = std::max(ImGui::GetFontSize() * 6.f, label_width + ImGui::GetFrameHeight());
    ImGui::SetNextWindowSizeConstraints({ImGui::GetFontSize() * 9.f, 0.f}, {FLT_MAX, FLT_MAX});
    ImGui::SetNextItemWidth(std::min(width, ImGui::GetContentRegionAvail().x));
    if (ImGui::BeginCombo("##CameraChannel", channel)) {
      if (camera_gallery_ || std::count_if(frame.cameras.begin(), frame.cameras.end(), HasDrivingCameraImage) > 1) {
        if (ImGui::Selectable("All cameras", camera_gallery_) && !camera_gallery_) {
          camera_gallery_ = true;
          follow_id_.clear();
          detail_index_.reset();
          Select(frame);
        }
        ImGui::Separator();
      }
      for (std::size_t i = 0; i < frame.cameras.size(); ++i) {
        ImGui::PushID(static_cast<int>(i));
        const auto& view = frame.cameras[i];
        if (ImGui::Selectable(CameraName(view), !camera_gallery_ && i == camera_,
                              HasDrivingCameraImage(view) ? 0 : ImGuiSelectableFlags_Disabled)) {
          if (!follow_id_.empty() || detail_index_ || camera_gallery_) viewport_.Reset();
          detail_index_.reset();
          follow_id_.clear();
          Select(frame, view.channel);
        }
        ImGui::PopID();
      }
      ImGui::EndCombo();
    }
    if (camera_gallery_) {
      if (prediction) {
        std::string cameras_to_check;
        for (const auto& view : frame.cameras) {
          const auto stats = prediction->alignment.find(view.channel);
          if (stats == prediction->alignment.end() || !stats->second.camera_shift) continue;
          if (!cameras_to_check.empty()) cameras_to_check += ", ";
          cameras_to_check += CameraName(view);
        }
        if (!cameras_to_check.empty()) {
          ImGui::PushStyleColor(ImGuiCol_Text, ImVec4{1.f, .72f, .37f, 1.f});
          ImGui::TextWrapped("Check alignment · %s", cameras_to_check.c_str());
          ImGui::PopStyleColor();
          ImGui::SetItemTooltip("Select a camera to see the repeated shift between its LiDAR and image detections.");
        } else if (prediction->review_alignment) {
          ImGui::TextColored({1.f, .72f, .37f, 1.f}, "Check camera alignment");
          ImGui::SetItemTooltip("Several cameras show a persistent horizontal shift. Inspect calibration and timing.");
        }
      }
      DrawCameraGallery(frame);
      return;
    }
  } else ImGui::TextUnformatted(CameraName(frame.cameras[camera_]));
  const auto& camera = frame.cameras[camera_];
  if (frame.timestamp_domain == "kradar_annotation_bundle") {
    SameLineIfFits("공개 예제 · 노출 시각 미제공");
    ImGui::TextDisabled("공개 예제 · 노출 시각 미제공");
  } else if (const auto offset = has_lidar_ ? DrivingCameraOffsetMs(frame, camera) : std::nullopt) {
    SameLineIfFits("Camera +000.0 ms");
    ImGui::TextDisabled("Camera %+.1f ms", *offset);
  }
  if (controls && texture_.handle &&
      camera_tools_.Draw(frame, camera, previous_frame_, renderer_.get(), texture_, viewport_)) return;
  if (!has_lidar_ || !camera.geometry) {
    if (texture_.handle) viewport_.Draw(texture_, ImGui::GetContentRegionAvail(), ImGuiButtonFlags_MouseButtonLeft);
    else ImGui::TextWrapped("%s", request_ ? "Decoding camera…" : error_.c_str());
    return;
  }
  const bool has_scan = HasDrivingScan(frame);
  bool reload = false;
  if (!controls && has_scan) {
    SameLineIfFits("LiDAR on image");
    reload = ImGui::Checkbox("LiDAR on image", &image_points_) && image_points_;
    ImGui::SetItemTooltip("Show projected LiDAR returns. Colors encode range from the LiDAR origin.");
  }
  if (focus.camera || !follow_id_.empty()) {
    bool following = !follow_id_.empty();
    const auto label = "Follow #" + selected;
    SameLineIfFits(label.c_str());
    if (ImGui::Checkbox(label.c_str(), &following)) {
      follow_id_ = following ? selected : "";
      if (!following) viewport_.Reset();
      else if (focus.camera && focus.camera->channel == shown_channel_) Select(frame);
    }
    ImGui::SetItemTooltip(focus.camera ? "Zoom to the projected 3D box and switch cameras as the track moves.\n"
                                         "Drag, scroll or choose a camera to stop following."
                                       : "No visible projection. Following resumes when this ID reappears.");
    if (following && image_boxes_) {
      SameLineIfFits("Show others");
      ImGui::Checkbox("Show others", &follow_context_);
      ImGui::SetItemTooltip("Include other model boxes in the camera while following this ID.\n"
                            "The top view and object list always keep their current filters.");
    }
  }
  if (controls && prediction) {
    const auto alignment = prediction->alignment.find(camera.channel);
    if (alignment != prediction->alignment.end() && alignment->second.camera_shift) {
      ImGui::TextColored({1.f, .72f, .37f, 1.f}, "Check alignment · H %+.2f°", *alignment->second.camera_shift);
      ImGui::SetItemTooltip("Recent vehicle detections in this camera show a persistent horizontal shift.\n"
                            "Inspect both calibration and sensor timing.");
    } else if (prediction->review_alignment) {
      ImGui::TextColored({1.f, .72f, .37f, 1.f}, "Check camera alignment");
      ImGui::SetItemTooltip("Several cameras show a persistent horizontal shift. Inspect calibration and timing.");
    }
    if (details_ && alignment != prediction->alignment.end()) {
      const auto& stats = alignment->second;
      if (stats.scans >= 2)
        ImGui::TextDisabled("Box offset  H %+.2f°  V %+.2f°  ·  %zu pairs  ·  IoU %.2f",
                            stats.horizontal, stats.vertical, stats.pairs, stats.iou);
      else ImGui::TextDisabled("Box offset  ·  Too few observations");
      ImGui::SetItemTooltip("Projected LiDAR center minus camera detection center over the last five scans.\n"
                            "Positive values point right or down. Timing and detection errors also affect the offset.");
    }
    if (details_ && detection_focus_ && !detection_focus_->track.empty()) {
      const auto focused = std::find_if(prediction->objects.begin(), prediction->objects.end(),
                                        [&](const auto& item) { return item.box.id == detection_focus_->track; });
      if (focused != prediction->objects.end() && focused->mask_depth &&
          std::any_of(focused->evidence.begin(), focused->evidence.end(),
                      [&](const auto& hit) { return hit.channel == camera.channel; }))
        DrawMaskDepthEvidence(*focused->mask_depth);
    }
  }
  if (has_scan && image_points_ && (!controls || details_ || mount_only_)) {
    const bool mount_available = MountCalibration(frame, camera) != nullptr;
    SameLineIfFits("Mount TF only");
    ImGui::BeginDisabled(!mount_available);
    bool mount = mount_available && mount_only_;
    if (ImGui::Checkbox("Mount TF only", &mount)) { mount_only_ = mount; reload = true; }
    ImGui::EndDisabled();
    ImGui::SetItemTooltip("Compare mounting calibration with motion-aligned projection. Only the LiDAR points change.");
    if (reload) Select(frame);
    ImGui::TextColored({1.f, .67f, .22f, 1.f}, "Near");
    ImGui::SameLine(); ImGui::TextColored({.40f, .88f, .98f, 1.f}, "%.0f m", range_);
    ImGui::SameLine(); ImGui::TextDisabled("%zu projected cells", projection_.size());
    if (projection_shift_ && projection_shift_->common_returns) {
      SameLineIfFits("Motion shift");
      ImGui::TextDisabled("Motion shift p95 %.1f px", projection_shift_->p95_px);
      ImGui::SetItemTooltip("%zu common LiDAR returns · original image pixels", projection_shift_->common_returns);
    }
  }
  if (!texture_.handle) {
    ImGui::TextWrapped("%s", request_ ? "Decoding camera and LiDAR…" : error_.c_str());
    return;
  }
  if (!controls) DrawCalibrationCheck(frame, camera, source_camera);
  const auto [width, height] = camera.geometry->image_size;
  const auto area = ImGui::GetContentRegionAvail();
  const ImVec2 source_size{float(width), float(height)};
  if (!follow_id_.empty() && focus.camera == &camera)
    viewport_.Focus(texture_, area, focus.normalized_bounds, source_size);
  const PedestrianDetection* focused_pair = nullptr;
  if (detail_index_ && prediction && *detail_index_ < prediction->pedestrians.size()) {
    const auto& item = prediction->pedestrians[*detail_index_];
    if (item.evidence.channel == shown_channel_) {
      auto [l, t, r, b] = item.evidence.bounds;
      if (item.partner) {
        const auto& [x, y, right, bottom] = item.partner->bounds;
        l = std::min(l, x); t = std::min(t, y);
        r = std::max(r, right); b = std::max(b, bottom);
        focused_pair = &item;
      }
      viewport_.Focus(texture_, area, {float(l / width), float(t / height), float(r / width), float(b / height)}, source_size);
    }
  }
  const auto* gap = pedestrian_label_gap_ && pedestrian_label_gap_->camera == camera.channel ? &*pedestrian_label_gap_ : nullptr;
  if (gap && std::exchange(zoom_to_pedestrian_gap_, false)) {
    const auto& [l, t, r, b] = gap->bounds;
    viewport_.Focus(texture_, area, {float(l / width), float(t / height), float(r / width), float(b / height)}, source_size);
  }
  const auto placement = viewport_.Draw(texture_, area, ImGuiButtonFlags_MouseButtonLeft, source_size);
  if (!placement) return;
  if ((ImGui::IsItemHovered() && (ImGui::GetIO().MouseWheel != 0.f || ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left))) ||
      (ImGui::IsItemActive() && ImGui::IsMouseDragging(ImGuiMouseButton_Left))) {
    follow_id_.clear();
    detail_index_.reset();
  }
  const auto origin = placement->origin;
  const auto scale = placement->scale;
  const auto low = ImGui::GetItemRectMin(), high = ImGui::GetItemRectMax();
  const auto screen = [&](double x, double y) { return ImVec2{origin.x + float(x) * scale, origin.y + float(y) * scale}; };
  auto* draw = ImGui::GetWindowDrawList();
  draw->PushClipRect(low, high, true);
  if (image_points_) {
    const float radius = std::clamp(area.x / 950.f, 1.f, 1.7f);
    for (const auto& point : projection_) {
      if (point.range > range_) continue;
      const auto p = screen(point.x, point.y);
      if (!Within(p, low, high)) continue;
      const double blend = point.range / range_;
      const auto color = IM_COL32(255 - int(153 * blend), 169 + int(57 * blend), 58 + int(189 * blend), 238);
      draw->AddRectFilled({p.x - radius, p.y - radius}, {p.x + radius, p.y + radius}, color);
    }
  }
  if (!controls) DrawCalibrationMarkers(frame, camera, source_camera, *placement);
  if (road && road->channel == shown_channel_ && follow_id_.empty()) {
    if (road->show_cones) for (const auto& cone : road->cones) {
      const auto& [x, y, right, bottom] = cone.bounds;
      const auto a = screen(x, y), b = screen(right, bottom);
      if (b.x < low.x || b.y < low.y || a.x > high.x || a.y > high.y) continue;
      draw->AddRect(a, b, IM_COL32(255, 152, 78, 255), 2.f, 0, 1.8f);
      if (ImGui::IsItemHovered() && ImGui::IsMouseHoveringRect(a, b) && ImGui::BeginTooltip()) {
        ImGui::Text("Traffic cone  ·  %.0f%% camera score", 100.*cone.score);
        if (cone.support && !mount_only_)
          ImGui::TextDisabled(cone.ground ? "%.1f m estimated  ·  %zu ground returns" : "%.1f m  ·  %zu cone returns",
                              cone.range, cone.support);
        else ImGui::TextDisabled("Camera observation");
        ImGui::EndTooltip();
      }
    }
    if (road->show_paint) {
      std::vector<ImVec2> poly;
      for (const auto& mark : road->paint) {
        poly.clear();
        for (const auto& p : mark.outline) poly.push_back(screen(p[0], p[1]));
        draw->AddPolyline(poly.data(), static_cast<int>(poly.size()), Paint, ImDrawFlags_Closed, 1.4f);
        if (!mount_only_) for (const auto& point : mark.matches)
          draw->AddCircleFilled(screen(point[0], point[1]), 1.8f, PaintHit, 6);
      }
    }
    if (details_ && road->show_signs && !mount_only_) {
      for (const auto& sign : road->ground_signs) {
        const auto a = screen(sign.bounds[0], sign.bounds[1]), b = screen(sign.bounds[2], sign.bounds[3]);
        if (b.x < low.x || b.y < low.y || a.x > high.x || a.y > high.y) continue;
        const auto color = IM_COL32(247, 166, 82, 255);
        draw->AddRect(a, b, color, 2.f, 0, 1.5f);
        draw->AddLine(a, b, color, 1.f);
        draw->AddLine({a.x, b.y}, {b.x, a.y}, color, 1.f);
        if (ImGui::IsItemHovered() && ImGui::IsMouseHoveringRect(a, b) && ImGui::BeginTooltip()) {
          ImGui::Text("Excluded sign · %.0f%% camera score", 100. * sign.score);
          ImGui::Text("Ground · %zu of %zu returns over %.2f m", sign.ground, sign.returns, sign.spread);
          ImGui::Text("Road mask · %.0f%% of box · ground spans %.0f%% of height",
                      100. * sign.road_share, 100. * sign.coverage);
          ImGui::TextDisabled("Excluded from sign tracks and text consensus.");
          ImGui::EndTooltip();
        }
      }
    }
    std::vector<ImVec2> labels;
    for (const auto& hit : road->objects) {
      if (hit.Signal() ? !road->show_signals : !road->show_signs) continue;
      const auto a = screen(hit.bounds[0], hit.bounds[1]), b = screen(hit.bounds[2], hit.bounds[3]);
      if (b.x < low.x || b.y < low.y || a.x > high.x || a.y > high.y) continue;
      const auto color = RoadColor(hit);
      const bool hovered = ImGui::IsItemHovered() && ImGui::IsMouseHoveringRect(a, b);
      const bool focused = hit.track.id && hit.track.id == road->selected;
      if (hovered && hit.track.id && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) road_pick_ = hit.track.id;
      if (focused) draw->AddRect({a.x-3.f, a.y-3.f}, {b.x+3.f, b.y+3.f}, IM_COL32_WHITE, 4.f, 0, 1.5f);
      draw->AddRect(a, b, color, 2.f, 0, hovered || focused ? 2.8f : 1.8f);
      const auto& track = hit.track;
      const char* title = hit.Signal() ? (hit.state == "unknown" ? "Signal ?" : hit.state.c_str()) :
                          !hit.paired_text.empty() ? hit.paired_text.front().c_str() :
                          track.text.empty() ? "Sign ?" : !track.text_here ? "Sign" :
                          ImGui::CalcTextSize(track.text.c_str()).x > 190.f ? "Sign text" : track.text.c_str();
      char text[96];
      if (focused) std::snprintf(text, sizeof(text), "#%zu · %s", hit.track.id, title);
      else if (hit.cluster && !mount_only_) std::snprintf(text, sizeof(text), "%s · %.1f m", title, hit.range);
      else std::snprintf(text, sizeof(text), "%s", title);
      const auto size = ImGui::CalcTextSize(text);
      const ImVec2 pos{std::clamp(a.x, low.x, std::max(low.x, high.x-size.x-6.f)), std::max(low.y, a.y-size.y-5.f)};
      if (hovered || focused || std::none_of(labels.begin(), labels.end(), [&](ImVec2 other) {
            return std::abs(other.x-pos.x) < 85.f && std::abs(other.y-pos.y) < size.y+4.f;
          })) {
        labels.push_back(pos);
        draw->AddRectFilled(pos, {pos.x+size.x+6.f, pos.y+size.y+4.f}, IM_COL32(10, 20, 35, 230), 2.f);
        draw->AddText({pos.x+3.f, pos.y+2.f}, color, text);
      }
      if (hovered && ImGui::BeginTooltip()) {
        ImGui::Text("%s · %.0f%%", hit.Signal() ? "Light candidate" : "Sign candidate", 100. * hit.score);
        if (hit.Signal()) {
          if (hit.state == "unknown") {
            ImGui::TextUnformatted("Lamp color unconfirmed");
            const char* reason = hit.evidence == "small" ? "Crop is too small" :
                                 hit.evidence == "shape" ? "Signal housing shape is unclear" :
                                 hit.evidence == "third_green" ? "세 번째 위치 녹색 점등 · 화살표 방향 미확인" :
                                 hit.evidence == "compound" ? "동시 점등 · 개별 신호 미확인" :
                                 hit.evidence == "arrows" ? "Possible arrow or mixed indication" :
                                 hit.evidence == "pixels" ? "Lamp color or position disagrees" : "Classifier is uncertain";
            ImGui::TextDisabled("%s", reason);
          } else if (hit.evidence == "horizontal") {
            ImGui::Text("가로형 신호등 · %s", hit.state == "green" ? "녹색" : hit.state == "red" ? "적색" : "황색");
            ImGui::TextDisabled("점등 위치와 색상 기준");
          } else if (hit.evidence == "cyan_pixels") {
            ImGui::TextUnformatted("Lamp · green");
            ImGui::TextDisabled("Single circular emitter in the bottom position.");
          } else {
            ImGui::Text("Lamp · %s · %.0f%%", hit.state.c_str(), hit.state_score*100.);
            if (hit.evidence == "inset") ImGui::TextDisabled("Upper red pixels and two tighter crops agree.");
          }
        } else if (!hit.paired_text.empty()) {
          ImGui::TextUnformatted("전방 카메라 두 대에서 일치한 문구");
          for (const auto& word : hit.paired_text) ImGui::TextUnformatted(word.c_str());
        } else if (!track.text.empty()) {
          ImGui::TextUnformatted(track.text.c_str());
          ImGui::Text("Text matches in %zu of %zu readable views", track.agreed, track.readings);
          if (!track.text_here) ImGui::TextDisabled("Text from other views. Unconfirmed in this image.");
        } else ImGui::TextUnformatted("No repeated text. Sign type unknown.");
        if (mount_only_) ImGui::TextDisabled("Return to motion alignment for range.");
        else if (hit.cluster) ImGui::Text("Box range · %.1f m · %zu of %zu returns", hit.range, hit.cluster, hit.returns);
        else ImGui::TextDisabled("No single-scan range · %zu returns in box", hit.returns);
        if (hit.track.id) {
          ImGui::Separator();
          ImGui::Text("Track #%zu · sighting %zu of %zu", hit.track.id, hit.track.position, hit.track.count);
          if (!mount_only_ && hit.track.source == "triangulated")
            ImGui::Text("Triangulated · %.1f m from camera views", hit.track.range);
          if (!mount_only_ && hit.track.source == "lidar")
            ImGui::Text("LiDAR across %zu scans · %.1f m", hit.track.measured, hit.track.range);
          if (!focused) ImGui::TextDisabled("Click to inspect this track");
        }
        ImGui::EndTooltip();
      }
    }
  }
  const ReviewCamera calibrated{camera, *camera.geometry, "recording"};
  if (reference) {
    for (const auto& label : *reference) {
      if (std::hypot(label.center[0], label.center[1]) > range_) continue;
      const auto projected = ProjectReviewBox(label, calibrated);
      if (!projected) continue;
      const bool case_box = detection_focus_ && label.id == detection_focus_->reference;
      const bool focused = case_box || (!reference_focus_.empty() && label.id == reference_focus_);
      for (const auto& edge : projected->edges)
        draw->AddLine(screen(edge[0], edge[1]), screen(edge[2], edge[3]),
                      case_box ? CaseReference : focused ? Selected : Reference, case_box ? 4.8f : focused ? 2.8f : 1.f);
    }
  }
  if (gap) {
    const auto& [l, t, r, b] = gap->bounds;
    const auto first = screen(l, t);
    draw->AddRect(first, screen(r, b), DetailColor, 1.f, 0, 2.5f);
    const char* caption = pedestrian_proposal_ ? "Pedestrian · 3D proposal" : "Pedestrian · 2D only";
    const auto margin = ImGui::CalcTextSize(caption);
    const ImVec2 caption_origin{std::max(low.x + 4.f, first.x), std::max(low.y + 3.f, first.y - margin.y - 4.f)};
    draw->AddRectFilled({caption_origin.x - 3.f, caption_origin.y - 2.f},
                        {caption_origin.x + margin.x + 3.f, caption_origin.y + margin.y + 2.f}, IM_COL32(13, 22, 31, 240));
    draw->AddText(caption_origin, DetailColor, caption);
    if (pedestrian_proposal_) {
      if (const auto projected = ProjectReviewBox(*pedestrian_proposal_, calibrated)) {
        for (const auto& edge : projected->edges)
          draw->AddLine(screen(edge[0], edge[1]), screen(edge[2], edge[3]), Fused, 2.f);
      }
    }
  }
  const auto draw_comparison = [&] {
    if (!comparison || !image_boxes_) return;
    for (const auto& object : comparison->objects) {
      if (object.distance > range_ || (!object_class_.empty() && object.box.label != object_class_)) continue;
      const auto projected = ProjectReviewBox(object.box, calibrated);
      if (!projected) continue;
      for (const auto& edge : projected->edges)
        ComparisonEdge(*draw, screen(edge[0], edge[1]), screen(edge[2], edge[3]));
    }
  };
  if (!prediction || (!image_boxes_ && (!detection_focus_ || detection_focus_->track.empty()))) {
    draw_comparison();
    draw->PopClipRect();
    return;
  }
  if (focused_pair && detail_index_ && details_) {
    // Use the two measured image regions here. A 3D track can span both people.
    const auto outline = [&](const FusionCameraEvidence& hit, ImU32 color, const char* label,
                             std::size_t count, bool above) {
      const auto& [l, t, r, b] = hit.bounds;
      const auto start = screen(l,t), end = screen(r,b);
      draw->AddRect(start,end,color,2.f,0,2.f);
      char text[64];
      std::snprintf(text,sizeof(text),"%s  ·  %zu pts",label,count);
      const auto size = ImGui::CalcTextSize(text);
      const float x = std::clamp((start.x+end.x-size.x)*.5f,low.x+5.f,std::max(low.x+5.f,high.x-size.x-5.f));
      const float y = std::clamp(above ? start.y-size.y-5.f : end.y+5.f,
                                 low.y+3.f,std::max(low.y+3.f,high.y-size.y-3.f));
      draw->AddRectFilled({x-4.f,y-2.f},{x+size.x+4.f,y+size.y+2.f},IM_COL32(13,22,31,240),2.f);
      draw->AddText({x,y},color,text);
    };
    outline(*focused_pair->partner,Fused,"Neighbor",focused_pair->partner_returns,false);
    outline(focused_pair->evidence,DetailColor,"No ID",focused_pair->returns,true);
    draw->PopClipRect();
    return;
  }
  const auto mouse = ImGui::GetIO().MousePos;
  const bool click = !detection_focus_ && !road_pick_ && ImGui::IsItemHovered() &&
                     ImGui::IsMouseClicked(ImGuiMouseButton_Left);
  std::vector<std::array<float, 4>> captions;
  const bool isolate = !follow_id_.empty() && !follow_context_;
  if (image_boxes_ && details_ && !isolate && (object_class_.empty() || object_class_ == "pedestrian")) {
    for (std::size_t i = 0; i < prediction->pedestrians.size(); ++i) {
      const auto& hit = prediction->pedestrians[i].evidence;
      if (hit.channel != shown_channel_) continue;
      const auto& [l, t, r, b] = hit.bounds;
      draw->AddRect(screen(l, t), screen(r, b), DetailColor, 1.f, 0, detail_index_ == i ? 2.5f : 1.5f);
      if (detail_index_ == i) draw->AddText(screen(l, t), DetailColor, "No ID");
    }
  }
  const ReviewBox* pick = nullptr;
  double depth = std::numeric_limits<double>::infinity();
  for (const auto& object : prediction->objects) {
    const bool case_box = detection_focus_ && object.box.id == detection_focus_->track;
    if (isolate && object.box.id != follow_id_) continue;
    if (!case_box && (!image_boxes_ || (!object_class_.empty() && object.box.label != object_class_))) continue;
    const auto projected = ProjectReviewBox(object.box, calibrated);
    if (!projected || projected->edges.empty()) continue;
    const bool focused = case_box || object.box.id == selected;
    const auto color = focused && !object.surface_review ? Selected : EvidenceColor(object);
    for (const auto& edge : projected->edges)
      draw->AddLine(screen(edge[0], edge[1]), screen(edge[2], edge[3]), color, focused ? 2.8f : 1.5f);
    const auto& bounds = projected->bounds;
    const auto first = screen(bounds[0], bounds[1]), last = screen(bounds[2], bounds[3]);
    if (click && Within(mouse, first, last)) {
      const auto hit = ReviewBoxDepth(object.box, *camera.geometry,
                                      (mouse.x - origin.x) / scale, (mouse.y - origin.y) / scale);
      if (hit && *hit < depth) {
        depth = *hit;
        pick = &object.box;
      }
    }
    if (focused) {
      if (details_) {
        for (const auto& support : object.frustum_evidence) {
          if (support.channel != camera.channel) continue;
          for (const auto& [u, v] : support.rejected) draw->AddCircleFilled(screen(u, v), 1.6f, IM_COL32(169, 177, 190, 212));
          for (const auto& [u, v] : support.selected) draw->AddCircleFilled(screen(u, v), 2.3f, IM_COL32(97, 249, 217, 255));
        }
        if (object.vehicle_relink && object.vehicle_relink->channel == camera.channel &&
            object.vehicle_relink->projected_crop) {
          const auto& [l, t, r, b] = object.vehicle_relink->projected_crop->bounds;
          ComparisonEdge(*draw, screen(l, t), screen(r, t));
          ComparisonEdge(*draw, screen(r, t), screen(r, b));
          ComparisonEdge(*draw, screen(r, b), screen(l, b));
          ComparisonEdge(*draw, screen(l, b), screen(l, t));
        }
      }
      for (const auto& hit : object.evidence) if (hit.channel == camera.channel) {
        const auto& b = hit.bounds;
        draw->AddRect(screen(b[0], b[1]), screen(b[2], b[3]), Fused, 2.f, 0, 1.5f);
      }
    }
    if (last.x - first.x < 14.f || last.y - first.y < 11.f || !Within(first, low, high)) continue;
    char label[96];
    std::snprintf(label, sizeof(label), "%s #%s  %.1f m", object.surface_review ? "Filtered" : object.box.label.c_str(),
                  object.box.id.c_str(), object.distance);
    const auto size = ImGui::CalcTextSize(label);
    if (high.x - low.x < size.x + 8.f || high.y - low.y < size.y + 4.f) continue;
    const ImVec2 pos{std::min(first.x + 3.f, high.x - size.x - 4.f),
                     std::clamp(first.y - size.y - 3.f, low.y + 2.f, high.y - size.y - 2.f)};
    const std::array caption{pos.x - 3.f, pos.y - 1.f, pos.x + size.x + 3.f, pos.y + size.y + 1.f};
    if (!focused && std::any_of(captions.begin(), captions.end(), [&](const auto& other) {
      return caption[0] < other[2] && caption[2] > other[0] && caption[1] < other[3] && caption[3] > other[1];
    })) continue;
    captions.push_back(caption);
    draw->AddRectFilled({caption[0], caption[1]}, {caption[2], caption[3]}, IM_COL32(13, 22, 31, 232), 2);
    draw->AddText(pos, color, label);
  }
  if (pick) selected = pick->id;
  draw_comparison();
  draw->PopClipRect();
}

void DrivingSensorView::UpdateGroundEstimate(const Eigen::Matrix4d& ego)
{
  if (ground_scan_ == scan_) return;
  ground_scan_ = scan_;
  ground_ = scan_ ? EstimateDrivingGround(*scan_, ego) : std::nullopt;
}

bool DrivingSensorView::PrepareLidarPlaybackFrame(const SessionFrame& frame, std::size_t index, double display_interval)
{
  if (!lidar_detector_ || !scan_ || layout_ == CameraLayout) return true;
  const auto status = lidar_detector_->Status();
  if (!status.configured || status.failed) return true;
  UpdateGroundEstimate(EgoFromLidar(frame));
  // Give the canvas time to show the just-completed result before changing scans.
  if (DetectLidar(frame, index)) return ImGui::GetTime() - lidar_result_time_ >= display_interval;
  return submitted_scan_ == scan_ && !lidar_detection_error_.empty();
}

const DrivingFrameResult* DrivingSensorView::DetectLidar(const SessionFrame& frame, std::size_t index)
{
  if (!lidar_detector_ || !scan_ || !lidar_detector_->Status().ready) return nullptr;
  using RowMajor = Eigen::Matrix<double, 4, 4, Eigen::RowMajor>;
  const auto ego = EgoFromLidar(frame);
  Eigen::Matrix4d detector = ego;
  if (frame.detector_from_lidar)
    detector = Eigen::Map<const RowMajor>(frame.detector_from_lidar->data());
  else if (ground_)
    detector(2, 3) -= *ground_;
  if (submitted_scan_ != scan_ || !detector_from_scan_.isApprox(detector, 1.e-10)) {
    submitted_scan_ = scan_;
    detector_from_scan_ = detector;
    raw_lidar_result_.reset();
    lidar_result_.reset();
    lidar_detection_error_.clear();
    if (!lidar_tracker_) lidar_selection_.clear();
    auto points = std::make_shared<std::vector<KittiPoint>>();
    points->reserve(scan_->size());
    for (const auto& p : *scan_) {
      if (p.x == 0.f && p.y == 0.f && p.z == 0.f) continue;
      const Eigen::Vector4d q = detector * Eigen::Vector4d(p.x, p.y, p.z, 1.);
      if (q.allFinite()) points->push_back({float(q.x()), float(q.y()), float(q.z()), p.intensity});
    }
    // Keep low-score candidates so class and confidence filters use the cached inference.
    try {
      lidar_detector_->Submit(++detection_revision_, std::move(points), .10f, 0.f);
    } catch (const std::exception& error) {
      lidar_detection_error_ = error.what();
      return nullptr;
    }
  }
  auto result = lidar_detector_->Poll();
  if (result && result->revision == detection_revision_) {
    lidar_detection_error_ = result->error;
    if (!result->error.empty()) return nullptr;
    raw_lidar_result_ = std::move(result);
    lidar_result_time_ = ImGui::GetTime();
    lidar_result_.reset();
    if (lidar_tracking_.enabled) {
      if (!lidar_tracker_) lidar_tracker_ = std::make_unique<lidar_viewer::ObjectTracker>();
      if (lidar_tracking_scene_ != frame.scene) {
        lidar_tracker_->ResetSequence();
        lidar_tracking_scene_ = frame.scene;
      }
      const auto stamp = frame.timestamp_ns.value_or(static_cast<std::int64_t>(index) * 100000000);
      if (stamp >= 0) lidar_tracker_->Update(raw_lidar_result_->detections, {0, index, stamp, true},
                                             lidar_tracking_, lidar_options_.min_confidence);
      else lidar_tracker_->Reset();
    }
  }
  if (raw_lidar_result_ && !lidar_result_) {
    const Eigen::Matrix4d lidar = detector.inverse();
    auto& batch = lidar_result_.emplace();
    batch.lidar_points = scan_->size();
    batch.processing_ms = raw_lidar_result_->processing_ms;
    constexpr const char* classes[]{"car", "bus", "truck", "pedestrian", "bicycle"};
    std::vector<const lidar_viewer::ObjectTrack*> tracks(raw_lidar_result_->detections.size());
    if (lidar_tracker_) for (const auto& track : lidar_tracker_->Tracks())
      if (track.measurement_index && *track.measurement_index < tracks.size())
        tracks[*track.measurement_index] = &track;
    const Eigen::Matrix4d ego_from_detector = ego * lidar;
    for (std::size_t i = 0; i < raw_lidar_result_->detections.size(); ++i) {
      const auto& detection = raw_lidar_result_->detections[i];
      if (!lidar_options_.Accepts(detection)) continue;
      const auto& bounds = detection.oriented_bounds;
      const Eigen::Vector4d center = lidar * Eigen::Vector4d(bounds.center.x, bounds.center.y, bounds.center.z, 1.);
      const Eigen::Vector4d relative = ego * center;
      const double yaw = std::atan2(bounds.axis_x.y, bounds.axis_x.x);
      const Eigen::Quaterniond q(lidar.topLeftCorner<3, 3>() *
        Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()).toRotationMatrix());
      auto& object = batch.objects.emplace_back();
      object.box.id = "scan-" + std::to_string(i + 1);
      object.box.label = classes[detection.class_id];
      object.box.center = {center.x(), center.y(), center.z()};
      object.box.size = {2. * bounds.half_length, 2. * bounds.half_width, bounds.max_z - bounds.min_z};
      object.box.source_rotation = {q.x(), q.y(), q.z(), q.w()};
      object.box.yaw_deg = std::atan2(2. * (q.w()*q.z() + q.x()*q.y()),
        1. - 2. * (q.y()*q.y() + q.z()*q.z())) * 180. / 3.141592653589793;
      object.ego_xy = {relative.x(), relative.y()};
      const Eigen::Vector3d direction = ego.topLeftCorner<3, 3>() * (q * Eigen::Vector3d::UnitX());
      object.heading = std::atan2(direction.y(), direction.x());
      object.distance = std::hypot(relative.x(), relative.y());
      object.confidence = detection.confidence;
      if (const auto* track = tracks[i]; track && track->confirmed) {
        object.box.id = "LiDAR #" + std::to_string(track->id);
        if (lidar_tracking_.show_trails) for (const auto& p : track->trail) {
          const Eigen::Vector4d point = ego_from_detector * Eigen::Vector4d(p.x, p.y, p.z, 1.);
          object.trail.push_back({point.x(), point.y()});
        }
        if (lidar_tracking_.show_speed) {
          const auto& v = track->velocity;
          const Eigen::Vector3d speed = ego_from_detector.topLeftCorner<3, 3>() * Eigen::Vector3d(v.x, v.y, v.z);
          object.velocity = std::array<double, 2>{speed.x(), speed.y()};
        }
      }
    }
  }
  return lidar_result_ ? &*lidar_result_ : nullptr;
}

void DrivingSensorView::DrawMap(const SessionFrame& frame, std::size_t index, const Eigen::Matrix4d& base_ego,
                                const DrivingFrameResult* prediction,
                                std::string& selected, const std::vector<ReviewBox>* reference,
                                const DrivingFrameResult* comparison, const RoadObservation* road, double ground)
{
  ImGui::AlignTextToFramePadding();
  ImGui::TextUnformatted("LiDAR");
  ImGui::SetItemTooltip("Ego coordinates in meters. Forward is up in the 2D view and positive left is on the left.");
  ImGui::SameLine();
  cloud_view_.DrawModes();
  const auto ego = cloud_view_.Is3D() || cloud_view_.IsPanoramic() ? imu_.Level(base_ego) : base_ego;
  if (!ego.isApprox(base_ego, 1.e-10)) {
    if (leveled_scan_ != scan_ || !leveled_ego_.isApprox(ego, 1.e-10)) {
      leveled_scan_ = scan_;
      leveled_ego_ = ego;
      leveled_ground_ = scan_ ? EstimateDrivingGround(*scan_, ego) : std::nullopt;
    }
    ground = leveled_ground_.value_or(ground);
  }
  cloud_view_.UpdateSamples(scan_, ego);
  cloud_view_.UpdateAnalysis(ground);
  const auto* scan_detections = DetectLidar(frame, index);
  if (scan_detections) {
    const auto label = std::to_string(scan_detections->objects.size()) + " LiDAR boxes";
    SameLineIfFits(label.c_str());
    ImGui::AlignTextToFramePadding();
    ImGui::TextColored(ImGui::ColorConvertU32ToFloat4(ScanDetectionColor), "%s", label.c_str());
    ImGui::SetItemTooltip("Current scan · %.0f ms", scan_detections->processing_ms);
  }
  const bool native = !detection_focus_ && !prediction && scan_detections;
  if (native) prediction = scan_detections;
  auto& picked = native ? lidar_selection_ : selected;
  if (prediction) {
    const std::string_view id = detection_focus_ ? std::string_view(detection_focus_->track) : std::string_view(picked);
    const auto object = std::find_if(prediction->objects.begin(), prediction->objects.end(),
                                    [&](const auto& candidate) { return candidate.box.id == id; });
    if (object != prediction->objects.end() && !object->sweep_evidence.empty()) {
      const auto& sweeps = object->sweep_evidence;
      const auto past = std::accumulate(sweeps.begin() + 1, sweeps.end(), std::size_t{0},
                                       [](std::size_t count, const auto& sweep) { return count + sweep.count; });
      ImGui::TextColored(ImGui::ColorConvertU32ToFloat4(SweepReturnColor(0.)), "Current %zu", sweeps.front().count);
      SameLineIfFits("Earlier 000 returns");
      ImGui::TextColored(ImGui::ColorConvertU32ToFloat4(SweepReturnColor(1.)), "Earlier %zu", past);
      ImGui::SetItemTooltip("Motion-aligned returns from %zu earlier scans. The cloud shows a sample from each scan.", sweeps.size() - 1);
    }
  }
  if (cloud_view_.Is3D()) {
    cloud_view_.Draw3D(ego, range_, ground, prediction, reference, comparison, scan_detections, picked,
                      native ? std::string_view{} : std::string_view(object_class_),
                      detection_focus_ ? &*detection_focus_ : nullptr);
    return;
  }
  if (cloud_view_.IsPanoramic()) {
    cloud_view_.DrawPanorama(points_, prediction, reference, comparison, scan_detections);
    return;
  }
  const auto area = ImGui::GetContentRegionAvail();
  if (area.x < 1 || area.y < 1) return;
  ImGui::InvisibleButton("##LidarMap", area);
  const auto low = ImGui::GetItemRectMin(), high = ImGui::GetItemRectMax();
  const ImVec2 center{(low.x + high.x) * .5f, (low.y + high.y) * .5f};
  const float half_extent = std::min(area.x, area.y) * .458f;
  const float factor = half_extent / range_;
  const ImVec2 grid_low{center.x - half_extent, center.y - half_extent};
  const ImVec2 grid_high{center.x + half_extent, center.y + half_extent};
  const auto screen = [&](double forward, double left) {
    return ImVec2{center.x - float(left) * factor, center.y - float(forward) * factor};
  };
  const auto visible = [&](double forward, double left) {
    return std::abs(forward) <= range_ && std::abs(left) <= range_;
  };
  const auto footprint = [&](double x, double y, double heading, double length, double width) {
    const double c = std::cos(heading), s = std::sin(heading);
    const auto corner = [&](double u, double v) { return screen(x + u*c - v*s, y + u*s + v*c); };
    return std::array{corner(length, width), corner(length, -width), corner(-length, -width), corner(-length, width)};
  };
  auto* draw = ImGui::GetWindowDrawList();
  draw->PushClipRect(low, high, true);
  draw->AddRectFilled(low, high, IM_COL32(12, 22, 33, 255), 5.f);
  constexpr int minor_step = 10;
  const int major_step = minor_step * 2;
  const auto axis = IM_COL32(80, 111, 130, 255);
  const auto tick_text = IM_COL32(153, 179, 197, 255);
  draw->AddRect(grid_low, grid_high, IM_COL32(59, 83, 101, 255));
  for (int meters = -static_cast<int>(range_); meters <= static_cast<int>(range_); meters += minor_step) {
    const bool major = meters % major_step == 0;
    const auto color = meters == 0 ? axis : major ? IM_COL32(51, 73, 90, 255) : IM_COL32(32, 48, 64, 255);
    const auto along = screen(meters, meters);
    draw->AddLine({grid_low.x, along.y}, {grid_high.x, along.y}, color);
    draw->AddLine({along.x, grid_low.y}, {along.x, grid_high.y}, color);
    if (!meters || !major || float(major_step) * factor < 23.f) continue;
    char tick[16];
    std::snprintf(tick, sizeof(tick), "%+d", meters);
    const auto tick_size = ImGui::CalcTextSize(tick);
    const float tick_left = grid_low.x - tick_size.x - 5.f;
    const ImVec2 forward_label = tick_left >= low.x + 3.f
      ? ImVec2{tick_left, along.y - tick_size.y * .5f} : ImVec2{grid_low.x + 3.f, along.y - tick_size.y - 1.f};
    draw->AddText(forward_label, tick_text, tick);
    draw->AddText({along.x - tick_size.x * .5f, grid_high.y - tick_size.y - 2.f}, tick_text, tick);
  }
  const auto grid_label = std::to_string(minor_step) + " m grid";
  draw->AddText({low.x + 9, low.y + 8}, tick_text, "Forward up");
  if (road && road->channel == shown_channel_ && !mount_only_ && follow_id_.empty() &&
      road->show_paint && road->pair) {
    const auto& pair = *road->pair;
    const bool combined = std::any_of(road->traces.begin(), road->traces.end(),
                                       [](const RoadTrace& t) { return t.combined; });
    char text[80];
    std::snprintf(text, sizeof(text), "Gap %.2f m%s", pair.left - pair.right, combined ? " · Multi-scan" : "");
    const auto size = ImGui::CalcTextSize(text);
    if (area.x >= size.x + 190.f) {
      const ImVec2 origin{center.x - size.x*.5f, low.y + 8.f};
      draw->AddText(origin, IM_COL32(198, 231, 245, 255), text);
      if (ImGui::IsItemHovered() && ImGui::IsMouseHoveringRect(origin, {origin.x+size.x, origin.y+size.y}) &&
          ImGui::BeginTooltip()) {
        const double offset = .5 * (pair.left + pair.right);
        ImGui::Text("Spacing between markings at 10 m ahead · %.2f m", pair.left - pair.right);
        ImGui::Text("Midpoint · %.2f m %s of vehicle axis", std::abs(offset), offset >= 0. ? "left" : "right");
        ImGui::Text("Current returns · Left %zu · Right %zu", pair.left_hits, pair.right_hits);
        ImGui::TextDisabled("Both sides also observed before and after this scan.");
        ImGui::TextDisabled("Markings may include road edges. No lane assignment.");
        ImGui::EndTooltip();
      }
    }
  }
  const auto label_width = ImGui::CalcTextSize(grid_label.c_str()).x;
  draw->AddText({high.x - label_width - 9.f, low.y + 8.f}, tick_text, grid_label.c_str());
  draw->PushClipRect(grid_low, grid_high, true);
  if (show_road_map_ && road_map_ && frame.world_from_ego) {
    const auto& pose = *frame.world_from_ego;
    const double x = pose[3], y = pose[7], forward = std::hypot(pose[0], pose[4]);
    if (forward > 1.e-8 && std::abs(x) <= 1.e6 && std::abs(y) <= 1.e6) {
      const double fx = pose[0] / forward, fy = pose[4] / forward;
      const double extent = std::sqrt(2.) * range_ + .5 * DrivingRoadMap::CellMeters;
      const auto cell = [](double q) { return static_cast<int>(std::floor(q / DrivingRoadMap::CellMeters)); };
      const auto place = [&](const std::array<double, 2>& point) {
        const double dx = point[0] - x, dy = point[1] - y;
        return screen(fx * dx + fy * dy, fx * dy - fy * dx);
      };
      for (int bx = cell(x - extent); bx <= cell(x + extent); ++bx) {
        for (int by = cell(y - extent); by <= cell(y + extent); ++by) {
          const auto found = road_map_->cells.find({bx, by});
          if (found == road_map_->cells.end()) continue;
          for (const auto& edge : found->second)
            draw->AddLine(place(edge.from), place(edge.to),
                          edge.crossing_stripe ? IM_COL32(196, 223, 231, 188) : RoadColor(edge.layer), 1.2f);
        }
      }
    }
  }
  const bool editing_crop = cloud_view_.DrawTop(*draw, center, grid_low, grid_high, factor, points_);
  if (road && road->channel == shown_channel_ && !mount_only_ && follow_id_.empty()) {
    if (road->show_cones) for (const auto& cone : road->cones) {
      const auto& [x, y, z] = cone.base;
      if (!cone.support || !visible(x,y)) continue;
      const auto p = screen(x,y);
      draw->AddTriangleFilled({p.x, p.y-5.f}, {p.x-4.f, p.y+4.f}, {p.x+4.f, p.y+4.f},
                              IM_COL32(255, 152, 78, 255));
    }
    if (road->show_paint) {
      for (const auto& mark : road->paint) for (const auto& p : mark.matches)
        if (visible(p[2], p[3])) draw->AddCircleFilled(screen(p[2], p[3]), 2.2f, Paint, 7);
      if (road->pair) {
        const auto& pair = *road->pair;
        const auto left = screen(10., pair.left), right = screen(10., pair.right);
        const auto midpoint = screen(10., .5 * (pair.left + pair.right));
        draw->AddLine(left, right, IM_COL32(206, 223, 235, 210), 1.5f);
        draw->AddLine({midpoint.x, midpoint.y-4.f}, {midpoint.x, midpoint.y+4.f}, IM_COL32(234, 238, 240, 255), 2.f);
      }
      for (const auto& trace : road->traces) {
        const bool left = trace.offset > 0.;
        const auto color = left ? IM_COL32(104, 247, 211, 255) : IM_COL32(198, 177, 255, 255);
        std::vector<ImVec2> points;
        for (const auto& p : trace.samples)
          if (visible(p[0], p[1])) points.push_back(screen(p[0], p[1]));
        if (points.size() >= 2) {
          draw->AddPolyline(points.data(), int(points.size()), IM_COL32(10, 20, 30, 230), 0, 5.f);
          if (trace.combined) {
            for (const auto& p : points) draw->AddCircleFilled(p, 2.6f, color, 8);
          } else draw->AddPolyline(points.data(), int(points.size()), color, 0, 2.4f);
        }
        if (!visible(10., trace.offset)) continue;
        const auto anchor = screen(10., trace.offset);
        char label[48];
        std::snprintf(label, sizeof(label), "%s %.1f m", left ? "L" : "R", std::abs(trace.offset));
        const auto size = ImGui::CalcTextSize(label);
        const ImVec2 origin{left ? anchor.x-size.x-14.f : anchor.x+8.f, anchor.y-size.y*.5f-3.f};
        const ImVec2 end{origin.x+size.x+6.f, origin.y+size.y+6.f};
        draw->AddCircleFilled(anchor, 3.6f, color);
        draw->AddRectFilled(origin, end, IM_COL32(10, 20, 30, 225), 3.f);
        draw->AddText({origin.x+3.f, origin.y+3.f}, color, label);
        if (ImGui::IsItemHovered() && ImGui::IsMouseHoveringRect(origin, end) && ImGui::BeginTooltip()) {
          ImGui::Text("%s marking · %.2f m from center at 10 m ahead", left ? "Left" : "Right", std::abs(trace.offset));
          ImGui::Text("%zu returns in %zu bands · max fit error %.2f m", trace.returns, trace.samples.size(), trace.max_error);
          ImGui::TextDisabled(trace.combined ? "Fit from multiple scans aligned to this frame. No lane assignment."
                                             : "A local estimate from this scan. No lane assignment.");
          ImGui::EndTooltip();
        }
      }
    }
    for (const auto& hit : road->objects) {
      if (hit.Signal() ? !road->show_signals : !road->show_signs) continue;
      const bool focus = hit.track.id && hit.track.id == road->selected && hit.track.range > 0.;
      if (!hit.cluster && !focus) continue;
      const auto& p = focus ? hit.track.point : hit.position;
      if (!visible(p[0], p[1])) continue;
      const auto point = screen(p[0], p[1]);
      if (focus) {
        draw->AddCircle(point, 6.f, RoadColor(hit), 12, 2.f);
        draw->AddText({point.x+8.f, point.y-8.f}, RoadColor(hit),
                      hit.track.source == "triangulated" ? "Triangulated" : "Multi-scan");
      } else {
        draw->AddCircleFilled(point, 4.f, RoadColor(hit));
        draw->AddText({point.x+5.f, point.y-8.f}, RoadColor(hit), hit.Signal() ? "Light" : "Sign ?");
      }
    }
  }
  draw->AddTriangleFilled({center.x, center.y - 10}, {center.x - 5, center.y + 5}, {center.x + 5, center.y + 5}, IM_COL32_WHITE);
  if (scan_detections && !native) {
    for (const auto& object : scan_detections->objects) {
      const auto& [x, y] = object.ego_xy;
      if (!visible(x, y)) continue;
      const auto corners = footprint(x, y, object.heading, object.box.size[0] * .5, object.box.size[1] * .5);
      draw->AddPolyline(corners.data(), corners.size(), ScanDetectionColor, ImDrawFlags_Closed, 1.5f);
      for (std::size_t i = 1; i < object.trail.size(); ++i)
        draw->AddLine(screen(object.trail[i-1][0], object.trail[i-1][1]), screen(object.trail[i][0], object.trail[i][1]),
                      ScanDetectionColor, 1.2f);
    }
  }
  if (reference) {
    for (const auto& label : *reference) {
      const auto& [x, y, z] = label.center;
      const Eigen::Vector4d point = ego * Eigen::Vector4d(x, y, z, 1.);
      if (!visible(point.x(), point.y())) continue;
      const auto q = ReviewBoxOrientation(label);
      const auto rotation = Eigen::Quaterniond(q[3], q[0], q[1], q[2]);
      const Eigen::Vector3d direction = ego.topLeftCorner<3,3>() * (rotation * Eigen::Vector3d::UnitX());
      const auto corners = footprint(point.x(), point.y(), std::atan2(direction.y(), direction.x()),
                                     label.size[0] * .5, label.size[1] * .5);
      const bool case_box = detection_focus_ && label.id == detection_focus_->reference;
      const bool focused = case_box || (!reference_focus_.empty() && label.id == reference_focus_);
      draw->AddPolyline(corners.data(), corners.size(), case_box ? CaseReference : focused ? Selected : Reference,
                        ImDrawFlags_Closed, case_box ? 4.8f : focused ? 2.8f : 1.f);
    }
  }
  if (prediction) {
    const auto mouse = ImGui::GetIO().MousePos;
    const bool click = !detection_focus_ && !editing_crop && ImGui::IsItemHovered() &&
                       ImGui::IsMouseClicked(ImGuiMouseButton_Left);
    if (details_ && (object_class_.empty() || object_class_ == "pedestrian")) {
      for (std::size_t i = 0; i < prediction->pedestrians.size(); ++i) {
        const auto& [x, y] = prediction->pedestrians[i].ego_xy;
        if (!visible(x, y)) continue;
        draw->AddCircle(screen(x, y), detail_index_ == i ? 8.f : 4.f, DetailColor, 12, 2.f);
      }
    }
    double best = 14.0;
    for (const auto& object : prediction->objects) {
      const bool case_box = detection_focus_ && object.box.id == detection_focus_->track;
      if (!case_box && !native && !object_class_.empty() && object.box.label != object_class_) continue;
      const auto& [x, y] = object.ego_xy;
      if (!visible(x, y)) continue;
      const auto p = screen(x, y);
      const auto distance = std::hypot(p.x - mouse.x, p.y - mouse.y);
      if (click && distance < best) { picked = object.box.id; best = distance; }
      const bool focused = case_box || object.box.id == picked;
      const auto color = focused && !object.surface_review ? Selected : native ? ScanDetectionColor : EvidenceColor(object);
      for (std::size_t i = 1; i < object.trail.size(); ++i) {
        const auto& a = object.trail[i - 1];
        const auto& b = object.trail[i];
        draw->AddLine(screen(a[0], a[1]), screen(b[0], b[1]), color, focused ? 2.f : 1.f);
      }
      const auto length = std::max(0.7, object.box.size[0] * .5);
      const auto width = std::max(0.5, object.box.size[1] * .5);
      const auto corners = footprint(x, y, object.heading, length, width);
      draw->AddPolyline(corners.data(), corners.size(), color, ImDrawFlags_Closed, focused ? 3.f : 1.5f);
      if (focused && !object.heading_uncertain && (object.box.label == "car" || object.box.label == "truck" || object.box.label == "bus")) {
        const float dx = -float(std::sin(object.heading)), dy = -float(std::cos(object.heading));
        const float offset = float(length) * factor + 2.f;
        const ImVec2 base{p.x + offset * dx, p.y + offset * dy};
        draw->AddTriangleFilled({base.x + 8 * dx, base.y + 8 * dy}, {base.x - 4 * dy, base.y + 4 * dx},
                                {base.x + 4 * dy, base.y - 4 * dx}, Selected);
      }
      if (focused && object.position_covariance) {
        const auto [major, minor, angle] = PositionContour(*object.position_covariance);
        draw->AddEllipse(p, {float(major) * factor, float(minor) * factor}, IM_COL32(130, 192, 255, 155),
                         -1.5707963268 - angle, 40, 1.3f);
      }
      if (object.velocity && focused) {
        const auto [vx, vy] = *object.velocity;
        draw->AddLine(p, screen(x + vx, y + vy), Selected, 2.f);
      }
      if (focused) for (const auto& sweep : object.sweep_evidence) for (const auto& value : sweep.points) {
        const Eigen::Vector4d point = ego * Eigen::Vector4d(value[0], value[1], value[2], 1.);
        if (visible(point.x(), point.y()))
          draw->AddCircleFilled(screen(point.x(), point.y()), sweep.age_ms == 0. ? 3.8f : 2.8f,
                                SweepReturnColor(sweep.age_ms), 12);
      }
      if (focused) {
        const auto& label = native && object.box.id.rfind("scan-", 0) == 0 ? object.box.label : object.box.id;
        draw->AddText({p.x + 6, p.y - 10}, Selected, label.c_str());
      }
    }
  }
  if (comparison) {
    for (const auto& object : comparison->objects) {
      if (!object_class_.empty() && object.box.label != object_class_) continue;
      const auto& [x, y] = object.ego_xy;
      if (!visible(x, y)) continue;
      const auto corners = footprint(x, y, object.heading, std::max(.7, object.box.size[0] * .5),
                                     std::max(.5, object.box.size[1] * .5));
      for (std::size_t i = 0; i < corners.size(); ++i)
        ComparisonEdge(*draw, corners[i], corners[(i + 1) % corners.size()]);
    }
  }
  if (pedestrian_proposal_ && pedestrian_label_gap_ && pedestrian_label_gap_->camera == shown_channel_) {
    const auto& [x, y, z] = pedestrian_proposal_->center;
    const Eigen::Vector4d point = ego * Eigen::Vector4d(x, y, z, 1.);
    if (visible(point.x(), point.y())) {
      const auto marker = screen(point.x(), point.y());
      draw->AddCircle(marker, 6.f, Fused, 12, 1.8f);
      draw->AddCircleFilled(marker, 1.5f, Fused);
    }
  }
  draw->PopClipRect();
  draw->PopClipRect();
}

void DrivingSensorView::DrawObjects(const SessionFrame& frame, const DrivingFrameResult* prediction, std::string& selected)
{
  if (!prediction) { ImGui::TextDisabled("Object list updates after analysis"); return; }
  const auto visible = std::count_if(prediction->objects.begin(), prediction->objects.end(), [&](const auto& object) {
    return !object.surface_review && (object_class_.empty() || object.box.label == object_class_);
  });
  ImGui::AlignTextToFramePadding(); ImGui::Text("Objects (%td)", visible);
  SameLineIfFits("All classes");
  ImGui::SetNextItemWidth(125.f);
  if (ImGui::BeginCombo("##VisibleObjectClass", object_class_.empty() ? "All classes" : object_class_.c_str())) {
    if (ImGui::Selectable("All classes", object_class_.empty())) object_class_.clear();
    for (const auto* category : {"car", "truck", "bus", "bicycle", "pedestrian"}) {
      if (ImGui::Selectable(category, object_class_ == category)) { object_class_ = category; selected.clear(); }
    }
    ImGui::EndCombo();
  }
  if (details_ && (object_class_.empty() || object_class_ == "pedestrian")) {
    for (std::size_t i = 0; i < prediction->pedestrians.size(); ++i) {
      const auto& candidate = prediction->pedestrians[i];
      const auto& [x, y] = candidate.ego_xy;
      const bool active = detail_index_ == i;
      char label[48];
      std::snprintf(label, sizeof(label), "%s  %.1f m", active ? "Reset view" : "No ID", std::hypot(x, y));
      ImGui::PushID(static_cast<int>(i));
      SameLineIfFits(label);
      ImGui::PushStyleColor(ImGuiCol_Text, DetailColor);
      if (ImGui::SmallButton(label)) {
        selected.clear();
        follow_id_.clear();
        viewport_.Reset();
        detail_index_.reset();
        if (!active) {
          image_boxes_ = true;
          detail_index_ = i;
          Select(frame, candidate.evidence.channel);
        }
      }
      ImGui::PopStyleColor();
      if (candidate.pair_separation)
        ImGui::SetItemTooltip("Two pedestrians %.0f cm apart. No track ID for this detection.\n"
                              "Camera %.0f%% · %zu separate LiDAR returns", 100. * candidate.pair_separation,
                              100. * candidate.evidence.confidence, candidate.returns);
      else ImGui::SetItemTooltip("Pedestrian detection without a track ID. This frame only.\n"
                            "Camera %.0f%% · %zu current LiDAR returns · projected IoU %.2f",
                            100. * candidate.evidence.confidence, candidate.returns, candidate.evidence.overlap);
      ImGui::PopID();
    }
    for (const auto& item : prediction->review_candidates) {
      const auto& id = item.box.id;
      const bool active = selected == id;
      const auto label = (active ? "Hide filtered #" : "Follow filtered #") + id;
      SameLineIfFits(label.c_str());
      if (ImGui::SmallButton(label.c_str())) {
        selected = active ? "" : id;
        follow_id_ = selected;
        viewport_.Reset();
        if (!active) {
          image_boxes_ = true;
          if (const auto* camera = ProjectedCamera(frame, item.box, shown_channel_)) Select(frame, camera->channel);
        }
      }
      ImGui::SetItemTooltip("Review a potential stationary false positive. Excluded from tracking scores.");
    }
  }
  const auto found = std::find_if(prediction->objects.begin(), prediction->objects.end(), [&](const auto& object) {
    return object.box.id == selected;
  });
  if (found != prediction->objects.end()) {
    const auto& object = *found;
    ImGui::TextColored(ImGui::ColorConvertU32ToFloat4(EvidenceColor(object)), "%s #%s · %s",
                       object.box.label.c_str(), object.box.id.c_str(), EvidenceLabel(object));
    if (object.velocity && object.vehicle_motion) {
      const auto& motion = *object.vehicle_motion;
      SameLineIfFits("100.0 m  ·  100.0 km/h  ·  10 scans");
      ImGui::TextDisabled("%.1f m  ·  %.1f km/h  ·  %zu scans", object.distance,
                          std::hypot((*object.velocity)[0], (*object.velocity)[1]) * 3.6, motion.observed);
      if (motion.residual)
        ImGui::SetItemTooltip("Offline speed from %.2f s of LiDAR observations, including nearby frames.\n"
                              "Mean distance between measurements and fitted path %.0f cm.",
                              motion.span, *motion.residual * 100.);
      else
        ImGui::SetItemTooltip("Offline speed from two LiDAR observations %.2f s apart.\n"
                              "Two observations cannot establish acceleration or reveal an outlier.", motion.span);
    } else if (object.velocity) {
      SameLineIfFits(object.velocity_refined ? "100.0 m  ·  100.0 km/h  ·  5 frames" : "100.0 m  ·  100.0 km/h");
      ImGui::TextDisabled("%.1f m  ·  %.1f km/h%s", object.distance,
                          std::hypot((*object.velocity)[0], (*object.velocity)[1]) * 3.6,
                          object.velocity_refined ? "  ·  5 frames" : "");
      if (object.velocity_refined)
        ImGui::SetItemTooltip("Speed from two observations before and after this frame.");
    } else if (!object.surface_review) {
      SameLineIfFits("100.0 m");
      ImGui::TextDisabled("%.1f m", object.distance);
    }
    if (object.standing_link) {
      const auto& link = *object.standing_link;
      ImGui::TextDisabled("ID corrected  ·  Was #%s  ·  %.2f to %.2f m", link.previous.c_str(),
                          link.original_step, link.linked_step);
      ImGui::SetItemTooltip("Step between this frame and the previous scan, before and after pairing.\n%s",
                            link.repeated ? "This position was measured repeatedly in a group of pedestrians."
                                          : "The other pedestrian was repeatedly observed in the same position.");
    }
    if (object.standing_speed && (details_ || object.standing_link)) {
      ImGui::TextDisabled("Speed refit  ·  %zu observations", object.standing_speed);
      ImGui::SetItemTooltip("Speed from measured positions on the corrected path. Predictions do not count.");
    }
    if (object.pedestrian_motion) {
      const auto& fit = *object.pedestrian_motion;
      if (details_ || fit.shift >= .20) {
        ImGui::TextDisabled("Motion fit  ·  %zu hits  ·  %.0f cm shift", fit.observed, fit.shift * 100.);
        ImGui::SetItemTooltip("Original measurement times, excluding predictions. Mean residual %.0f cm.\n%s",
                              fit.residual * 100., object.standing_speed ? "Speed from the corrected path." :
                              fit.velocity ? "Speed from the fitted path." : "Five-frame speed retained.");
      }
    }
    if (object.heading_uncertain) {
      ImGui::TextDisabled("Heading uncertain");
      ImGui::SetItemTooltip("Front and rear could not be distinguished reliably. The original orientation is retained.");
    }
    if (object.heading_review) {
      const auto& review = *object.heading_review;
      const char* cue = review.source == "image" ? "Camera views" : review.source == "shape" ? "LiDAR shape" :
                        review.source == "motion" ? "Travel direction" : "Track consensus";
      ImGui::TextDisabled("Heading corrected  ·  %s", cue);
      ImGui::SetItemTooltip("Changed by %+.0f° across a section with %zu measurements.\n"
                            "The triangle in the top view indicates the estimated front, even when reversing.",
                            review.correction, review.observed);
    }
    if (object.vehicle_relink) {
      const auto& link = *object.vehicle_relink;
      ImGui::TextDisabled("ID recovered  ·  %.1f s gap  ·  %.2f appearance", link.gap, link.similarity);
      if (link.projected_crop) {
        ImGui::SetItemTooltip("%s · %zu LiDAR returns support the projected image crop\n"
                              "New LiDAR box %.2f m from the predicted position", link.channel.c_str(),
                              link.projected_crop->returns, link.residual);
        if (details_ && (shown_channel_ != link.channel || !image_boxes_) && ImGui::SmallButton("Show projected crop")) {
          image_boxes_ = true;
          follow_id_.clear();
          viewport_.Reset();
          Select(frame, link.channel);
        }
      } else {
        ImGui::SetItemTooltip("%s · new LiDAR box %.2f m from the predicted position", link.channel.c_str(), link.residual);
      }
    }
    if (object.vehicle_shape_relink) {
      const auto& link = *object.vehicle_shape_relink;
      ImGui::TextDisabled("ID recovered  ·  LiDAR shape  ·  %.1f s gap", link.gap);
      if (ImGui::BeginItemTooltip()) {
        ImGui::Text("%zu matched returns across %.2f m. Roof profile differs by %.0f cm.",
                    link.pairs, link.span, link.roof_error * 100.);
        ImGui::Text("New LiDAR box %.2f m from the predicted position.", link.residual);
        ImGui::TextUnformatted(link.camera_history ? "Earlier camera observation available" : "LiDAR history");
        if (const auto& velocity = link.velocity) {
          ImGui::Text("Speed after re-link %.2f to %.2f m/s. Center moved %.2f m across the gap.",
                      velocity->before, velocity->after, velocity->displacement);
          ImGui::Text("Pre-gap speed %.2f m/s", velocity->prior_speed);
        }
        ImGui::EndTooltip();
      }
    }
    if (object.vehicle_surface) {
      const auto& surface = *object.vehicle_surface;
      ImGui::TextDisabled("LiDAR range  ·  %zu returns", surface.returns);
      if (ImGui::BeginItemTooltip()) {
        ImGui::Text("%s · %.0f ms before sweep end", surface.channel.c_str(), surface.camera_age_ms);
        ImGui::Text("Median range residual %+.2f m across %.2f m of the vehicle surface.",
                    surface.residual, surface.span);
        if (surface.point_age_ms) {
          ImGui::Text("Matched to the last measured surface after motion compensation.");
          ImGui::Text("Estimated LiDAR return age %.1f ms.", *surface.point_age_ms);
        } else {
          ImGui::TextUnformatted("The tracker updates range using the previous box shape.");
        }
        ImGui::EndTooltip();
      }
    }
    if (object.occlusion_confidence) {
      const auto& score = *object.occlusion_confidence;
      ImGui::TextDisabled("LiDAR occlusion  ·  confidence %.2f", object.confidence);
      ImGui::SetItemTooltip("Equivalent blocked time %.2f s across consecutive scans.\n"
                            "Confidence before the current measurement: %.2f to %.2f.",
                            score.coverage, score.before, score.prior);
    }
    if (object.stationary_relink) {
      const auto& link = *object.stationary_relink;
      const char* reason = link.occlusion_supported ? "LiDAR occlusion" : "Stationary vehicle";
      if (link.height_support) reason = "LiDAR height alignment";
      if (link.weak_support) reason = "Partial LiDAR return";
      ImGui::TextDisabled("ID recovered  ·  %.1f s gap  ·  %s", link.gap, reason);
      if (link.weak_support) {
        ImGui::SetItemTooltip("%zu LiDAR returns supported both the saved footprint and this detection.\n"
                              "Detection score %.2f · %.2f m from the saved footprint.",
                              link.weak_support->shared_returns, link.weak_support->score, link.residual);
      } else if (link.height_support) {
        ImGui::SetItemTooltip("%zu LiDAR returns supported both boxes after aligning a %.2f m height difference.",
                              link.height_support->shared_returns, link.height_support->shift);
      } else if (link.occlusion_supported) {
        ImGui::SetItemTooltip("LiDAR rays were blocked at the older footprint. The returning box matches the last "
                              "direct observation and lies %.2f m from that older footprint.", link.residual);
      } else {
        ImGui::SetItemTooltip("The returning LiDAR detection is %.2f m from the last stationary footprint.", link.residual);
      }
    }
    if (object.vehicle_review) {
      const auto& review = *object.vehicle_review;
      ImGui::TextDisabled("Car to truck  ·  %zu/%zu scans", review.support, review.observed);
      ImGui::SetItemTooltip("Truck received %.0f%% of the weighted image evidence.\n"
                            "One vote per scan, checked against the median 3D dimensions.\n"
                            "Large vans and construction vehicles can be confused with trucks.", 100. * review.share);
    }
    if (object.identity_repair) {
      const auto& info = *object.identity_repair;
      ImGui::TextDisabled("ID corrected  ·  Was #%s  ·  %.1f m jump", object.joined_from.c_str(), info.step);
      ImGui::SetItemTooltip("The previous track switched to an adjacent vehicle.\n"
                            "The original footprint and its continuation overlap by %.0f%%.\n"
                            "Both vehicles were observed together in at least three scans.", 100. * info.overlap);
    } else if (object.parked_link) {
      const auto& link = *object.parked_link;
      ImGui::TextDisabled("Joined from #%s  ·  Parked  ·  %zu/%zu scans", object.joined_from.c_str(),
                          link.blocked + link.surface, link.scans);
      ImGui::SetItemTooltip("Similar parked vehicle footprints on either side of the gap.\n"
                            "%zu blocked scans, %zu scans with surface hits, %zu inconclusive scans.\n"
                            "The ID was linked without adding detections in the gap.",
                            link.blocked, link.surface, link.scans - link.blocked - link.surface);
    } else if (!object.joined_from.empty()) {
      ImGui::TextDisabled("Joined from #%s", object.joined_from.c_str());
      ImGui::SetItemTooltip("Original ID for this part of the trajectory before offline association.");
    }
    if (object.detail_link) {
      ImGui::TextDisabled("Rejoined after %.2f s  ·  %zu hits", object.detail_link->gap_seconds,
                          object.detail_link->observations);
      ImGui::SetItemTooltip("Motion agreed across the gap. This crop has %zu current LiDAR returns.",
                            object.detail_returns);
    } else if (object.detail_extension) {
      const auto& ext = *object.detail_extension;
      ImGui::TextDisabled("%s  ·  %.2f s  ·  %.0f cm from fit", ext.offset_seconds < 0 ? "Earlier hit" : "Later hit",
                          std::abs(ext.offset_seconds), ext.residual_m * 100.);
      const char* source = ext.source == "full" ? "Full view" : ext.source == "pair" ? "Close pair" : "Camera crop";
      ImGui::SetItemTooltip("%s and %zu LiDAR returns. Motion fit uses %zu other measurements.\n"
                            "Time is relative to the nearest measurement, excluding predictions.",
                            source, object.detail_returns, ext.observations);
    } else if (object.pair_separation) {
      ImGui::TextDisabled("Pair  ·  %.0f cm apart  ·  %zu returns",object.pair_separation*100.,object.detail_returns);
      ImGui::SetItemTooltip("Two image detections with separate LiDAR points in the same camera.");
    } else if (object.detail_returns) {
      ImGui::TextDisabled("Native crop  ·  %zu LiDAR returns", object.detail_returns);
      ImGui::SetItemTooltip("An original-resolution camera crop confirms a pedestrian at this position.");
    }
    if (object.temporal_support) {
      const auto& support = *object.temporal_support;
      ImGui::TextDisabled("Detection %.2f  ·  %zu nearby hits avg %.2f", support.measurement, support.observations,
                          support.mean);
      ImGui::SetItemTooltip("A weak 3D measurement retained using stronger observations within 2.1 s.\n"
                            "The original detection score, track ID and position are preserved.");
    }
    if (object.repair_returns) {
      ImGui::TextDisabled("ID gap  ·  %zu points inside", object.repair_returns);
      ImGui::SetItemTooltip("Position estimated across a corrected ID boundary.\n"
                            "Counts LiDAR points inside the box, excluding the roof and road.\n"
                            "The ray test below uses a smaller central region.");
    } else if (object.gap_support == "vehicle") {
      ImGui::TextDisabled("Gap between nearby vehicle positions");
      ImGui::SetItemTooltip("Predicted position adjusted using two LiDAR measurements within 2.1 s.\n"
                            "No detection was added to this frame.");
    } else if (!object.gap_support.empty()) {
      const auto* cue = object.gap_support == "camera" ? "Camera overlap" :
                        object.gap_support == "lidar" ? "LiDAR returns" : "Blocked rays + motion";
      ImGui::TextDisabled("Support  %s", cue);
      ImGui::SetItemTooltip("Estimated between two measurements of the same pedestrian.\n"
                            "Blocked rays require consistent motion on both sides of the gap.");
    }
    if (object.surface_review) {
      const auto& info = *object.surface_review;
      ImGui::TextDisabled("Repeated surface %zu/%zu  ·  Camera %zu/%zu", info.repeated, info.visible,
                          info.camera_support, info.observed);
      ImGui::SetItemTooltip("Visible scans that share returns with at least two other scans.\n"
                            "Camera support counts even weak matches. A stationary person could be filtered.");
    }
    if (details_ && object.vehicle_shape) {
      const auto& size = object.box.size;
      const auto& estimate = *object.vehicle_shape;
      ImGui::TextDisabled("Box %.1f × %.1f × %.1f m  ·  %zu scans", size[0], size[1], size[2], estimate.observed);
      ImGui::SetItemTooltip("Length, width, height from recorded LiDAR observations.\n"
                            "%s · center shifted %.0f cm", estimate.stationary ? "Stationary estimate" : "View alignment",
                            100. * estimate.shift);
    }
    if (object.position_covariance) {
      const auto contour = PositionContour(*object.position_covariance);
      SameLineIfFits("EKF 95% · 00.00 × 00.00 m");
      ImGui::TextDisabled("EKF 95%% · %.2f × %.2f m", 2. * contour[0], 2. * contour[1]);
      ImGui::SetItemTooltip("Full axis lengths of the horizontal Gaussian confidence contour.");
    }
    if (object.rays) {
      const auto& rays = *object.rays;
      if (!rays.surface && !rays.blocked && !rays.through) ImGui::TextDisabled("No rays through the box core");
      else ImGui::TextDisabled("Rays  %zu hit  ·  %zu blocked  ·  %zu through", rays.surface, rays.blocked, rays.through);
      ImGui::SetItemTooltip("Current sweep only. Counts returns on, before and beyond the tracked box.\n"
                            "Rays near the edges are excluded. A blocked ray cannot rule out an object.");
    }
    if (details_) {
      if (object.mask_depth) DrawMaskDepthEvidence(*object.mask_depth);
      for (const auto& support : object.frustum_evidence) {
        if (support.channel != shown_channel_) continue;
        const char* method = support.method == "mask" ? "Mask + 3D cluster" :
                             support.method == "sparse_mask" ? "Mask + earlier LiDAR" :
                             support.method == "box_fallback" ? "Box fallback" : "Box frustum";
        ImGui::TextDisabled("%s  ·  %zu kept  ·  %zu excluded", method, support.selected_count, support.rejected_count);
        ImGui::SetItemTooltip("Sampled returns in the camera view. Cyan is kept and gray is excluded.\n"
                             "Counts refer to non-ground returns in the projected 2D box.");
      }
    }
    const auto& evidence = object.evidence;
    if (!evidence.empty()) {
      for (const auto& hit : evidence) {
        const auto camera = std::find_if(frame.cameras.begin(), frame.cameras.end(), [&](const auto& stream) {
          return stream.channel == hit.channel;
        });
        if (camera == frame.cameras.end()) continue;
        ImGui::PushID(hit.channel.c_str());
        if (ImGui::SmallButton(CameraName(*camera))) {
          image_boxes_ = true;
          follow_id_.clear();
          viewport_.Reset();
          Select(frame, hit.channel);
        }
        if (object.sparse_probability)
          ImGui::SetItemTooltip("Camera %.0f%% · %zu LiDAR returns · sparse recovery score %.2f",
                                hit.confidence * 100., object.frustum_returns, *object.sparse_probability);
        else if (object.mask_depth)
          ImGui::SetItemTooltip("Camera %.0f%% · %zu current LiDAR returns · %zu earlier",
                                hit.confidence * 100., object.mask_depth->current, object.mask_depth->earlier);
        else if (object.frustum) ImGui::SetItemTooltip("Camera confidence %.0f%% · estimated 3D extent from %zu LiDAR returns",
                                                hit.confidence * 100., object.frustum_returns);
        else ImGui::SetItemTooltip("Camera confidence %.0f%% · projected IoU %.2f", hit.confidence * 100., hit.overlap);
        ImGui::PopID();
        ImGui::SameLine();
      }
      ImGui::Dummy({0.f, ImGui::GetTextLineHeight()});
    } else if (const auto* camera = ProjectedCamera(frame, object.box, shown_channel_)) {
      if (camera->channel != shown_channel_ || !image_boxes_ || (viewport_.IsZoomed() && follow_id_.empty())) {
        const auto label = std::string("Show in ") + CameraName(*camera);
        if (ImGui::SmallButton(label.c_str())) {
          image_boxes_ = true;
          follow_id_.clear();
          viewport_.Reset();
          Select(frame, camera->channel);
        }
        ImGui::SetItemTooltip("Projected 3D position only. No matched camera detection in this frame.");
      }
    }
  } else if (!selected.empty()) {
    ImGui::TextDisabled("No result for track #%s in this frame", selected.c_str());
  }
  if (!ImGui::BeginTable("##DrivingObjects", 3, ImGuiTableFlags_RowBg | ImGuiTableFlags_ScrollY |
                        ImGuiTableFlags_BordersInnerH | ImGuiTableFlags_SizingStretchSame)) return;
  ImGui::TableSetupScrollFreeze(0, 1);
  ImGui::TableSetupColumn("Object", ImGuiTableColumnFlags_WidthStretch, 1.3f);
  ImGui::TableSetupColumn("Range", ImGuiTableColumnFlags_WidthStretch, .8f);
  ImGui::TableSetupColumn("Evidence", ImGuiTableColumnFlags_WidthStretch, 1.f);
  ImGui::TableHeadersRow();
  for (const auto& object : prediction->objects) {
    if (object.surface_review || (!object_class_.empty() && object.box.label != object_class_)) continue;
    ImGui::PushID(object.box.id.c_str());
    ImGui::TableNextRow();
    ImGui::TableNextColumn();
    const auto label = object.box.label + " #" + object.box.id;
    if (ImGui::Selectable(label.c_str(), selected == object.box.id, ImGuiSelectableFlags_SpanAllColumns)) selected = object.box.id;
    ImGui::TableNextColumn(); ImGui::Text("%.1f m", object.distance);
    ImGui::TableNextColumn();
    ImGui::TextColored(ImGui::ColorConvertU32ToFloat4(EvidenceColor(object)), "%s", EvidenceLabel(object));
    if (object.interpolated)
      ImGui::SetItemTooltip("Estimated between two observations using later frames.");
    else if (object.backfilled)
      ImGui::SetItemTooltip("An earlier detection confirmed by a later observation.");
    else if (object.detail_link)
      ImGui::SetItemTooltip("Reconnected to this ID after %.2f s using %zu consecutive camera and LiDAR measurements.",
                            object.detail_link->gap_seconds, object.detail_link->observations);
    else if (object.detail_extension)
      ImGui::SetItemTooltip("Track extended by one measured frame. Position is %.0f cm from the fit over %zu hits.",
                            object.detail_extension->residual_m * 100., object.detail_extension->observations);
    else if (object.pair_separation)
      ImGui::SetItemTooltip("Two pedestrians %.0f cm apart · %zu separate LiDAR returns",
                            100. * object.pair_separation, object.detail_returns);
    else if (object.detail_returns)
      ImGui::SetItemTooltip("Native camera crop and %zu current LiDAR returns.", object.detail_returns);
    else if (object.vehicle_surface)
      ImGui::SetItemTooltip("Range measured with the camera and %zu LiDAR returns.", object.vehicle_surface->returns);
    else if (object.previous_sweep && !object.coasting)
      ImGui::SetItemTooltip("Updated using the current and previous scans. Ray counts use only the current scan.");
    else if (object.sparse_probability)
      ImGui::SetItemTooltip("Camera-guided recovery from %zu LiDAR returns. Select to inspect the rays.", object.frustum_returns);
    else if (object.mask_depth)
      ImGui::SetItemTooltip("Mask-guided depth from %zu current LiDAR returns. Select to inspect the sensor support.",
                            object.mask_depth->current);
    ImGui::PopID();
  }
  ImGui::EndTable();
}

void DrivingSensorView::SetSensors(bool camera, bool lidar)
{
  has_camera_ = camera;
  has_lidar_ = lidar;
  layout_ = camera && lidar ? SplitLayout : camera ? CameraLayout : LidarLayout;
  cloud_view_.Set3D(lidar && !camera);
  if (!camera) cloud_view_.RemoveCameraColors();
}

float DrivingSensorView::PreferredDockedCanvasWidth() const
{
  const float font = ImGui::GetFontSize();
  const float tools = tool_tab_ == ToolTab::Closed ? 5.5f * font : 15.f * font;
  const float views = layout_ == SplitLayout || IsScene3D() ? (map_output_ ? 46.f : 40.f) * font : 29.f * font;
  return views + tools;
}

void DrivingSensorView::DrawLayoutControls(const SessionFrame& frame)
{
  if (has_camera_ && has_lidar_) {
    const bool gallery = GalleryVisible(), rgb = CameraColorsVisible();
    const auto padding = ImGui::GetStyle().FramePadding.x * 2.f;
    const auto arrow = ImGui::GetFrameHeight();
    const auto width = ImGui::CalcTextSize("Camera + LiDAR").x + padding + arrow + 4.f;
    ImGui::SetNextItemWidth(std::min(width, ImGui::GetContentRegionAvail().x));
    constexpr const char* layouts[]{"Camera + LiDAR", "Camera only", "LiDAR only", "Scene 3D"};
    const char* label = map_output_ ? (layout_ == LidarLayout ? "Map only" : "Camera + Map") : layouts[layout_];
    if (ImGui::BeginCombo("##PanelLayout", label)) {
      for (int item = 0; item < IM_ARRAYSIZE(layouts); ++item) {
        if (ImGui::Selectable(layouts[item], !map_output_ && layout_ == item)) {
          layout_ = item;
          show_map_ = map_output_ = false;
          if (tool_tab_ == ToolTab::Map) tool_tab_ = ToolTab::Closed;
          if (gallery != GalleryVisible() || rgb != CameraColorsVisible()) Select(frame);
        }
      }
      ImGui::EndCombo();
    }
    ImGui::SetItemTooltip("Change the view at the current frame. Scene 3D includes both sensor views.");
  }
}

void DrivingSensorView::DrawSensorTools(const SessionFrame& frame, std::size_t index,
                                       const std::filesystem::path& export_root, bool sensors_only, DrivingLiveLidar* live,
                                       const SceneMapPanels* mapping)
{
  const bool camera = has_camera_ && (sensors_only || layout_ != LidarLayout);
  const bool lidar = has_lidar_ && (sensors_only || layout_ != CameraLayout);
  if ((tool_tab_ == ToolTab::Camera && !camera) || (tool_tab_ == ToolTab::LiDAR && !lidar) ||
      (tool_tab_ == ToolTab::Map && !mapping && !sensors_only)) {
    if (tool_tab_ == ToolTab::LiDAR) cloud_view_.EndPointerTools();
    tool_tab_ = ToolTab::Closed;
  }
  if (!camera && !lidar && !live) return;

  const auto& style = ImGui::GetStyle();
  const auto room = ImGui::GetContentRegionAvail();
  const bool expanded = tool_tab_ != ToolTab::Closed && (tool_tab_ != ToolTab::Map || mapping);
  const ImVec2 padding = expanded ? style.WindowPadding : ImVec2{6.f, 7.f};
  const float tab_padding = std::min(expanded ? 3.f : 7.f, style.FramePadding.x);
  const float rail = ImGui::CalcTextSize("Camera").x + 2.f * (7.f + padding.x) + 2.f;
  const float divider = std::max(10.f, style.ItemSpacing.x);
  const float available = room.x - divider;
  const float min_width = std::max(mapping ? 240.f : 224.f, ImGui::GetFontSize() * (mapping ? 15.f : 14.f));
  const float canvas_minimum = (camera && lidar ? 34.f : 17.f) * ImGui::GetFontSize();
  const float max_width = std::min(ImGui::GetFontSize() * 22.f, available - canvas_minimum);
  const bool beside = !sensors_only && (expanded ? max_width >= min_width : available >= rail + canvas_minimum);
  const float preferred = tools_fraction_ ? *tools_fraction_ * available : ImGui::GetFontSize() * 15.f;
  const float width = expanded && beside ? std::floor(std::clamp(preferred, min_width, max_width)) : rail;
  const float tab_height = ImGui::GetFrameHeight() + 2.f * padding.y + 2.f;
  const float height = expanded ? std::max(tab_height, std::min(240.f, room.y * .36f)) : tab_height;
  ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, padding);
  constexpr auto fixed_header = ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse;
  const bool visible = ImGui::BeginChild("##SensorToolPanel", beside ? ImVec2{width, 0.f} : ImVec2{0.f, height},
                                         ImGuiChildFlags_Borders, fixed_header);
  if (visible) {
    const float available = ImGui::GetContentRegionAvail().x;
    const float tab_width = !expanded && beside ? available : 0.f;
    const auto switch_tab = [&](ToolTab tab) {
      if (tool_tab_ == ToolTab::LiDAR) cloud_view_.EndPointerTools();
      if (tab == ToolTab::Map) OpenMapTools(frame);
      else if (tab == ToolTab::LiDAR) OpenLidarTools(&frame);
      else tool_tab_ = tab;
    };
    ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, {tab_padding, style.FramePadding.y});
    if (expanded) ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, {4.f, style.ItemSpacing.y});
    bool has_tab = false;
    const auto draw_tab = [&](ToolTab tab, const char* label, const char* tooltip) {
      if (has_tab && (expanded || !beside)) ImGui::SameLine();
      has_tab = true;
      const bool active = tool_tab_ == tab;
      if (active) ImGui::PushStyleColor(ImGuiCol_Button, ImGui::GetStyleColorVec4(ImGuiCol_HeaderActive));
      const bool clicked = ImGui::Button(label, {tab_width, 0.f});
      if (active) ImGui::PopStyleColor();
      ImGui::SetItemTooltip("%s", active ? "Click again to collapse the tools." : tooltip);
      if (clicked) switch_tab(active ? ToolTab::Closed : tab);
    };
    if (camera) draw_tab(ToolTab::Camera, "Camera", "Open camera tools.");
    if (lidar || (show_map_ && mapping)) draw_tab(ToolTab::LiDAR, "LiDAR", "Show the current scan and point cloud tools.");
    if (mapping) draw_tab(ToolTab::Map, "Map", "Show the map and mapping controls.");
    if (live) draw_tab(ToolTab::Live, "Live", "Connect or record a LiDAR sensor.");
    if (expanded) {
      ImGui::SameLine();
      if (ImGui::ArrowButton("##CollapseSensorTools", ImGuiDir_Left)) switch_tab(ToolTab::Closed);
      ImGui::SetItemTooltip("Collapse sensor tools.");
    }
    ImGui::PopStyleVar(expanded ? 2 : 1);
    if (expanded && tool_tab_ != ToolTab::Closed) {
      ImGui::Separator();
      if (tool_tab_ == ToolTab::LiDAR) DrawLidarToolSidebar(frame, index, export_root);
      else if (tool_tab_ == ToolTab::Map && mapping) {
        if (ImGui::BeginChild("##MappingControls", {0.f, 0.f})) mapping->settings();
        ImGui::EndChild();
      }
      else {
        const char* id = tool_tab_ == ToolTab::Camera ? "##CameraControls" : "##LiveControls";
        if (ImGui::BeginChild(id, {0.f, 0.f})) {
          if (tool_tab_ == ToolTab::Camera) DrawCameraToolSidebar(frame);
          else if (live) live->DrawControls(export_root.empty() ? std::filesystem::path{} :
                                            export_root.parent_path() / "live-recordings");
        }
        ImGui::EndChild();
      }
    }
  }
  ImGui::EndChild();
  ImGui::PopStyleVar();
  if (beside && expanded) {
    ImGui::SameLine(0.f, 0.f);
    DrawPaneDivider("##SensorToolsDivider", {divider, room.y}, PaneAxis::Width, width, available,
                    min_width, max_width, tools_fraction_);
    ImGui::SameLine(0.f, 0.f);
  } else if (beside) ImGui::SameLine();
}

void DrivingSensorView::DrawCameraToolSidebar(const SessionFrame& frame)
{
  if (camera_gallery_) {
    ImGui::TextWrapped("Select a camera tile to process its image.");
    return;
  }
  if (camera_ >= frame.cameras.size()) {
    ImGui::TextDisabled("No camera image");
    return;
  }
  const auto& camera = frame.cameras[camera_];
  camera_tools_.DrawControls(frame, camera, previous_frame_);
  if (!has_lidar_ || !camera.geometry) return;
  ImGui::SeparatorText("Overlays");
  if (HasDrivingScan(frame)) {
    const bool changed = ImGui::Checkbox("LiDAR on image", &image_points_);
    ImGui::SetItemTooltip("Show projected LiDAR returns. Colors encode range from the LiDAR origin.");
    if (changed && image_points_) Select(frame);
  }
  ImGui::Checkbox("Model boxes", &image_boxes_);
  ImGui::SetItemTooltip("Show boxes from the selected Scene analysis or comparison.");
}

void DrivingSensorView::DrawLidarToolSidebar(const SessionFrame& frame, std::size_t index,
                                             const std::filesystem::path& export_root)
{
  const auto& style = ImGui::GetStyle();
  const float width = std::floor((ImGui::GetContentRegionAvail().x - 2.f * style.ItemSpacing.x) / 3.f);
  ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, {5.f, style.FramePadding.y});
  for (const auto& [tool, label] : {std::pair{LidarTool::View, "View"}, {LidarTool::Ground, "Ground"},
                                   {LidarTool::Objects, "Objects"}}) {
    if (tool != LidarTool::View) ImGui::SameLine();
    const bool active = lidar_tool_ == tool;
    if (active) ImGui::PushStyleColor(ImGuiCol_Button, ImGui::GetStyleColorVec4(ImGuiCol_HeaderActive));
    if (ImGui::Button(label, {std::max(1.f, width), 0.f}) && !active) {
      lidar_tool_ = tool;
      cloud_view_.EndPointerTools();
    }
    if (active) ImGui::PopStyleColor();
  }
  ImGui::PopStyleVar();
  ImGui::Separator();
  const char* id = lidar_tool_ == LidarTool::View ? "##LidarViewControls" :
                   lidar_tool_ == LidarTool::Ground ? "##LidarGroundControls" : "##LidarObjectControls";
  const bool visible = ImGui::BeginChild(id, {0.f, 0.f});
  struct EndChild { ~EndChild() { ImGui::EndChild(); } } end_controls;
  if (!visible) return;
  if (lidar_tool_ == LidarTool::View) {
    if (cloud_view_.DrawInspectButton()) points_ = true;
    cloud_view_.DrawPointReadout();
    if (ImGui::CollapsingHeader("Display", ImGuiTreeNodeFlags_DefaultOpen)) {
      const bool was_rgb = cloud_view_.UsesCameraRgb();
      cloud_view_.DrawViewControls(has_camera_, Loading());
      if (!was_rgb && cloud_view_.UsesCameraRgb()) Select(frame);
      if (!cloud_view_.Is3D()) {
        ImGui::Checkbox("Points", &points_);
        if (!cloud_view_.IsPanoramic() && !map_file_.empty()) {
          SameLineIfFits("HD map");
          ImGui::Checkbox("HD map", &show_road_map_);
          ImGui::SetItemTooltip("Draw lane edges, road dividers, crossings and drivable boundaries from the official map.");
          if (show_road_map_ && (!map_error_.empty() || !road_map_ || !frame.world_from_ego))
            ImGui::TextWrapped("%s", !map_error_.empty() ? map_error_.c_str() : !road_map_ ? "Loading HD map…" : "No ego pose for map alignment");
        }
      }
    }
    const bool roi_open = ImGui::CollapsingHeader("ROI");
    if (roi_tools_open_ && !roi_open) cloud_view_.EndPointerTools();
    roi_tools_open_ = roi_open;
    if (roi_open) cloud_view_.DrawRoiControls(frame, index, scan_, export_root, frame.dataset == "live_lidar");
    if (ImGui::CollapsingHeader("Alignment") && imu_.DrawControls() && !cloud_view_.IsPanoramic()) {
      cloud_view_.EndPointerTools();
      cloud_view_.Set3D(true);
    }
  } else if (lidar_tool_ == LidarTool::Ground) {
    cloud_view_.DrawGroundControls();
  } else {
    DrawLidarDetectionControls();
    ImGui::SeparatorText("Clustering");
    cloud_view_.DrawClusterControls();
  }
}

void DrivingSensorView::RestartLidarDetector(bool enabled)
{
  lidar_options_.enabled = enabled;
  submitted_scan_.reset();
  raw_lidar_result_.reset();
  lidar_result_.reset();
  lidar_tracker_.reset();
  lidar_tracking_scene_.clear();
  lidar_detection_error_.clear();
  lidar_selection_.clear();
  lidar_setup_.reset();
  if (enabled) {
    if (!lidar_detector_) lidar_detector_ = std::make_unique<lidar_viewer::LearnedDetector>();
    lidar_detector_->Start(lidar_viewer::ProjectResourcePath("python"), lidar_options_.model, lidar_options_.cpu_threads);
  } else {
    lidar_detector_.reset();
  }
}

void DrivingSensorView::DrawLidarDetectionControls()
{
  bool enabled = lidar_options_.enabled;
  if (ImGui::Checkbox("Model detection", &enabled)) RestartLidarDetector(enabled);
  ImGui::SetItemTooltip("Run on the full current scan. Playback waits for each LiDAR model result.");
  const auto model = std::find_if(SessionDetectorModels.begin(), SessionDetectorModels.end(), [&](const auto& item) {
    return item.id == lidar_options_.model;
  });
  ImGui::SetNextItemWidth(-1.f);
  if (ImGui::BeginCombo("##LidarModel", model->name)) {
    for (const auto& item : SessionDetectorModels) {
      if (ImGui::Selectable(item.name, item.id == lidar_options_.model) && item.id != lidar_options_.model) {
        lidar_options_.model = item.id;
        const std::string_view id = item.id;
        lidar_options_.min_confidence = id == "transfusion" ? .25f :
                                        (id == "tiny" || id == "sigma" || id == "short_range_v4") ? .35f : .50f;
        if (enabled) RestartLidarDetector(true);
      }
    }
    ImGui::EndCombo();
  }
  if (!lidar_detector_) return;
  const auto status = lidar_detector_->Status();
  if (!status.configured) {
    const auto progress = lidar_setup_ ? lidar_setup_->Progress() : lidar_viewer::DetectorSetupProgress{};
    if (progress.Active()) {
      ImGui::TextWrapped("%s", progress.message.c_str());
      if (ImGui::SmallButton("Cancel installation")) lidar_setup_->Cancel();
    } else {
      if (!progress.error.empty()) ImGui::TextWrapped("%s", progress.error.c_str());
      if (ImGui::SmallButton("Install model")) {
        if (!lidar_setup_) lidar_setup_ = std::make_unique<lidar_viewer::DetectorSetup>(PythonExecutable());
        lidar_setup_->Start(lidar_viewer::ProjectResourcePath("python"),
                            lidar_viewer::ProjectResourcePath("tools/setup_detector.py"), lidar_options_.model);
      }
    }
  } else if (!status.ready || status.failed) {
    ImGui::TextWrapped("%s", status.message.c_str());
    if (status.failed && ImGui::SmallButton("Retry model")) RestartLidarDetector(true);
  } else if (!lidar_detection_error_.empty()) ImGui::TextWrapped("%s", lidar_detection_error_.c_str());
  else if (lidar_result_ && raw_lidar_result_ && submitted_scan_ == scan_) {
    ImGui::TextDisabled("%zu / %zu boxes · %.0f ms", lidar_result_->objects.size(),
                        raw_lidar_result_->detections.size(), lidar_result_->processing_ms);
    ImGui::SetItemTooltip("%s · shown / candidates", status.provider == "CUDAExecutionProvider" ? "CUDA GPU" : "CPU");
    if (!lidar_selection_.empty()) {
      const auto& objects = lidar_result_->objects;
      const auto found = std::find_if(objects.begin(), objects.end(), [&](const auto& object) {
        return object.box.id == lidar_selection_;
      });
      if (found != objects.end()) ImGui::Text("%s · score %.2f", found->box.label.c_str(), found->confidence);
    }
  } else ImGui::TextDisabled("Waiting for current scan");
  if (!ImGui::TreeNode("Model settings")) return;
  ImGui::SetNextItemWidth(-1.f);
  if (ImGui::SliderFloat("##LidarMinScore", &lidar_options_.min_confidence, .10f, 1.f, "Min score %.2f",
                         ImGuiSliderFlags_AlwaysClamp)) lidar_result_.reset();
  if (ImGui::TreeNode("Targets")) {
    if (ImGui::BeginTable("##LidarClasses", 2, ImGuiTableFlags_SizingStretchSame)) {
      for (const int id : {3, 4, 0, 2, 1}) {
        ImGui::TableNextColumn();
        const auto bit = 1u << id;
        bool chosen = (lidar_options_.classes & bit) != 0;
        if (ImGui::Checkbox(lidar_viewer::algorithms::DetectionClassName(id), &chosen)) {
          lidar_options_.classes ^= bit;
          lidar_result_.reset();
        }
      }
      ImGui::EndTable();
    }
    ImGui::TreePop();
  }
  if (ImGui::TreeNode("Inference settings")) {
    ImGui::SetNextItemWidth(-1.f);
    ImGui::SliderInt("##LidarThreads", &lidar_options_.cpu_threads, 0, 64,
                     lidar_options_.cpu_threads == 0 ? "Auto threads" : "%d CPU threads", ImGuiSliderFlags_AlwaysClamp);
    if (ImGui::IsItemDeactivatedAfterEdit()) RestartLidarDetector(true);
    ImGui::TreePop();
  }
  if (ImGui::TreeNode("Tracking")) {
    if (ImGui::Checkbox("Track IDs", &lidar_tracking_.enabled)) {
      lidar_tracker_.reset();
      lidar_selection_.clear();
      lidar_result_.reset();
      if (lidar_tracking_.enabled) submitted_scan_.reset();
    }
    ImGui::SetItemTooltip("Use previous completed scans from this recording. Speeds are relative to the sensor.");
    if (lidar_tracking_.enabled) {
      ImGui::SetNextItemWidth(-1.f);
      ImGui::SliderFloat("##LidarTrackHold", &lidar_tracking_.max_missed_s, .1f, 2.f, "Keep ID %.1f s",
                         ImGuiSliderFlags_AlwaysClamp);
      ImGui::SetNextItemWidth(-1.f);
      ImGui::SliderInt("##LidarTrackHits", &lidar_tracking_.confirmation_hits, 1, 10, "Confirm at %d hits",
                       ImGuiSliderFlags_AlwaysClamp);
      if (ImGui::Checkbox("Motion trails", &lidar_tracking_.show_trails)) lidar_result_.reset();
      if (ImGui::Checkbox("Speed vector", &lidar_tracking_.show_speed)) lidar_result_.reset();
      if (ImGui::SmallButton("Reset tracks")) {
        if (lidar_tracker_) lidar_tracker_->Reset();
        lidar_result_.reset();
        lidar_selection_.clear();
      }
      if (lidar_tracker_) {
        const auto& stats = lidar_tracker_->Stats();
        ImGui::TextDisabled("%zu confirmed · %zu new", stats.confirmed, stats.tentative);
      }
    }
    ImGui::TreePop();
  }
  ImGui::TreePop();
}

void DrivingSensorView::DrawDetailControls()
{
  ImGui::Checkbox("Sensor details", &details_);
  ImGui::SetItemTooltip("Show projection controls, timing and filtered-track evidence in the sensor views.");
  if (layout_ == SplitLayout) {
    ImGui::Checkbox("Keep object list open", &keep_object_list_);
    ImGui::SetItemTooltip("In split view the object list also opens when you select an object.");
  }
}

void DrivingSensorView::FocusReference(std::string_view id)
{
  reference_focus_ = id;
  select_reference_view_ = !id.empty();
}

void DrivingSensorView::FocusDetectionCase(DetectionCaseFocus focus)
{
  detection_focus_ = std::move(focus);
  if (has_camera_ && has_lidar_ && (layout_ == CameraLayout || layout_ == LidarLayout)) layout_ = SplitLayout;
  follow_id_.clear();
  detail_index_.reset();
  viewport_.Reset();
}

void DrivingSensorView::FocusPedestrianLabelGap(const DrivingPedestrianLabelGap* gap)
{
  if (pedestrian_label_gap_ || gap) viewport_.Reset();
  pedestrian_proposal_.reset();
  if (!gap) {
    pedestrian_label_gap_.reset();
    zoom_to_pedestrian_gap_ = false;
    return;
  }
  pedestrian_label_gap_ = *gap;
  zoom_to_pedestrian_gap_ = true;
  layout_ = 0;
  follow_id_.clear();
  detail_index_.reset();
}

void DrivingSensorView::ShowPedestrianProposal(const ReviewBox& box)
{
  pedestrian_proposal_ = box;
}

void DrivingSensorView::Draw(const PreparedSession& session, std::size_t index, const DrivingFrameResult* prediction, std::string& selected,
                              const std::vector<ReviewBox>* reference, const DrivingFrameResult* comparison,
                              const std::filesystem::path& export_root, const RoadObservation* road, const SessionFrame* previous,
                              const AlpamayoPlan* plan, bool sensors_only, DrivingLiveLidar* live,
                              const SceneMapPanels* mapping)
{
  const auto& frame = session.frames.at(index);
  if (frame.capture) imu_.UseFrame(capture_imu_);
  else imu_.UpdateRecording(frame);
  previous_frame_ = previous;
  if (!selected.empty()) {
    FocusReference();
    if (pedestrian_label_gap_) FocusPedestrianLabelGap();
  }
  if (reference && select_reference_view_) {
    select_reference_view_ = false;
    const auto label = std::find_if(reference->begin(), reference->end(), [&](const auto& box) { return box.id == reference_focus_; });
    if (label != reference->end()) {
      follow_id_.clear();
      viewport_.Reset();
      const auto target = BestProjectedView(frame, *label, shown_channel_);
      if (target.camera) Select(frame, target.camera->channel);
    }
  }
  if (pedestrian_label_gap_ && camera_gallery_) Select(frame, pedestrian_label_gap_->camera);
  // Display a filtered track only during explicit inspection. Keep model
  // outputs and object counts unchanged for evaluation and comparisons.
  if (detail_index_ && (!prediction || *detail_index_ >= prediction->pedestrians.size() || !selected.empty() ||
      !details_ || (!object_class_.empty() && object_class_ != "pedestrian"))) {
    detail_index_.reset();
    viewport_.Reset();
  }
  std::optional<DrivingFrameResult> review;
  if (prediction && !selected.empty()) {
    for (const auto& item : prediction->review_candidates) if (item.box.id == selected) {
      if (!details_) selected.clear();
      else {
        review = *prediction;
        review->objects.push_back(item);
        prediction = &*review;
      }
      break;
    }
  }
  const auto ego = EgoFromLidar(frame);
  DrawSensorTools(frame, index, export_root, sensors_only, live, mapping);
  const bool map_visible = mapping && show_map_ && mapping->has_output();
  if (!sensors_only) map_output_ = map_visible;
  const bool visible = ImGui::BeginChild("##SceneSensorCanvas", {0.f, 0.f});
  struct EndChild { ~EndChild() { ImGui::EndChild(); } } end_canvas;
  if (!visible) return;
  UpdateGroundEstimate(ego);
  const double ground = ground_.value_or(frame.detector_from_lidar ? ego(2, 3) - frame.detector_from_lidar->at(11) : 0.);
  const auto camera_pane = [&](float width, float height) {
    if (ImGui::BeginChild("##DrivingCamera", {width, height}, ImGuiChildFlags_Borders))
      DrawCamera(frame, prediction, selected, reference, comparison, true, road);
    ImGui::EndChild();
  };
  const auto lidar_pane = [&](float height, float width = 0.f) {
    if (ImGui::BeginChild(map_visible ? "##MappingCanvas" : "##DrivingTop", {width, height}, ImGuiChildFlags_Borders)) {
      if (map_visible) mapping->canvas();
      else DrawMap(frame, index, ego, prediction, selected, reference, comparison, road, ground);
    }
    ImGui::EndChild();
  };
  const auto scene_pane = [&](float height) {
    if (ImGui::BeginChild("##SceneObjects3D", {0.f, height}, ImGuiChildFlags_Borders)) {
      const char* map_status = map_file_.empty() ? "" : !map_error_.empty() ? "HD map unavailable" :
                               !road_map_ ? "Loading HD map…" : "";
      const bool same_image = texture_.handle && road && road->channel == shown_channel_ && frame.scene == scene_ && frame.token == token_ &&
                              camera_ < frame.cameras.size() && frame.cameras[camera_].image == image_path_;
      scene_view_.Draw(session, index, prediction, selected, reference, comparison,
                       road_map_ ? &*road_map_ : nullptr, map_status, road, same_image ? &texture_ : nullptr, ground,
                       plan, detection_focus_ ? &*detection_focus_ : nullptr);
    }
    ImGui::EndChild();
  };
  const auto& style = ImGui::GetStyle();
  const float divider = std::max(10.f, style.ItemSpacing.x);
  const auto stack_sensors = [&](float height) {
    constexpr float handle = 8.f;
    const float available = std::max(2.f, height - handle - 2.f * style.ItemSpacing.y);
    const float minimum = std::min(available * .5f, ImGui::GetFrameHeight() * 3.3f);
    const float camera_height = std::floor(std::clamp(available * stack_fraction_.value_or(.5f),
                                                      minimum, available - minimum));
    camera_pane(0.f, std::max(1.f, camera_height));
    DrawPaneDivider("##SensorHeightDivider", {ImGui::GetContentRegionAvail().x, handle}, PaneAxis::Height,
                    camera_height, available, minimum, available - minimum, stack_fraction_);
    lidar_pane(std::max(1.f, available - camera_height));
  };
  if (sensors_only) {
    if (has_camera_ && has_lidar_) stack_sensors(ImGui::GetContentRegionAvail().y);
    else if (has_camera_) camera_pane(0.f, 0.f);
    else if (has_lidar_) lidar_pane(0.f);
    return;
  }
  if (layout_ == CameraLayout) { camera_pane(0.f, 0.f); return; }
  if (layout_ == LidarLayout) { lidar_pane(0.f); return; }

  const auto area = ImGui::GetContentRegionAvail();
  const float minimum = std::max(218.f, 14.f * ImGui::GetFontSize());
  const float lidar_minimum = map_visible ? std::max(320.f, 21.f * ImGui::GetFontSize()) : minimum;
  const float width = area.x - divider;
  const bool wide = width >= minimum + lidar_minimum;
  if (IsScene3D()) {
    if (wide && width >= 620.f) {
      const float side = std::floor(std::clamp(width * context_fraction_.value_or(.34f), minimum, width - minimum));
      if (ImGui::BeginChild("##SceneSensorContext", {side, 0.f})) stack_sensors(ImGui::GetContentRegionAvail().y);
      ImGui::EndChild();
      ImGui::SameLine(0.f, 0.f);
      DrawPaneDivider("##SceneContextDivider", {divider, area.y}, PaneAxis::Width, side, width, minimum,
                      width - minimum, context_fraction_);
      ImGui::SameLine(0.f, 0.f);
      scene_pane(0.f);
    } else {
      const float height = std::max(2.f, area.y - style.ItemSpacing.y);
      const float scene_height = std::floor(height * .52f);
      scene_pane(std::max(1.f, scene_height));
      const float sensor_height = height - scene_height;
      if (area.x >= 2.f * minimum) {
        camera_pane(std::floor((area.x - style.ItemSpacing.x) * .5f), sensor_height);
        ImGui::SameLine();
        lidar_pane(sensor_height);
      } else stack_sensors(sensor_height);
    }
    return;
  }
  const bool objects = !map_visible && !detection_focus_ && prediction && area.y >= 230.f &&
                       (keep_object_list_ || !selected.empty() || detail_index_);
  const auto object_list = [&](float height) {
    if (ImGui::BeginChild("##DrivingList", {0.f, height}, ImGuiChildFlags_Borders))
      DrawObjects(frame, prediction, selected);
    ImGui::EndChild();
  };
  if (!wide) {
    const float objects_height = objects ? std::min(150.f, area.y * .28f) : 0.f;
    stack_sensors(area.y - (objects ? objects_height + style.ItemSpacing.y : 0.f));
    if (objects) object_list(objects_height);
    return;
  }

  float aspect = 4.f / 3.f;
  if (camera_ < frame.cameras.size() && frame.cameras[camera_].geometry) {
    const auto size = frame.cameras[camera_].geometry->image_size;
    if (size[0] > 0 && size[1] > 0) aspect = std::clamp(float(size[0]) / size[1], .5f, 2.2f);
  }
  if (camera_gallery_) aspect = 1.35f;
  const float default_width = std::max(width * (aspect / (1.f + aspect)), width - std::max(520.f, area.y * 1.12f));
  const float camera_width = std::floor(std::clamp(split_fraction_ ? width * *split_fraction_ : default_width,
                                                   minimum, width - lidar_minimum));
  camera_pane(camera_width, 0.f);
  ImGui::SameLine(0.f, 0.f);
  DrawPaneDivider("##SensorWidthDivider", {divider, area.y}, PaneAxis::Width, camera_width, width, minimum,
                  width - lidar_minimum, split_fraction_);
  ImGui::SameLine(0.f, 0.f);
  ImGui::BeginGroup();
  lidar_pane(objects ? area.y * (details_ ? .48f : .58f) : 0.f);
  if (objects) object_list(0.f);
  ImGui::EndGroup();
}
}
