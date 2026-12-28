#include "driving_cloud_view.hpp"

#include "perception/lidar_session.hpp"
#include "perception/workspace.hpp"
#include "session_labels.hpp"

#include <Eigen/Geometry>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>

namespace perception {
namespace {
constexpr auto CropColor = IM_COL32(88, 225, 190, 255);
constexpr auto UniformColor = IM_COL32(165, 197, 220, 210);
constexpr auto TextColor = IM_COL32(168, 195, 214, 255);
constexpr std::size_t SampleLimit = 20000;

ImU32 ClusterColor(std::size_t index)
{
  constexpr ImU32 colors[]{
    IM_COL32(244, 170, 94, 230), IM_COL32(189, 158, 248, 230),
    IM_COL32(93, 199, 247, 230), IM_COL32(244, 128, 183, 230),
    IM_COL32(229, 211, 113, 230), IM_COL32(156, 223, 138, 230)
  };
  return colors[index % std::size(colors)];
}

std::array<Eigen::Vector3d, 8> ClusterCorners(const lidar_viewer::algorithms::Cluster& cluster)
{
  const auto& box = cluster.oriented_bounds;
  std::array<Eigen::Vector3d, 8> corners;
  for (unsigned i = 0; i < corners.size(); ++i) {
    if (box.valid) {
      const auto offset = box.axis_x * (i & 1 ? box.half_length : -box.half_length) +
                          box.axis_y * (i & 2 ? box.half_width : -box.half_width);
      corners[i] = {box.center.x + offset.x, box.center.y + offset.y, i & 4 ? box.max_z : box.min_z};
    } else {
      corners[i] = {i & 1 ? cluster.bounds.max.x : cluster.bounds.min.x,
                    i & 2 ? cluster.bounds.max.y : cluster.bounds.min.y,
                    i & 4 ? cluster.bounds.max.z : cluster.bounds.min.z};
    }
  }
  return corners;
}

bool ViewButton(const char* label, bool active)
{
  if (active) ImGui::PushStyleColor(ImGuiCol_Button, ImGui::GetStyleColorVec4(ImGuiCol_HeaderActive));
  const bool clicked = ImGui::Button(label);
  if (active) ImGui::PopStyleColor();
  return clicked;
}

ImU32 Turbo(double fraction)
{
  static const auto colors = [] {
    cv::Mat ramp(256, 1, CV_8UC1);
    for (int i = 0; i < ramp.rows; ++i) ramp.at<std::uint8_t>(i) = static_cast<std::uint8_t>(i);
    cv::Mat color;
    cv::applyColorMap(ramp, color, cv::COLORMAP_TURBO);
    std::array<ImU32,256> result{};
    for (int i = 0; i < color.rows; ++i) {
      const auto bgr = color.at<cv::Vec3b>(i);
      result[i] = IM_COL32(bgr[2], bgr[1], bgr[0], 242);
    }
    return result;
  }();
  return colors[static_cast<std::size_t>(std::clamp(fraction, 0., 1.) * 255.)];
}

bool Within(ImVec2 p, ImVec2 a, ImVec2 b)
{
  return p.x >= a.x && p.x <= b.x && p.y >= a.y && p.y <= b.y;
}

void Outline(ImDrawList& draw, const DrivingPerspective& view, const std::array<Eigen::Vector3d,8>& corners,
             ImU32 tint, float weight = 1.4f)
{
  for (unsigned i = 0; i < corners.size(); ++i)
    for (const unsigned bit : {1u, 2u, 4u})
      if (!(i & bit)) view.Line(draw, corners[i], corners[i|bit], tint, weight);
}

lidar_viewer::RoiCoordinateFrame CropCoordinates(const Eigen::Matrix4d& ego)
{
  const Eigen::Matrix4d sensor = ego.inverse();
  lidar_viewer::RoiCoordinateFrame transform;
  transform.translation = {float(sensor(0,3)), float(sensor(1,3)), float(sensor(2,3))};
  for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j)
    transform.rotation[3*i+j] = float(sensor(i,j));
  return transform;
}
}

void DrivingCloudView::Reset()
{
  orbit_.Reset();
  panorama_ = {};
  panoramic_ = false;
  EndPointerTools();
  cropped_ = false;
  source_.reset();
  camera_colors_.reset();
  intensity_range_.reset();
  samples_.clear();
  samples_dirty_ = true;
  if (terraseg_) terraseg_->Cancel();
  terraseg_.reset();
  InvalidateAnalysis();
  floor_ = -2.f;
  ceiling_ = 4.f;
  if (!export_.valid()) {
    status_.clear();
    exported_path_.clear();
  }
}

void DrivingCloudView::EndPointerTools()
{
  samples_dirty_ |= selecting_;
  selecting_ = inspect_points_ = false;
  drag_start_.reset();
  inspected_.reset();
}

void DrivingCloudView::Poll()
{
  PollAnalysis();
  if (!export_.valid() || export_.wait_for(std::chrono::seconds(0)) != std::future_status::ready) return;
  try {
    const auto result = export_.get();
    exported_path_ = result.destination;
    status_ = "Saved " + std::to_string(result.points) + " points";
  } catch (const std::exception& error) { status_ = error.what(); }
}

bool DrivingCloudView::Contains(const Eigen::Vector3d& point) const
{
  return !cropped_ || ((point.head<2>().array() >= crop_low_.array()).all() &&
                       (point.head<2>().array() <= crop_high_.array()).all() &&
                       point.z() >= floor_ && point.z() <= ceiling_);
}

lidar_viewer::RoiSettings DrivingCloudView::CropRegions() const
{
  lidar_viewer::RoiSettings regions;
  regions.enabled = true;
  auto& box = regions.boxes.emplace_back();
  box.name = "crop";
  const auto center = (crop_low_ + crop_high_) * .5;
  const auto size = crop_high_ - crop_low_;
  box.center = {float(center.x()), float(center.y()), (floor_+ceiling_)*.5f};
  box.size = {float(size.x()), float(size.y()), ceiling_-floor_};
  return regions;
}

void DrivingCloudView::UpdateSamples(const PreviewScan& scan, const Eigen::Matrix4d& ego)
{
  const bool different_scan = scan != source_;
  const bool different_pose = !ego.isApprox(ego_, 1.e-10);
  if (different_scan) {
    intensity_range_.reset();
    inspected_.reset();
  }
  if (different_scan || different_pose) InvalidateAnalysis();
  if (scan && color_mode_ == Intensity && !intensity_range_) {
    float low = std::numeric_limits<float>::infinity(), high = -low;
    for (const auto& point : *scan) if (std::isfinite(point.intensity)) {
      low = std::min(low, point.intensity);
      high = std::max(high, point.intensity);
    }
    intensity_range_.emplace(low, high);
  }
  if (!samples_dirty_ && !different_scan && !different_pose) return;
  samples_dirty_ = false;
  source_ = scan;
  ego_ = ego;
  samples_.clear();
  if (!scan) return;
  std::optional<lidar_viewer::PreparedRoi> mask;
  if (cropped_ && !selecting_) {
    if (ceiling_ - floor_ < .001f) return;
    mask.emplace(CropRegions(), CropCoordinates(ego));
  }
  const std::size_t stride = mask ? 1 : std::max<std::size_t>(1, (scan->size() + SampleLimit-1)/SampleLimit);
  samples_.reserve(std::min(scan->size(), SampleLimit));
  for (std::size_t i = 0; i < scan->size(); i += stride) {
    const auto& p = scan->at(i);
    if (p.x == 0.f && p.y == 0.f && p.z == 0.f) continue;
    if (mask && !mask->Contains({p.x, p.y, p.z})) continue;
    const Eigen::Vector3d point = (ego * Eigen::Vector4d(p.x,p.y,p.z,1.)).head<3>();
    if (point.allFinite()) samples_.push_back({point, i});
  }
}

ImU32 DrivingCloudView::PointColor(const Sample& sample) const
{
  const auto* analysis = Analysis();
  if (ground_mode_ != AllPoints) {
    const bool ready = analysis && !analysis->ground.empty();
    if (!ready && (ground_mode_ == OnlyGround || ground_mode_ == AboveGround)) return 0;
    if (ready) {
      const bool ground = analysis->ground[sample.index];
      if (ground && ground_mode_ == HighlightGround) return CropColor;
      if ((ground && ground_mode_ == AboveGround) || (!ground && ground_mode_ == OnlyGround)) return 0;
    }
  }
  if (obstacle_height_.enabled && ground_mode_ == AboveGround && analysis_ground_) {
    const float floor = obstacle_height_.GroundZ(float(ego_(2, 3)), float(*analysis_ground_) + ground_offset_);
    if (!obstacle_height_.range.Contains(float(sample.position.z()) - floor)) return 0;
  }
  if (color_clusters_ && clustering_.enabled && analysis && !analysis->cluster_by_point.empty()) {
    const int cluster = analysis->cluster_by_point[sample.index];
    if (cluster >= 0) return ClusterColor(static_cast<std::size_t>(cluster));
  }
  if (color_mode_ == Height)
    return Turbo((sample.position.z() - height_min_) / std::max(.001f, height_max_ - height_min_));
  if (color_mode_ == Intensity && intensity_range_) {
    const auto value = (*source_)[sample.index].intensity;
    if (!std::isfinite(value)) return UniformColor;
    const auto [low, high] = *intensity_range_;
    const double span = double(high) - low;
    return Turbo(span > 1.e-6 ? (double(value) - low) / span : .5);
  }
  if (UsesCameraRgb()) {
    const auto rgb = camera_colors_ && sample.index < camera_colors_->pixels.size() ? camera_colors_->pixels[sample.index] : -1;
    if (rgb >= 0) return IM_COL32((rgb >> 16) & 255, (rgb >> 8) & 255, rgb & 255, 255);
    return matched_only_ && camera_colors_ && camera_colors_->decoded ? 0 : IM_COL32(129, 144, 159, 185);
  }
  return UniformColor;
}

bool DrivingCloudView::DrawInspectButton()
{
  const bool clicked = ViewButton("Inspect", inspect_points_);
  if (clicked) {
    inspect_points_ = !inspect_points_;
    inspected_.reset();
    if (inspect_points_ && selecting_) {
      selecting_ = false;
      drag_start_.reset();
      samples_dirty_ = true;
    }
  }
  ImGui::SetItemTooltip("Click a point to read its original LiDAR coordinates and intensity.");
  return clicked && inspect_points_;
}

void DrivingCloudView::DrawPointReadout() const
{
  if (!inspect_points_) return;
  if (!inspected_ || !source_) {
    ImGui::TextDisabled("Click a point in the cloud.");
    ImGui::Dummy({0.f, ImGui::GetTextLineHeight()});
    return;
  }
  const auto& p = (*source_)[*inspected_];
  ImGui::TextDisabled("X %.3f  Y %.3f  Z %.3f m", p.x, p.y, p.z);
  ImGui::SetItemTooltip("Point %zu in the LiDAR frame", *inspected_);
  ImGui::TextDisabled("Intensity %.3f", p.intensity);
}

void DrivingCloudView::MarkPoint(ImDrawList& draw, const Sample& sample, ImVec2 pixel, bool picking,
                                  double depth, double& nearest, double& front,
                                  std::optional<std::size_t>& candidate) const
{
  if (inspected_ == sample.index)
    draw.AddCircle(pixel, 6.f, IM_COL32(255, 218, 94, 255), 12, 1.5f);
  if (!picking) return;
  const auto mouse = ImGui::GetIO().MousePos;
  const double distance = std::hypot(pixel.x - mouse.x, pixel.y - mouse.y);
  if (distance < nearest || (distance == nearest && depth < front)) {
    candidate = sample.index;
    nearest = distance;
    front = depth;
  }
}

void DrivingCloudView::SaveCrop(const SessionFrame& frame, std::size_t index, const Eigen::Matrix4d& ego,
                              const std::filesystem::path& parent)
{
  try {
    auto handle = MakeLidarFrame(frame);
    lidar_viewer::RoiExportRequest request;
    request.sources.push_back({std::move(handle),index});
    request.roi_names_as_labels = false;
    request.profile = frame.dataset;
    request.regions = CropRegions();
    request.region_to_sensor = CropCoordinates(ego);
    exported_path_.clear();
    status_ = "Saving crop…";
    export_ = std::async(std::launch::async, [request = std::move(request), parent]() mutable {
      std::filesystem::create_directories(parent);
      request.destination = lidar_viewer::AvailableRoiExportDestination(parent,request);
      return lidar_viewer::ExportRoiDataset(request,std::make_shared<lidar_viewer::RoiExportProgress>());
    });
  } catch (const std::exception& error) { status_ = error.what(); }
}

void DrivingCloudView::DrawModes()
{
  if (ViewButton("2D", !spatial_ && !panoramic_)) Set3D(false);
  ImGui::SameLine();
  if (ViewButton("3D", spatial_)) {
    Set3D(true);
    samples_dirty_ |= selecting_;
    selecting_ = false;
    drag_start_.reset();
  }
  ImGui::SetItemTooltip("Rotate the original point cloud with left drag. Right drag pans. Scroll to zoom.");
  SameLineIfFits("Panorama");
  if (ViewButton("Panorama", panoramic_)) {
    spatial_ = false;
    panoramic_ = true;
    samples_dirty_ |= selecting_;
    selecting_ = false;
    drag_start_.reset();
  }
  if (spatial_ && orbit_.Changed()) {
    SameLineIfFits("Reset view");
    if (ImGui::Button("Reset view")) orbit_.Reset();
  }
}

void DrivingCloudView::DrawViewControls(bool camera_rgb_available, bool loading)
{
  const auto color = [&] {
    ImGui::SetNextItemWidth(-1.f);
    ImGui::Combo("##PointColor", &color_mode_, camera_rgb_available ? "Uniform\0Intensity\0Height\0Camera RGB\0"
                                                                  : "Uniform\0Intensity\0Height\0");
    if (color_mode_ == Intensity) ImGui::SetItemTooltip("Return intensity normalized within the current scan.");
  };
  ImGui::TextDisabled("Color by");
  if (panoramic_) {
    ImGui::SetNextItemWidth(-1.f);
    ImGui::Combo("##PanoramaColor", &panorama_.color_mode, "Distance\0Point colors\0");
    ImGui::SetNextItemWidth(-1.f);
    ImGui::SliderFloat("##PanoramaRange", &panorama_.range_max, 5.f, 200.f, "Max range %.0f m",
                       ImGuiSliderFlags_AlwaysClamp);
  }
  if (!panoramic_ || panorama_.color_mode != 0) color();
  if (color_mode_ == Height) {
    ImGui::SetNextItemWidth(std::min(160.f, ImGui::GetContentRegionAvail().x * .55f));
    ImGui::DragFloatRange2("Height range", &height_min_, &height_max_, .05f, -60.f, 60.f, "%.1f m", "%.1f m");
  }
  if (UsesCameraRgb()) {
    ImGui::Checkbox("Matched only", &matched_only_);
    ImGui::SetItemTooltip("Hide unmatched points. Colors come from all calibrated camera images in this frame.");
    if (loading) ImGui::TextDisabled("Matching camera pixels…");
    else if (camera_colors_ && camera_colors_->decoded) {
      SameLineIfFits("000000 / 000000");
      ImGui::TextDisabled("%zu / %zu", camera_colors_->matched, camera_colors_->pixels.size());
      ImGui::SetItemTooltip("LiDAR returns matched to camera pixels.");
    } else ImGui::TextDisabled("No calibrated camera image");
  }
  ImGui::SetNextItemWidth(std::min(160.f, ImGui::GetContentRegionAvail().x * .55f));
  ImGui::SliderFloat("Point size", &point_size_, 1.f, 5.f, "%.1f px");
}

bool DrivingCloudView::DrawCropButton(bool ready)
{
  ImGui::BeginDisabled(!ready && !selecting_);
  const bool clicked = ViewButton("Crop", selecting_ || cropped_);
  if (clicked) {
    selecting_ = !selecting_;
    samples_dirty_ = true;
    if (selecting_) {
      Set3D(false);
      inspect_points_ = false;
      inspected_.reset();
    }
    drag_start_.reset();
  }
  ImGui::EndDisabled();
  ImGui::SetItemTooltip(selecting_ ? "Cancel drawing" : cropped_ ? "Draw a new crop in 2D" : "Drag out a crop in 2D");
  return clicked && selecting_;
}

void DrivingCloudView::DrawCropControls(const SessionFrame& frame, std::size_t index, const Eigen::Matrix4d& ego,
                                      const PreviewScan& scan, const std::filesystem::path& export_root)
{
  if (selecting_) ImGui::TextWrapped("Drag a rectangle in the point cloud.");
  if (cropped_ && !selecting_) {
    ImGui::SetNextItemWidth(std::min(170.f, ImGui::GetContentRegionAvail().x * .55f));
    if (ImGui::DragFloatRange2("Crop height", &floor_, &ceiling_, .05f, -60.f, 60.f, "%.2f m", "%.2f m"))
      samples_dirty_ = true;
  }
  UpdateSamples(scan,ego);
  if (cropped_ && !selecting_) {
    ImGui::BeginDisabled(samples_.empty() || export_root.empty() || export_.valid() || ceiling_<=floor_);
    if (ImGui::SmallButton("Save crop")) SaveCrop(frame,index,ego,export_root);
    if (!export_root.empty()) ImGui::SetItemTooltip("Save source-coordinate PCD, NPY and metadata in %s",
                                                    export_root.u8string().c_str());
    ImGui::EndDisabled();
    SameLineIfFits("Clear crop");
    if (ImGui::SmallButton("Clear crop")) {
      cropped_ = selecting_ = false;
      drag_start_.reset();
      samples_dirty_ = true;
      if (!export_.valid()) {
        status_.clear();
        exported_path_.clear();
      }
      UpdateSamples(scan, ego);
    }
    if (scan && cropped_) {
      SameLineIfFits("000000 points");
      ImGui::TextDisabled("%zu points",samples_.size());
    }
  }
  if (!status_.empty()) {
    ImGui::TextWrapped("%s", status_.c_str());
    if (!exported_path_.empty()) {
      ImGui::SetItemTooltip("%s", exported_path_.u8string().c_str());
      if (ImGui::SmallButton("Copy export path")) ImGui::SetClipboardText(exported_path_.u8string().c_str());
    }
  }
}

bool DrivingCloudView::DrawTop(ImDrawList& draw, ImVec2 center, ImVec2 low, ImVec2 high, float factor, bool show_points)
{
  const bool editing = selecting_;
  const auto mouse = ImGui::GetIO().MousePos;
  const auto meters = [&](ImVec2 p) {
    return Eigen::Vector2d((center.y-std::clamp(p.y,low.y,high.y))/factor,
                           (center.x-std::clamp(p.x,low.x,high.x))/factor);
  };
  const auto pixel = [&](Eigen::Vector2d xy) {
    return ImVec2{center.x-float(xy.y())*factor,center.y-float(xy.x())*factor};
  };
  if (selecting_ && ImGui::IsItemHovered()) ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeAll);
  if (selecting_ && ImGui::IsItemHovered() && Within(mouse,low,high) && ImGui::IsMouseClicked(ImGuiMouseButton_Left))
    drag_start_ = meters(mouse);
  if (drag_start_ && ImGui::IsMouseReleased(ImGuiMouseButton_Left)) {
    const auto end = meters(mouse);
    if (((end-*drag_start_).cwiseAbs().array() * factor >= 4.).all()) {
      crop_low_ = end.cwiseMin(*drag_start_);
      crop_high_ = end.cwiseMax(*drag_start_);
      cropped_ = true;
      selecting_ = false;
      samples_dirty_ = true;
    }
    drag_start_.reset();
  }
  if (samples_dirty_) {
    const auto scan = source_;
    UpdateSamples(scan,ego_);
  }
  if (show_points || cropped_) {
    const bool pick = inspect_points_ && !editing && ImGui::IsItemHovered() &&
      ImGui::IsMouseClicked(ImGuiMouseButton_Left);
    if (pick) inspected_.reset();
    std::optional<std::size_t> candidate;
    double nearest = 8., front = std::numeric_limits<double>::infinity();
    const auto stride = std::max<std::size_t>(1,(samples_.size()+6999)/7000);
    for (std::size_t i = 0; i < samples_.size(); i += stride) {
      const auto& sample = samples_[i];
      const auto p = pixel(sample.position.head<2>());
      const auto color = PointColor(sample);
      if (!color || !Within(p, low, high)) continue;
      draw.AddRectFilled(p, {p.x + point_size_, p.y + point_size_}, color);
      MarkPoint(draw, sample, p, pick, -sample.position.z(), nearest, front, candidate);
    }
    if (pick) inspected_ = candidate;
  }
  if (const auto* analysis = Analysis(); show_cluster_boxes_ && analysis && ground_mode_ != OnlyGround) {
    for (std::size_t index = 0; index < analysis->clusters.size(); ++index) {
      const auto& cluster = analysis->clusters[index];
      const auto& box = cluster.oriented_bounds;
      if (!Contains({box.center.x, box.center.y, box.center.z})) continue;
      const auto corners = ClusterCorners(cluster);
      const auto tint = ClusterColor(index);
      for (const auto& [a, b] : {std::pair{0,1}, {1,3}, {3,2}, {2,0}})
        draw.AddLine(pixel(corners[a].head<2>()), pixel(corners[b].head<2>()), tint, 1.3f);
    }
  }
  if (cropped_ || drag_start_) {
    const auto a = drag_start_ ? pixel(*drag_start_) : pixel(crop_low_);
    const auto b = drag_start_ ? pixel(meters(mouse)) : pixel(crop_high_);
    const ImVec2 from{std::min(a.x,b.x),std::min(a.y,b.y)}, to{std::max(a.x,b.x),std::max(a.y,b.y)};
    draw.AddRect(from,to,CropColor,0.f,0,1.8f);
  }
  return editing || inspect_points_;
}

void DrivingCloudView::DrawPanorama(bool show_points, const DrivingFrameResult* prediction,
                                   const std::vector<ReviewBox>* reference, const DrivingFrameResult* comparison,
                                   const DrivingFrameResult* scan_detections)
{
  using namespace lidar_viewer;
  const Eigen::Vector3d origin = ego_.topRightCorner<3, 1>();
  const auto leveled = [&](const Eigen::Vector3d& point) {
    const Eigen::Vector3d p = point - origin;
    return Vec3{float(p.x()), float(p.y()), float(p.z())};
  };
  const auto fit = [&] {
    std::vector<KittiPoint> points;
    points.reserve(samples_.size());
    for (const auto& sample : samples_) {
      const auto p = leveled(sample.position);
      points.push_back({p.x, p.y, p.z, 0.f});
    }
    FitPanorama(panorama_, points);
  };
  if (ViewButton("Single", !panorama_.four_views)) { panorama_.four_views = false; fit(); }
  ImGui::SameLine();
  if (ViewButton("Four views", panorama_.four_views)) {
    panorama_.four_views = true;
    panorama_.center_deg = 0.f;
    panorama_.initialized = true;
    fit();
  }
  SameLineIfFits("Fit");
  if (ImGui::Button("Fit") || !panorama_.initialized) fit();
  const auto area = ImGui::GetContentRegionAvail();
  if (area.x < 3.f || area.y < 3.f) return;
  ImGui::InvisibleButton("##ScenePanorama", area, DrivingPerspective::Buttons);
  const auto low = ImGui::GetItemRectMin(), high = ImGui::GetItemRectMax();
  const auto& io = ImGui::GetIO();
  const float columns = panorama_.four_views ? 2.f : 1.f;
  const float width = area.x / columns, height = area.y / columns;
  if (ImGui::IsItemActive() && (ImGui::IsMouseDragging(ImGuiMouseButton_Right) ||
      (!inspect_points_ && ImGui::IsMouseDragging(ImGuiMouseButton_Left))))
    PanPanorama(panorama_, io.MouseDelta.x / width, io.MouseDelta.y / height);
  if (ImGui::IsItemHovered() && io.MouseWheel != 0.f) {
    const float x = std::fmod(io.MousePos.x - low.x, width) * 2.f / width - 1.f;
    const float y = 1.f - std::fmod(io.MousePos.y - low.y, height) * 2.f / height;
    ZoomPanorama(panorama_, float(std::pow(.88, io.MouseWheel)), x, y);
  }
  const bool picking = inspect_points_ && ImGui::IsItemHovered() && ImGui::IsMouseClicked(ImGuiMouseButton_Left);
  if (picking) inspected_.reset();
  std::optional<std::size_t> candidate;
  double nearest = 8., front = std::numeric_limits<double>::infinity();
  auto& draw = *ImGui::GetWindowDrawList();
  draw.AddRectFilled(low, high, IM_COL32(12,22,33,255), 5.f);
  std::vector<std::pair<const Sample*, PanoramaAngles>> returns;
  if (show_points || cropped_) {
    const auto stride = std::max<std::size_t>(1, (samples_.size() + SampleLimit - 1) / SampleLimit);
    returns.reserve(samples_.size() / stride);
    for (std::size_t i = 0; i < samples_.size(); i += stride)
      if (const auto angles = SensorAngles(leveled(samples_[i].position)); angles && angles->range <= panorama_.range_max)
        returns.emplace_back(&samples_[i], *angles);
  }
  const auto draw_sector = [&](const PanoramaSector& sector) {
    const ImVec2 from{low.x + (sector.right ? width : 0.f), low.y + (sector.lower ? height : 0.f)};
    const ImVec2 to{from.x + width, from.y + height};
    auto view = panorama_;
    view.center_deg = WrapDegrees(view.center_deg + sector.bearing_deg);
    const auto pixel = [&](float x, float y) { return ImVec2{from.x + x * width, from.y + y * height}; };
    draw.PushClipRect(from, to, true);
    for (const auto& [sample, angles] : returns) {
      const auto p = pixel(.5f + WrapDegrees(angles.bearing - view.center_deg) / view.HorizontalFov(),
                            .5f - (angles.elevation - view.elevation_deg) / view.vertical_fov);
      if (!Within(p, from, to)) continue;
      auto color = PointColor(*sample);
      if (!color) continue;
      if (view.color_mode == 0 && ground_mode_ != HighlightGround && !(clustering_.enabled && color_clusters_))
        color = Turbo(1.f - angles.range / view.range_max);
      draw.AddRectFilled(p, {p.x + point_size_, p.y + point_size_}, color);
      MarkPoint(draw, *sample, p, picking, angles.range, nearest, front, candidate);
    }
    const auto outline = [&](const std::array<Eigen::Vector3d, 8>& points, const Eigen::Vector3d& center, ImU32 color) {
      if (!Contains(center) || (center - origin).norm() > view.range_max) return;
      std::array<Vec3, 8> corners;
      std::transform(points.begin(), points.end(), corners.begin(), leveled);
      const auto projection = ProjectPanoramaBox(view, corners, leveled(center));
      for (std::size_t i = 0; i < projection.count; ++i) {
        const auto& rect = projection.rects[i];
        draw.AddRect(pixel(rect.left, rect.top), pixel(rect.right, rect.bottom), color, 0.f, 0, 1.5f);
      }
    };
    const auto review_box = [&](const ReviewBox& box, ImU32 color) {
      const auto& [x, y, z] = box.center;
      const Eigen::Vector3d center = (ego_ * Eigen::Vector4d(x, y, z, 1.)).head<3>();
      const auto rotation = ReviewBoxOrientation(box);
      const Eigen::Matrix3d axes = ego_.topLeftCorner<3,3>() *
        Eigen::Quaterniond(rotation[3], rotation[0], rotation[1], rotation[2]).toRotationMatrix();
      std::array<Eigen::Vector3d, 8> points;
      for (unsigned i = 0; i < points.size(); ++i)
        points[i] = center + axes * Eigen::Vector3d((i & 1 ? .5 : -.5) * box.size[0],
                                                    (i & 2 ? .5 : -.5) * box.size[1],
                                                    (i & 4 ? .5 : -.5) * box.size[2]);
      outline(points, center, color);
    };
    if (const auto* analysis = Analysis(); show_cluster_boxes_ && analysis && ground_mode_ != OnlyGround) {
      for (std::size_t index = 0; index < analysis->clusters.size(); ++index) {
        const auto& cluster = analysis->clusters[index];
        const auto& center = cluster.oriented_bounds.center;
        outline(ClusterCorners(cluster), {center.x, center.y, center.z}, ClusterColor(index));
      }
    }
    if (reference) for (const auto& box : *reference) review_box(box, IM_COL32(243,224,180,184));
    if (prediction && prediction != scan_detections)
      for (const auto& object : prediction->objects) review_box(object.box, IM_COL32(112,194,253,240));
    if (comparison) for (const auto& object : comparison->objects) review_box(object.box, IM_COL32(231,154,244,220));
    if (scan_detections) for (const auto& object : scan_detections->objects) review_box(object.box, ScanDetectionColor);
    draw.AddRect(from, to, IM_COL32(50,74,90,200));
    draw.AddText({from.x + 8.f, from.y + 6.f}, TextColor, sector.name);
    draw.PopClipRect();
  };
  if (panorama_.four_views) {
    for (const auto& sector : kPanoramaSectors) draw_sector(sector);
  } else {
    const auto label = std::to_string(int(std::round(panorama_.horizontal_fov))) + "° LiDAR panorama";
    draw_sector({label.c_str(), 0.f, false, false});
  }
  if (picking) inspected_ = candidate;
}

void DrivingCloudView::Draw3D(const Eigen::Matrix4d& ego, float range, double ground, const DrivingFrameResult* prediction,
                             const std::vector<ReviewBox>* reference, const DrivingFrameResult* comparison,
                             const DrivingFrameResult* scan_detections, std::string& selected,
                             std::string_view object_class, const DetectionCaseFocus* focus)
{
  const auto area = ImGui::GetContentRegionAvail();
  if (area.x < 3.f || area.y < 3.f) return;
  ImGui::InvisibleButton("##RawPointCloud",area,DrivingPerspective::Buttons);
  const auto low = ImGui::GetItemRectMin(), high = ImGui::GetItemRectMax();
  const bool hovered = ImGui::IsItemHovered();
  if (hovered && inspect_points_) ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
  const double distance = cropped_ ? std::max(8.,(crop_high_-crop_low_).norm()*1.1) : range*1.28;
  const Eigen::Vector3d target = cropped_ ? Eigen::Vector3d((crop_low_.x()+crop_high_.x())*.5,
      (crop_low_.y()+crop_high_.y())*.5,(floor_+ceiling_)*.5) : Eigen::Vector3d(0.,0.,ground);
  constexpr double elevation = .61;
  orbit_.Update(hovered,ImGui::IsItemActive(),elevation,distance,DrivingPerspective::Focal(low,high));
  const DrivingPerspective view(low,high,orbit_,target,distance,elevation,.53f);
  auto& draw = *ImGui::GetWindowDrawList();
  draw.PushClipRect(low,high,true);
  draw.AddRectFilled(low,high,IM_COL32(12,22,33,255),5.f);
  const auto limit = cropped_ ? int(std::ceil(distance)) : static_cast<int>(range);
  const auto step = limit>35 ? 10 : 5;
  const Eigen::Vector3d ground_center(target.x(), target.y(), ground);
  for (int n = -limit; n <= limit; n += step) {
    view.Line(draw,ground_center+Eigen::Vector3d(n,-limit,0.),ground_center+Eigen::Vector3d(n,limit,0.),IM_COL32(61,85,106,145));
    view.Line(draw,ground_center+Eigen::Vector3d(-limit,n,0.),ground_center+Eigen::Vector3d(limit,n,0.),IM_COL32(61,85,106,145));
  }
  view.Line(draw,{0.,0.,ground},{4.,0.,ground},CropColor,2.f);
  if (const auto head = view.Camera({4.,0.,ground}); head.z() >= DrivingPerspective::Near)
    draw.AddText(view.Screen(head),CropColor,"Forward");
  const auto delta = ImGui::GetMouseDragDelta(ImGuiMouseButton_Left);
  const bool click = hovered && ImGui::IsItemDeactivated() && ImGui::IsMouseReleased(ImGuiMouseButton_Left) &&
                     !ImGui::GetIO().KeyShift && delta.x == 0.f && delta.y == 0.f;
  const bool pick_point = click && inspect_points_;
  if (pick_point) inspected_.reset();
  std::optional<std::size_t> candidate;
  double closest_point = 8., front = std::numeric_limits<double>::infinity();
  const auto stride = std::max<std::size_t>(1,(samples_.size()+SampleLimit-1)/SampleLimit);
  for (std::size_t i = 0; i < samples_.size(); i += stride) {
    const auto& sample = samples_[i];
    const auto& point = sample.position;
    if (!cropped_ && point.head<2>().cwiseAbs().maxCoeff() > range) continue;
    const auto camera = view.Camera(point);
    if (camera.z() < DrivingPerspective::Near) continue;
    const auto p = view.Screen(camera);
    const auto color = PointColor(sample);
    if (!color || !Within(p,low,high)) continue;
    draw.AddRectFilled(p, {p.x + point_size_, p.y + point_size_}, color);
    MarkPoint(draw, sample, p, pick_point, camera.z(), closest_point, front, candidate);
  }
  if (pick_point) inspected_ = candidate;
  if (const auto* analysis = Analysis(); show_cluster_boxes_ && analysis && ground_mode_ != OnlyGround) {
    for (std::size_t index = 0; index < analysis->clusters.size(); ++index) {
      const auto& cluster = analysis->clusters[index];
      const auto& center = cluster.oriented_bounds.center;
      if (Contains({center.x, center.y, center.z}) && std::max(std::abs(center.x), std::abs(center.y)) <= range)
        Outline(draw, view, ClusterCorners(cluster), ClusterColor(index));
    }
  }
  double nearest = 14.;
  const auto box_at = [&](const ReviewBox& box, ImU32 color, bool pick, float weight = 1.4f, const char* caption = nullptr) {
    const auto& [x,y,z] = box.center;
    const Eigen::Vector3d center = (ego * Eigen::Vector4d(x,y,z,1.)).head<3>();
    if (!Contains(center) || (!cropped_ && center.head<2>().cwiseAbs().maxCoeff() > range)) return;
    const auto q = ReviewBoxOrientation(box);
    const Eigen::Matrix3d rotation = ego.topLeftCorner<3,3>() * Eigen::Quaterniond(q[3],q[0],q[1],q[2]).toRotationMatrix();
    const auto& a = box.size;
    std::array<Eigen::Vector3d,8> corners;
    for (unsigned i = 0; i < corners.size(); ++i)
      corners[i] = center + rotation * Eigen::Vector3d((i&1 ? .5 : -.5)*a[0],(i&2 ? .5 : -.5)*a[1],
                                                      (i&4 ? .5 : -.5)*a[2]);
    Outline(draw,view,corners,color,weight);
    if (caption) {
      const auto camera = view.Camera(center + Eigen::Vector3d(0., 0., a[2] * .5));
      if (camera.z() >= DrivingPerspective::Near) {
        const auto pixel = view.Screen(camera);
        draw.AddText({pixel.x + 5.f, pixel.y - ImGui::GetTextLineHeight()}, color, caption);
      }
    }
    if (pick && click && !inspect_points_ && !focus) {
      const auto camera = view.Camera(center);
      if (camera.z() < DrivingPerspective::Near) return;
      const auto p = view.Screen(camera), mouse = ImGui::GetIO().MousePos;
      const double distance = std::hypot(p.x-mouse.x,p.y-mouse.y);
      if (distance < nearest) { nearest = distance; selected = box.id; }
    }
  };
  if (scan_detections && scan_detections != prediction) {
    for (const auto& object : scan_detections->objects) box_at(object.box, ScanDetectionColor, false);
  }
  const ReviewBox* case_reference = nullptr;
  if (reference) for (const auto& box : *reference) {
    if (focus && box.id == focus->reference) case_reference = &box;
    else box_at(box, IM_COL32(227,237,248,175), false);
  }
  const ReviewBox* case_track = nullptr;
  if (prediction) for (const auto& obj : prediction->objects) {
    if (focus && obj.box.id == focus->track) case_track = &obj.box;
    else if (object_class.empty() || obj.box.label == object_class)
      box_at(obj.box, obj.box.id == selected ? IM_COL32(242,245,249,255) :
              prediction == scan_detections ? ScanDetectionColor : IM_COL32(112,194,253,240), true);
  }
  if (comparison) for (const auto& obj : comparison->objects)
    if (object_class.empty() || obj.box.label == object_class)
      box_at(obj.box,IM_COL32(231,154,244,220),false);
  if (case_reference)
    box_at(*case_reference, IM_COL32(255,201,89,255), false, 4.8f, case_track ? nullptr : "Dataset box");
  if (case_track) {
    const std::string caption = "#" + case_track->id;
    box_at(*case_track, IM_COL32(130,192,255,255), false, 2.8f, caption.c_str());
  }
  if (prediction) {
    const std::string_view id = focus ? std::string_view(focus->track) : std::string_view(selected);
    const auto object = std::find_if(prediction->objects.begin(), prediction->objects.end(),
                                    [&](const auto& candidate) { return candidate.box.id == id; });
    if (object != prediction->objects.end()) {
      for (const auto& sweep : object->sweep_evidence) for (const auto& p : sweep.points) {
        const Eigen::Vector3d point = (ego * Eigen::Vector4d(p[0], p[1], p[2], 1.)).head<3>();
        if (!Contains(point)) continue;
        const auto camera = view.Camera(point);
        if (camera.z() < DrivingPerspective::Near) continue;
        const auto pixel = view.Screen(camera);
        if (Within(pixel, low, high))
          draw.AddCircleFilled(pixel, sweep.age_ms == 0. ? 3.8f : 2.8f, SweepReturnColor(sweep.age_ms), 12);
      }
    }
  }
  if (cropped_) {
    std::array<Eigen::Vector3d,8> corners;
    for (unsigned i = 0; i < corners.size(); ++i)
      corners[i] = {(i&1 ? crop_high_.x() : crop_low_.x()),(i&2 ? crop_high_.y() : crop_low_.y()),
                    (i&4 ? ceiling_ : floor_)};
    Outline(draw,view,corners,CropColor);
  }
  if (!source_) draw.AddText({low.x+10.f,low.y+9.f},TextColor,"No LiDAR scan loaded");
  else {
    const char* hint = "Drag rotate · Right drag pan · Wheel zoom";
    if (area.x < ImGui::CalcTextSize(hint).x + 20.f) hint = "Drag to rotate";
    draw.AddText({low.x + 10.f, low.y + 9.f}, TextColor, hint);
  }
  draw.PopClipRect();
}
}
