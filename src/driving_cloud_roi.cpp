#include "driving_cloud_view.hpp"

#include "perception/lidar_session.hpp"
#include "perception/workspace.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace perception {
namespace {
using lidar_viewer::RoiBox;
using lidar_viewer::RoiBoxMode;
constexpr std::array<std::pair<unsigned, unsigned>, 4> Footprint{{{0,1}, {1,3}, {3,2}, {2,0}}};

Eigen::Vector3d DisplayPoint(const Eigen::Matrix4d& transform, Vec3 point)
{
  return (transform * Eigen::Vector4d(point.x, point.y, point.z, 1.)).head<3>();
}

ImU32 RegionColor(const RoiBox& box, bool selected)
{
  const auto& color = lidar_viewer::RoiBoxColor(box);
  return ImGui::ColorConvertFloat4ToU32({color.r, color.g, color.b, selected ? 1.f : .72f});
}
}

void DrivingCloudView::RefreshRoi()
{
  roi_mask_.reset();
  if (roi_.enabled) {
    auto active = roi_;
    active.boxes.erase(std::remove_if(active.boxes.begin(), active.boxes.end(),
                                     [](const auto& box) { return !box.enabled; }), active.boxes.end());
    if (!active.boxes.empty()) roi_mask_.emplace(active);
  }
  samples_dirty_ = true;
}

void DrivingCloudView::SaveRoi(const SessionFrame& frame, std::size_t index, const std::filesystem::path& parent, bool live)
{
  try {
    lidar_viewer::RoiExportRequest request;
    request.regions = roi_;
    request.regions.enabled = true;
    request.profile = frame.dataset;
    request.roi_names_as_labels = true;
    if (!live) request.sources.push_back({MakeLidarFrame(frame), index});
    request.live_sequence = index;
    request.live_topic = live ? frame.scene : "";
    exported_path_.clear();
    status_ = "Exporting ROI points…";
    export_ = std::async(std::launch::async, [request = std::move(request), parent, source = live ? source_ : PreviewScan{},
                                              stamp = frame.timestamp_ns]() mutable {
      if (source) {
        auto& frame = request.live_snapshot.emplace();
        frame.points = *source;
        frame.timestamp_ns = stamp;
      }
      std::filesystem::create_directories(parent);
      request.destination = lidar_viewer::AvailableRoiExportDestination(parent, request);
      return lidar_viewer::ExportRoiDataset(request, std::make_shared<lidar_viewer::RoiExportProgress>());
    });
  } catch (const std::exception& error) { status_ = error.what(); }
}

void DrivingCloudView::DrawRoiControls(const SessionFrame& frame, std::size_t index, const PreviewScan& scan,
                                        const std::filesystem::path& export_root, bool live)
{
  ImGui::BeginDisabled(!scan || roi_.boxes.size() >= lidar_viewer::kMaxRoiBoxes);
  if (ImGui::Button(roi_tool_ == RoiTool::Draw ? "Cancel drawing###DrawRoi" : "Draw box###DrawRoi")) {
    const bool cancel = roi_tool_ == RoiTool::Draw;
    EndPointerTools();
    if (!cancel) {
      Set3D(false);
      roi_tool_ = RoiTool::Draw;
      samples_dirty_ = true;
    }
  }
  ImGui::EndDisabled();
  ImGui::SetItemTooltip("Drag out a new region in the 2D cloud. Existing regions stay in the list.");
  if (roi_tool_ == RoiTool::Draw) ImGui::TextWrapped("Drag a rectangle in the 2D cloud.");

  if (!roi_.boxes.empty()) {
    ImGui::SetNextItemWidth(-1.f);
    if (ImGui::BeginCombo("##Region", roi_.boxes.at(selected_roi_).name.c_str())) {
      for (std::size_t i = 0; i < roi_.boxes.size(); ++i) {
        ImGui::PushID(static_cast<int>(i));
        if (ImGui::Selectable(roi_.boxes[i].name.c_str(), selected_roi_ == i)) {
          EndPointerTools();
          selected_roi_ = i;
        }
        ImGui::PopID();
      }
      ImGui::EndCombo();
    }
    ImGui::BeginDisabled(!scan);
    if (ImGui::SmallButton(roi_tool_ == RoiTool::Move ? "Stop moving###MoveRoi" : "Move in 2D###MoveRoi")) {
      const bool cancel = roi_tool_ == RoiTool::Move;
      EndPointerTools();
      if (!cancel) {
        Set3D(false);
        roi_tool_ = RoiTool::Move;
      }
    }
    ImGui::EndDisabled();
    ImGui::SetItemTooltip("Drag inside the selected box to move it in 2D.");
    SameLineIfFits("Delete box");
    if (ImGui::SmallButton("Delete box")) {
      EndPointerTools();
      roi_history_.Record(roi_);
      roi_.boxes.erase(roi_.boxes.begin() + selected_roi_);
      selected_roi_ = std::min(selected_roi_, roi_.boxes.empty() ? std::size_t{0} : roi_.boxes.size() - 1);
      RefreshRoi();
    }
  }
  if (!roi_.boxes.empty() && ImGui::TreeNode("Box settings")) {
    const auto change = [&](const auto& edit, bool geometry = true) {
      // A full history entry is recorded once per drag or text edit.
      const auto previous = roi_.boxes[selected_roi_];
      const bool changed = edit();
      if (ImGui::IsItemActivated() || (changed && !roi_before_edit_)) {
        roi_before_edit_ = roi_;
        roi_before_edit_->boxes[selected_roi_] = previous;
      }
      if (changed && geometry) RefreshRoi();
      if (ImGui::IsItemDeactivated() || (changed && !ImGui::IsItemActive())) {
        if (roi_before_edit_ && !lidar_viewer::SameRoi(*roi_before_edit_, roi_)) roi_history_.Record(*roi_before_edit_);
        roi_before_edit_.reset();
      }
    };
    auto& box = roi_.boxes[selected_roi_];
    change([&] { return ImGui::Checkbox("Enabled", &box.enabled); });
    std::array<char, 96> name{};
    std::snprintf(name.data(), name.size(), "%s", box.name.c_str());
    ImGui::TextDisabled("Name");
    ImGui::SetNextItemWidth(-1.f);
    change([&] {
      if (!ImGui::InputText("##RoiName", name.data(), name.size(), ImGuiInputTextFlags_EnterReturnsTrue) || !name[0])
        return false;
      box.name = name.data();
      return true;
    }, false);
    int mode = static_cast<int>(box.mode);
    ImGui::SetNextItemWidth(-1.f);
    change([&] {
      if (!ImGui::Combo("##RoiMode", &mode, "Include points\0Hide points\0")) return false;
      box.mode = static_cast<RoiBoxMode>(mode);
      return true;
    });
    const auto edit_vector = [&](const char* label, const char* id, Vec3& value, float min, float max) {
      ImGui::TextDisabled("%s", label);
      ImGui::SetNextItemWidth(-1.f);
      change([&] {
        float xyz[]{value.x, value.y, value.z};
        if (!ImGui::DragFloat3(id, xyz, .05f, min, max, "%.2f", ImGuiSliderFlags_AlwaysClamp) ||
            !std::all_of(std::begin(xyz), std::end(xyz), [](float v) { return std::isfinite(v); })) return false;
        value = {xyz[0], xyz[1], xyz[2]};
        return true;
      });
    };
    edit_vector("Center XYZ (m)", "##RoiCenter", box.center, -1000.f, 1000.f);
    edit_vector("Size XYZ (m)", "##RoiSize", box.size, .05f, 300.f);
    ImGui::SetNextItemWidth(-1.f);
    change([&] {
      auto yaw = box.yaw_deg;
      if (!ImGui::SliderFloat("##RoiYaw", &yaw, -180.f, 180.f, "Yaw %.1f°", ImGuiSliderFlags_AlwaysClamp) ||
          !std::isfinite(yaw)) return false;
      box.yaw_deg = yaw;
      return true;
    });
    ImGui::SetNextItemWidth(-1.f);
    int color = lidar_viewer::RoiColorIndex(box);
    change([&] {
      bool changed = false;
      if (ImGui::BeginCombo("##RoiColor", lidar_viewer::kRoiColors[color].name)) {
        for (std::size_t i = 0; i < lidar_viewer::kRoiColors.size(); ++i) {
          if (ImGui::Selectable(lidar_viewer::kRoiColors[i].name, int(i) == color)) {
            box.color_index = static_cast<int>(i);
            changed = true;
          }
        }
        ImGui::EndCombo();
      }
      return changed;
    }, false);
    ImGui::BeginDisabled(roi_.boxes.size() >= lidar_viewer::kMaxRoiBoxes);
    if (ImGui::SmallButton("Duplicate box")) {
      EndPointerTools();
      roi_history_.Record(roi_);
      roi_.boxes.push_back(lidar_viewer::DuplicateRoi(box, roi_));
      selected_roi_ = roi_.boxes.size() - 1;
      RefreshRoi();
    }
    ImGui::EndDisabled();
    ImGui::TreePop();
  }
  if (!roi_.boxes.empty()) {
    if (ImGui::Checkbox("Filter points", &roi_.enabled)) RefreshRoi();
    ImGui::Checkbox("Show outlines", &roi_.show_boxes);
  }
  if (roi_history_.CanUndo() || roi_history_.CanRedo()) {
    const auto restore = [&](const char* label, bool undo) {
      ImGui::BeginDisabled(undo ? !roi_history_.CanUndo() : !roi_history_.CanRedo());
      if (ImGui::SmallButton(label)) {
        EndPointerTools();
        if (undo) roi_history_.Undo(roi_);
        else roi_history_.Redo(roi_);
        selected_roi_ = 0;
        RefreshRoi();
      }
      ImGui::EndDisabled();
    };
    restore("Undo", true);
    ImGui::SameLine();
    restore("Redo", false);
  }
  if (!roi_.boxes.empty()) {
    const bool includes = std::any_of(roi_.boxes.begin(), roi_.boxes.end(), [](const auto& box) {
      return box.enabled && box.mode == RoiBoxMode::Include;
    });
    ImGui::BeginDisabled(!scan || !includes || export_root.empty() || export_.valid());
    if (ImGui::SmallButton("Export ROI points")) SaveRoi(frame, index, export_root, live);
    ImGui::EndDisabled();
    ImGui::SetItemTooltip("Save original XYZI inside enabled include boxes with each ROI name as annotation metadata.");
  }
  if (!status_.empty()) {
    ImGui::TextWrapped("%s", status_.c_str());
    if (!exported_path_.empty()) {
      ImGui::SetItemTooltip("%s", exported_path_.u8string().c_str());
      if (ImGui::SmallButton("Copy export path")) ImGui::SetClipboardText(exported_path_.u8string().c_str());
    }
  }
}

void DrivingCloudView::DrawRoiTop(ImDrawList& draw, ImVec2 center, ImVec2 low, ImVec2 high, float factor)
{
  using namespace lidar_viewer;
  if (factor <= 0.f) return;
  const auto pixel = [&](Vec3 point) {
    const auto p = DisplayPoint(ego_, point);
    return ImVec2{center.x - float(p.y()) * factor, center.y - float(p.x()) * factor};
  };
  const auto pointer = [&](float z) -> std::optional<Vec3> {
    const auto m = ImGui::GetIO().MousePos;
    const double x = (center.y - std::clamp(m.y, low.y, high.y)) / factor;
    const double y = (center.x - std::clamp(m.x, low.x, high.x)) / factor;
    const auto ray = lidar_from_display_.col(2).head<3>();
    if (std::abs(ray.z()) < .05) return std::nullopt;
    const Eigen::Vector3d start = DisplayPoint(lidar_from_display_, {float(x), float(y), 0.f});
    const Eigen::Vector3d raw = start + ray * ((z - start.z()) / ray.z());
    return Vec3{float(raw.x()), float(raw.y()), z};
  };
  if (roi_tool_ != RoiTool::None && ImGui::IsItemHovered()) ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeAll);
  if (roi_tool_ != RoiTool::None && ImGui::IsItemHovered() && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
    if (roi_tool_ == RoiTool::Draw) {
      const float height = float(analysis_ground_.value_or(-1.7) - ego_(2,3) + 1.5);
      roi_drag_ = pointer(height);
    } else if (!roi_.boxes.empty()) {
      const auto& box = roi_.boxes[selected_roi_];
      const auto p = pointer(box.center.z);
      RoiSettings one{true, true, {box}};
      one.boxes.front().enabled = true;
      one.boxes.front().mode = RoiBoxMode::Include;
      if (p && PreparedRoi(one).Contains(*p)) {
        roi_before_edit_ = roi_;
        roi_drag_ = p;
      }
    }
  }
  if (roi_drag_ && roi_tool_ == RoiTool::Draw) {
    if (const auto p = pointer(roi_drag_->z)) {
      const auto a = pixel(*roi_drag_), b = pixel(*p);
      draw.AddRect({std::min(a.x,b.x), std::min(a.y,b.y)}, {std::max(a.x,b.x), std::max(a.y,b.y)},
                   IM_COL32(105, 233, 201, 255), 0.f, 0, 1.6f);
      if (ImGui::IsMouseReleased(ImGuiMouseButton_Left) && std::abs(a.x - b.x) >= 4.f && std::abs(a.y - b.y) >= 4.f) {
        roi_history_.Record(roi_);
        roi_.boxes.push_back(RoiFromDrag(*roi_drag_, *p, p->z, 4.f, NextRoiName(roi_)));
        selected_roi_ = roi_.boxes.size() - 1;
        roi_.enabled = true;
        EndPointerTools();
        RefreshRoi();
      }
    }
  } else if (roi_drag_ && roi_before_edit_ && roi_tool_ == RoiTool::Move) {
    if (const auto p = pointer(roi_drag_->z); p && ImGui::IsMouseDragging(ImGuiMouseButton_Left)) {
      roi_.boxes[selected_roi_].center = roi_before_edit_->boxes[selected_roi_].center + (*p - *roi_drag_);
      RefreshRoi();
    }
    if (ImGui::IsMouseReleased(ImGuiMouseButton_Left)) EndPointerTools();
  }
  if (ImGui::IsMouseReleased(ImGuiMouseButton_Left)) roi_drag_.reset();
  if (!roi_.show_boxes) return;
  for (std::size_t i = 0; i < roi_.boxes.size(); ++i) {
    const auto& box = roi_.boxes[i];
    if (!box.enabled) continue;
    const auto corners = RoiCorners(box);
    const auto color = RegionColor(box, selected_roi_ == i);
    for (const auto& [a,b] : Footprint) draw.AddLine(pixel(corners[a]), pixel(corners[b]), color, 1.7f);
    draw.AddText(pixel(corners[0]), color, box.name.c_str());
  }
}

void DrivingCloudView::DrawRoi3D(ImDrawList& draw, const DrivingPerspective& view) const
{
  if (!roi_.show_boxes) return;
  for (std::size_t i = 0; i < roi_.boxes.size(); ++i) {
    const auto& box = roi_.boxes[i];
    if (!box.enabled) continue;
    const auto corners = lidar_viewer::RoiCorners(box);
    const auto color = RegionColor(box, selected_roi_ == i);
    for (unsigned corner = 0; corner < corners.size(); ++corner)
      for (const unsigned bit : {1u, 2u, 4u})
        if (!(corner & bit))
          view.Line(draw, DisplayPoint(ego_, corners[corner]), DisplayPoint(ego_, corners[corner|bit]), color, 1.4f);
    const auto caption = view.Camera(DisplayPoint(ego_, corners[4]));
    if (caption.z() >= DrivingPerspective::Near) draw.AddText(view.Screen(caption), color, box.name.c_str());
  }
}

std::optional<std::pair<Eigen::Vector3d, double>> DrivingCloudView::RoiFocus() const
{
  if (!Cropped()) return std::nullopt;
  Eigen::Vector3d low = Eigen::Vector3d::Constant(std::numeric_limits<double>::infinity());
  Eigen::Vector3d high = -low;
  for (const auto& box : roi_.boxes) {
    if (!box.enabled || box.mode != RoiBoxMode::Include) continue;
    for (const auto& corner : lidar_viewer::RoiCorners(box)) {
      const auto p = DisplayPoint(ego_, corner);
      low = low.cwiseMin(p);
      high = high.cwiseMax(p);
    }
  }
  if (!low.allFinite()) return std::nullopt;
  return std::pair<Eigen::Vector3d, double>{(low + high) * .5, std::max(8., (high - low).norm() * 1.1)};
}
}
