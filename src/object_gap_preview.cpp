#include "object_gap_preview.hpp"
#include "gap_reconstruction.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace perception {
namespace {
namespace canvas = lidar_viewer::mapping_ui;
namespace mapping = lidar_viewer::mapping;
constexpr std::array<const char*, 3> kKinds{"foreground", "inside", "through"};
constexpr std::array<const char*, 3> kLabels{"Foreground", "In box", "Through box"};
const std::array<ImVec4, 3> kColors{ImVec4{1.f, .65f, .30f, 1.f}, ImVec4{.37f, .93f, .67f, 1.f},
                                  ImVec4{.36f, .75f, 1.f, 1.f}};

const char* VisibilityLabel(std::string_view state)
{
  if (state == "foreground") return "Foreground returns block most sampled rays";
  if (state == "inside") return "Returns reach the candidate box";
  if (state == "through") return "Most sampled rays reach surfaces beyond the box";
  if (state == "mixed") return "Mixed ray evidence";
  if (state == "limited") return "Too few returns to assess visibility";
  if (state == "sensor_near_box") return "Box too close to the LiDAR origin";
  return "No resolved return rays cross the candidate box";
}
}

ObjectGapPreview ReadObjectGapPreview(const nlohmann::json& observation)
{
  ObjectGapPreview result;
  const auto& evidence = observation.at("visibility");
  result.status = evidence.at("status").get<std::string>();
  result.boundary = evidence.at("boundary").get<std::size_t>();
  const auto size = observation.at("box_lidar").at("size_m").get<std::array<float, 3>>();
  if (std::any_of(size.begin(), size.end(), [](float length) { return !std::isfinite(length) || length <= 0.f; }))
    throw std::runtime_error("Invalid box in saved visibility evidence");
  for (unsigned corner = 0; corner < 8; ++corner)
    result.box.push_back({size[0] * (corner & 1 ? .5f : -.5f), size[1] * (corner & 2 ? .5f : -.5f),
                          size[2] * (corner & 4 ? .5f : -.5f)});
  const auto& examples = evidence.at("examples");
  for (std::size_t i = 0; i < kKinds.size(); ++i) {
    result.counts[i] = evidence.at(kKinds[i]).get<std::size_t>();
    const auto rows = examples.find(kKinds[i]);
    if (rows == examples.end()) continue;
    if (!rows->is_array() || rows->size() > 512 || rows->size() > result.counts[i])
      throw std::runtime_error("Invalid return samples in saved visibility evidence");
    for (const auto& row : *rows) {
      if (!row.is_array() || row.size() != 4) throw std::runtime_error("Invalid point in saved visibility evidence");
      const auto x = row[0].get<float>(), y = row[1].get<float>(), z = row[2].get<float>();
      if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z))
        throw std::runtime_error("Nonfinite point in saved visibility evidence");
      result.returns[i].push_back({x, y, z});
    }
  }
  return result;
}

std::vector<Vec3> ObjectGapPreview::NearbyBounds() const
{
  auto bounds = box;
  if (bounds.empty()) return bounds;
  // Keep the object readable when some rays travel far beyond it.
  const auto corner = box.back();
  const float limit = 16.f * canvas::Dot(corner, corner);
  for (const auto& group : returns)
    for (const auto& point : group)
      if (canvas::Dot(point, point) <= limit) bounds.push_back(point);
  return bounds;
}

void DrawObjectGapPreview(const ObjectGapPreview& preview, const std::vector<Vec3>& shape,
                          canvas::MapView& view, int& inspected, const RebuiltGap* rebuilt, bool* original)
{
  ImGui::Spacing();
  bool default_pose = false;
  if (!original) original = &default_pose;
  if (rebuilt) {
    ImGui::Checkbox("Original pose", original);
    ImGui::SetItemTooltip("Compare the same endpoint cloud at the original box pose and the interpolated pose.");
    ImGui::SameLine();
    ImGui::TextColored(kColors[*original ? 2 : 1], "%s", *original ? "Original" : "Reconstructed");
    if (rebuilt->observed) {
      ImGui::SameLine();
      ImGui::TextColored(kColors[0], "Mini ID %d", rebuilt->instance);
      if (ImGui::GetContentRegionAvail().x > 630.f) ImGui::SameLine();
      ImGui::Text("20 cm    Original %d/%d    Rebuilt %d/%d", rebuilt->original_hits, rebuilt->observed,
                  rebuilt->recovered_hits, rebuilt->observed);
      ImGui::SetItemTooltip("Measured points on this instance within 20 cm of the shape, before and after interpolation.");
    }
    if (ImGui::GetContentRegionAvail().x > 780.f) ImGui::SameLine();
    if (ImGui::SmallButton("Fit both")) {
      auto bounds = preview.box;
      for (const auto* points : {&rebuilt->corners, &rebuilt->original, &rebuilt->predicted, &rebuilt->reference})
        bounds.insert(bounds.end(), points->begin(), points->end());
      view.Fit(bounds);
    }
    ImGui::SetItemTooltip("Preview samples up to 2,048 points per layer.");
  } else {
    ImGui::TextWrapped("%s", VisibilityLabel(preview.status));
    ImGui::SetItemTooltip("Dots are a sample of the counted returns. Grey points, when shown, are from other scans.");
    for (std::size_t i = 0; i < kKinds.size(); ++i) {
      if (i) ImGui::SameLine();
      ImGui::TextColored(kColors[i], "%s %zu", kLabels[i], preview.counts[i]);
    }
    if (preview.boundary) {
      ImGui::SameLine();
      ImGui::TextDisabled("Boundary %zu", preview.boundary);
    }
    if (ImGui::GetContentRegionAvail().x > 520.f) ImGui::SameLine();
    else ImGui::NewLine();
    if (ImGui::SmallButton("Fit evidence")) {
      auto bounds = preview.box;
      for (const auto& group : preview.returns) bounds.insert(bounds.end(), group.begin(), group.end());
      view.Fit(bounds);
    }
    ImGui::SameLine();
    if (ImGui::SmallButton("Fit object")) view.Fit(preview.box);
    ImGui::SetItemTooltip("%zu voxels from other measured scans", shape.size());
  }
  const mapping::MethodResult geometry{mapping::Method::Gicp, {}, {}};
  const float available = ImGui::GetContentRegionAvail().y;
  const float size = std::clamp((available - ImGui::GetFrameHeightWithSpacing()) / 185.f, .58f, 1.f);
  static const std::vector<Vec3> empty;
  canvas::DrawMap(view, geometry, geometry, {}, rebuilt ? empty : shape, false, 0, 0, inspected, size);

  // Use the shared object view's camera and canvas for the evidence overlay.
  auto* draw = ImGui::GetWindowDrawList();
  const auto min = ImGui::GetItemRectMin(), max = ImGui::GetItemRectMax();
  const auto axes = view.Axes();
  const float scale = .86f * view.zoom *
      std::min((max.x - min.x) / view.fitted_width, (max.y - min.y) / view.fitted_height);
  const auto project = [&](const Vec3& point) {
    const auto relative = point - view.center;
    return ImVec2{(min.x + max.x) * .5f + canvas::Dot(relative, axes.first) * scale,
                  (min.y + max.y) * .5f - canvas::Dot(relative, axes.second) * scale};
  };
  draw->PushClipRect(min, max, true);
  const auto& box = rebuilt && !*original ? rebuilt->corners : preview.box;
  const auto box_color = ImGui::GetColorU32(ImGuiCol_TextDisabled);
  for (unsigned corner = 0; corner < 8; ++corner) {
    for (unsigned edge : {1u, 2u, 4u}) {
      if ((corner & edge) == 0) draw->AddLine(project(box[corner]), project(box[corner | edge]), box_color, 1.4f);
    }
  }
  if (rebuilt) {
    const auto layer = [&](const auto& points, unsigned color, float radius) {
      for (const auto& sample : points) {
        const auto p = project(sample);
        draw->AddRectFilled({p.x-radius, p.y-radius}, {p.x+radius, p.y+radius}, ImGui::GetColorU32(kColors[color]));
      }
    };
    layer(*original ? rebuilt->original : rebuilt->predicted, *original ? 2 : 1, 2.f);
    layer(rebuilt->reference, 0, 2.8f);
  } else for (std::size_t i = 0; i < kKinds.size(); ++i) {
    const auto color = ImGui::GetColorU32(kColors[i]);
    for (const auto& sample : preview.returns[i]) draw->AddCircleFilled(project(sample), 2.f, color, 8);
  }
  draw->PopClipRect();
}
}
