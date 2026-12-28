#pragma once

#include <imgui.h>
#include <algorithm>
#include <optional>

namespace perception {
enum class PaneAxis { Width, Height };

inline void DrawPaneDivider(const char* id, ImVec2 size, PaneAxis axis, float extent, float total,
                            float minimum, float maximum, std::optional<float>& fraction, bool trailing = false)
{
  const bool width = axis == PaneAxis::Width;
  ImGui::InvisibleButton(id, {std::max(1.f, size.x), std::max(1.f, size.y)});
  const bool active = ImGui::IsItemActive(), hovered = ImGui::IsItemHovered();
  if (active || hovered) ImGui::SetMouseCursor(width ? ImGuiMouseCursor_ResizeEW : ImGuiMouseCursor_ResizeNS);
  if (active) {
    auto* storage = ImGui::GetStateStorage();
    const auto key = ImGui::GetItemID();
    if (ImGui::IsItemActivated()) storage->SetFloat(key, extent);
    if (ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) fraction.reset();
    else if (total > 0.f && ImGui::IsMouseDragging(ImGuiMouseButton_Left)) {
      const auto delta = ImGui::GetMouseDragDelta(ImGuiMouseButton_Left);
      const float movement = width ? delta.x : delta.y;
      const float target = storage->GetFloat(key, extent) + (trailing ? -movement : movement);
      fraction = std::clamp(target, minimum, maximum) / total;
    }
  }
  const auto low = ImGui::GetItemRectMin(), high = ImGui::GetItemRectMax();
  const ImVec2 center{(low.x + high.x) * .5f, (low.y + high.y) * .5f};
  const float half = std::min(13.f, (width ? size.y : size.x) * .4f);
  const ImVec2 a{center.x - (width ? 0.f : half), center.y - (width ? half : 0.f)};
  const ImVec2 b{center.x + (width ? 0.f : half), center.y + (width ? half : 0.f)};
  ImGui::GetWindowDrawList()->AddLine(a, b, ImGui::GetColorU32(active || hovered ? ImGuiCol_SliderGrabActive :
                                                           ImGuiCol_SeparatorHovered), 2.f);
  if (!active) ImGui::SetItemTooltip("Drag to resize. Double-click to reset.");
}
}
