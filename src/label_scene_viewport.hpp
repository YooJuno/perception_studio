#pragma once

#include "scene.hpp"

#include <algorithm>
#include <cmath>
#include <imgui.h>

namespace perception {
inline void DrawLabelSceneViewport(studio::render::Renderer& renderer, const studio::render::Scene& scene,
                                   studio::render::Camera& camera, ImVec2 area, float maxDistance = 240.f)
{
  if (area.x <= 0 || area.y <= 0) return;
  const auto origin = ImGui::GetCursorScreenPos();
  ImGui::InvisibleButton("##Label scene", area, ImGuiButtonFlags_MouseButtonLeft |
                         ImGuiButtonFlags_MouseButtonRight | ImGuiButtonFlags_MouseButtonMiddle);
  ImGui::SetItemKeyOwner(ImGuiKey_MouseWheelY);
  const auto& input = ImGui::GetIO();
  if (ImGui::IsItemActive()) {
    const bool left = ImGui::IsMouseDragging(ImGuiMouseButton_Left, 0.f);
    const bool pan = ImGui::IsMouseDragging(ImGuiMouseButton_Right, 0.f) ||
                     ImGui::IsMouseDragging(ImGuiMouseButton_Middle, 0.f) || (left && (camera.top || input.KeyShift));
    if (pan) {
      studio::render::PanCamera(camera, input.MouseDelta.x, input.MouseDelta.y, area.y);
      ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeAll);
    } else if (left) {
      camera.yaw -= input.MouseDelta.x*.006f;
      camera.pitch = std::clamp(camera.pitch+input.MouseDelta.y*.006f, .08f, 1.5f);
    }
  }
  if (ImGui::IsItemHovered() && input.MouseWheel != 0.f)
    camera.distance = std::clamp(camera.distance*std::pow(.9f, input.MouseWheel), 1.5f, maxDistance);
  if (!ImGui::IsItemVisible()) return;
  const auto texture = renderer.Draw(scene, camera, int(area.x*input.DisplayFramebufferScale.x),
                                     int(area.y*input.DisplayFramebufferScale.y));
  ImGui::GetWindowDrawList()->AddImage(ImTextureID(texture.handle), origin, {origin.x+area.x,origin.y+area.y}, {0,1}, {1,0});
}
}
