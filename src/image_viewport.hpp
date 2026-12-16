#pragma once

#include "scene.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <imgui.h>

namespace perception {
class ImageViewport {
public:
  void Draw(const studio::render::Texture& texture, ImVec2 area)
  {
    if (area.x <= 0 || area.y <= 0 || !texture.handle) return;
    ImGui::InvisibleButton("##Image viewport",area,ImGuiButtonFlags_MouseButtonLeft | ImGuiButtonFlags_MouseButtonRight);
    ImGui::SetItemKeyOwner(ImGuiKey_MouseWheelY);
    const auto low = ImGui::GetItemRectMin(), high = ImGui::GetItemRectMax();
    const ImVec2 center{.5f*(low.x+high.x),.5f*(low.y+high.y)};
    const auto& io = ImGui::GetIO();
    if (ImGui::IsItemHovered()) {
      if (ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) Reset();
      if (io.MouseWheel != 0.f) {
        const float next = std::clamp(zoom_*std::pow(1.15f,io.MouseWheel),1.f,16.f);
        const float offset = 1.f-next/zoom_;
        pan_.x += offset*(io.MousePos.x-center.x-pan_.x);
        pan_.y += offset*(io.MousePos.y-center.y-pan_.y);
        zoom_ = next;
      }
    }
    if (ImGui::IsItemActive() && (ImGui::IsMouseDragging(ImGuiMouseButton_Left) ||
                                  ImGui::IsMouseDragging(ImGuiMouseButton_Right))) {
      pan_.x += io.MouseDelta.x;
      pan_.y += io.MouseDelta.y;
      ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeAll);
    }
    const float scale = zoom_*std::min(area.x/texture.width,area.y/texture.height);
    const ImVec2 extent{scale*texture.width,scale*texture.height};
    const ImVec2 limit{.5f*std::max(0.f,extent.x-area.x),.5f*std::max(0.f,extent.y-area.y)};
    pan_.x = std::clamp(pan_.x,-limit.x,limit.x);
    pan_.y = std::clamp(pan_.y,-limit.y,limit.y);
    const ImVec2 from{center.x+pan_.x-.5f*extent.x,center.y+pan_.y-.5f*extent.y};
    const ImVec2 to{from.x+extent.x,from.y+extent.y};
    auto* draw = ImGui::GetWindowDrawList();
    draw->AddRectFilled(low,high,IM_COL32(20,25,32,255));
    draw->PushClipRect(low,high,true);
    draw->AddImage(ImTextureID(texture.handle),from,to);
    draw->PopClipRect();
  }

  bool IsZoomed() const { return zoom_ != 1.f; }

  void Focus(const studio::render::Texture& texture, ImVec2 area, const std::array<float,4>& bounds)
  {
    const float width = bounds[2]-bounds[0], height = bounds[3]-bounds[1];
    if (width <= 0 || height <= 0 || area.x <= 0 || area.y <= 0 || !texture.handle) return;
    const float fit = std::min(area.x/texture.width,area.y/texture.height);
    zoom_ = std::clamp(.65f*std::min(area.x/(width*fit*texture.width),area.y/(height*fit*texture.height)),1.f,16.f);
    pan_ = {(.5f-.5f*(bounds[0]+bounds[2]))*fit*zoom_*texture.width,
            (.5f-.5f*(bounds[1]+bounds[3]))*fit*zoom_*texture.height};
  }

  void Reset()
  {
    zoom_ = 1.f;
    pan_ = {};
  }

private:
  float zoom_ = 1.f;
  ImVec2 pan_{};
};
}
