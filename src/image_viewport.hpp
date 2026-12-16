#pragma once

#include "scene.hpp"

#include <imgui.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <optional>

namespace perception {
struct ImagePlacement {
  ImVec2 origin;
  float scale;
};

class ImageViewport {
public:
  std::optional<ImagePlacement> Draw(const studio::render::Texture& texture, ImVec2 area,
                                    ImGuiButtonFlags buttons = ImGuiButtonFlags_MouseButtonLeft | ImGuiButtonFlags_MouseButtonRight,
                                    std::optional<ImVec2> source_size = {})
  {
    if (area.x <= 0 || area.y <= 0 || !texture.handle) return std::nullopt;
    ImGui::InvisibleButton("##Image viewport",area,buttons);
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
    const bool right_drag = (buttons & ImGuiButtonFlags_MouseButtonRight) &&
                            ImGui::IsMouseDragging(ImGuiMouseButton_Right);
    if (ImGui::IsItemActive() && (ImGui::IsMouseDragging(ImGuiMouseButton_Left) || right_drag)) {
      pan_.x += io.MouseDelta.x;
      pan_.y += io.MouseDelta.y;
      ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeAll);
    }
    const auto size = source_size.value_or(ImVec2{float(texture.width),float(texture.height)});
    const float scale = zoom_*std::min(area.x/size.x,area.y/size.y);
    const ImVec2 extent{scale*size.x,scale*size.y};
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
    return ImagePlacement{from,scale};
  }

  bool IsZoomed() const { return zoom_ != 1.f; }

  void Focus(const studio::render::Texture& texture, ImVec2 area, const std::array<float,4>& bounds,
             std::optional<ImVec2> source_size = {})
  {
    const float width = bounds[2]-bounds[0], height = bounds[3]-bounds[1];
    if (width <= 0 || height <= 0 || area.x <= 0 || area.y <= 0 || !texture.handle) return;
    const auto size = source_size.value_or(ImVec2{float(texture.width),float(texture.height)});
    const float fit = std::min(area.x/size.x,area.y/size.y);
    zoom_ = std::clamp(.65f*std::min(area.x/(width*fit*size.x),area.y/(height*fit*size.y)),1.f,16.f);
    pan_ = {(.5f-.5f*(bounds[0]+bounds[2]))*fit*zoom_*size.x,
            (.5f-.5f*(bounds[1]+bounds[3]))*fit*zoom_*size.y};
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
