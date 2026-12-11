#include "industrial_mask_preview.hpp"
#include "scene.hpp"

#include <imgui.h>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>

namespace perception::industrial {
namespace {
std::unique_ptr<studio::render::Renderer> renderer;
studio::render::Texture texture;
constexpr std::array<std::array<unsigned char, 3>, 6> kColors{{
  {46, 207, 243}, {255, 178, 86}, {211, 126, 247}, {110, 228, 152}, {245, 100, 126}, {255, 223, 104},
}};

void Upload(const SegmentedFrame& frame, int selected)
{
  cv::Mat rgba;
  if (frame.color.empty()) {
    cv::Mat grey;
    cv::normalize(frame.depth.metres, grey, 20, 215, cv::NORM_MINMAX, CV_8U, frame.depth.metres > 0);
    cv::cvtColor(grey, rgba, cv::COLOR_GRAY2RGBA);
  } else {
    cv::cvtColor(frame.color, rgba, cv::COLOR_BGR2RGBA);
  }
  auto tint = [&](std::size_t index, float opacity) {
    const auto& mask = frame.candidates.at(index);
    const auto& color = kColors[index % kColors.size()];
    auto tile = rgba(mask.bounds);
    for (int y = 0; y < tile.rows; ++y) {
      auto* row = tile.ptr<cv::Vec4b>(y);
      const auto* active = mask.pixels.ptr<unsigned char>(y);
      for (int x = 0; x < tile.cols; ++x) {
        if (!active[x]) continue;
        for (int c = 0; c < 3; ++c) row[x][c] = static_cast<unsigned char>((1 - opacity) * row[x][c] + opacity * color[c]);
      }
    }
  };
  for (std::size_t i = 0; i < frame.candidates.size(); ++i) {
    if (static_cast<int>(i) != selected) tint(i, .34f);
  }
  if (selected >= 0 && static_cast<std::size_t>(selected) < frame.candidates.size()) tint(selected, .60f);
  constexpr int max_preview_width = 1100;
  if (rgba.cols > max_preview_width) {
    const double ratio = static_cast<double>(max_preview_width) / rgba.cols;
    cv::resize(rgba, rgba, {}, ratio, ratio, cv::INTER_AREA);
  }
  if (!renderer) renderer = studio::render::CreateOpenGLRenderer();
  texture = renderer->UploadImage({rgba.datastart, rgba.dataend}, rgba.cols, rgba.rows);
}
}

std::optional<cv::Point> DrawMaskPreview(const SegmentedFrame& frame, int& selected, bool& dirty, bool point_prompt)
{
  if (dirty || !texture.handle) {
    Upload(frame, selected);
    dirty = false;
  }
  const float scale = std::min(ImGui::GetContentRegionAvail().x / texture.width, 320.f / texture.height);
  if (scale <= 0) return {};
  const ImVec2 size{texture.width * scale, texture.height * scale};
  ImGui::Image(ImTextureID(texture.handle), size);
  const auto origin = ImGui::GetItemRectMin();
  const float sx = size.x / frame.depth.metres.cols;
  const float sy = size.y / frame.depth.metres.rows;
  auto* draw = ImGui::GetWindowDrawList();
  for (std::size_t i = 0; i < frame.candidates.size(); ++i) {
    const auto& r = frame.candidates[i].bounds;
    const auto& color = kColors[i % kColors.size()];
    const auto line = IM_COL32(color[0], color[1], color[2], 255);
    const ImVec2 corner{origin.x + sx*r.x, origin.y + sy*r.y};
    const ImVec2 extent{origin.x + sx*r.br().x, origin.y + sy*r.br().y};
    const float stroke = static_cast<int>(i) == selected ? 2.f : 1.f;
    draw->AddRect(corner, extent, line, 2, ImDrawFlags_None, stroke);
    const auto label = std::to_string(i + 1);
    const auto label_size = ImGui::CalcTextSize(label.c_str());
    draw->AddRectFilled(corner, {corner.x + label_size.x + 6, corner.y + label_size.y + 2}, IM_COL32(10,18,25,220));
    draw->AddText({corner.x + 3, corner.y + 1}, line, label.c_str());
  }
  if (point_prompt && frame.details.contains("prompt_pixel")) {
    const auto& p = frame.details.at("prompt_pixel");
    const ImVec2 target{origin.x + sx*(p.at(0).get<float>() + .5f), origin.y + sy*(p.at(1).get<float>() + .5f)};
    draw->AddCircleFilled(target, 5.f, IM_COL32(13, 22, 31, 255));
    draw->AddCircleFilled(target, 3.f, IM_COL32(245, 251, 255, 255));
  }
  if (ImGui::IsItemHovered() && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
    const auto mouse = ImGui::GetMousePos();
    const cv::Point p{static_cast<int>((mouse.x - origin.x) / sx), static_cast<int>((mouse.y - origin.y) / sy)};
    if (point_prompt && cv::Rect({0, 0}, frame.depth.metres.size()).contains(p)) return p;
    if (const auto candidate = CandidateAtPixel(frame, p)) {
      selected = static_cast<int>(*candidate);
      dirty = true;
    }
  }
  return {};
}

void ReleaseMaskPreview()
{
  renderer.reset();
  texture = {};
}
}
