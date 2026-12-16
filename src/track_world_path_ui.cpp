#include "track_world_path_ui.hpp"

#include <imgui.h>
#include <lidar_viewer/platform.hpp>
#include <lidar_viewer/settings_io.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>

namespace perception {
std::filesystem::path SaveWorldTrackCsv(const std::filesystem::path& folder, const TrackReview& review,
                                        const ReviewTrack& track, const WorldTrackPath& path)
{
  std::filesystem::create_directories(folder);
  const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
  const auto file = folder / ("track-world-" + std::to_string(stamp) + "-" +
                             std::to_string(lidar_viewer::ProcessId()) + ".csv");
  lidar_viewer::settings::AtomicWriteText(file,WorldTrackCsv(review,track,path));
  return file;
}

std::optional<std::size_t> DrawWorldTrackPath(const WorldTrackPath& path, std::size_t selected)
{
  if (path.points.empty()) return {};
  const auto origin = ImGui::GetCursorScreenPos();
  const ImVec2 size{ImGui::GetContentRegionAvail().x,300.f};
  if (size.x < 1.f) return {};
  ImGui::InvisibleButton("##WorldTrackPath",size);
  const ImVec2 end{origin.x + size.x,origin.y + size.y};
  auto* draw = ImGui::GetWindowDrawList();
  draw->AddRectFilled(origin,end,IM_COL32(12,19,27,255),6.f);
  draw->PushClipRect(origin,end,true);
  std::array<double,2> low = path.points.front().xy, high = low;
  for (const auto& point : path.points) {
    for (int axis = 0; axis < 2; ++axis) {
      low[axis] = std::min(low[axis],point.xy[axis]);
      high[axis] = std::max(high[axis],point.xy[axis]);
    }
  }
  const double scale = std::min(std::max(1.f,size.x-48.f)/std::max(4.,high[0]-low[0]),
                                (size.y-62.f)/std::max(4.,high[1]-low[1]));
  const auto to_pixel = [&](const WorldTrackPoint& point) {
    return ImVec2{origin.x + size.x*.5f + float((point.xy[0]-(low[0]+high[0])*.5)*scale),
                  origin.y + size.y*.5f - float((point.xy[1]-(low[1]+high[1])*.5)*scale)};
  };
  constexpr ImU32 route = IM_COL32(97,216,209,255);
  constexpr ImU32 current = IM_COL32(255,197,93,255);
  ImVec2 previous{};
  std::size_t previous_observation{};
  ImVec2 selected_pixel{};
  bool has_selected = false;
  std::optional<std::size_t> clicked;
  const bool choose = ImGui::IsItemClicked(ImGuiMouseButton_Left);
  const auto mouse = ImGui::GetMousePos();
  float nearest_squared = 100.f;
  for (const auto& point : path.points) {
    const auto pixel = to_pixel(point);
    if (point.connected) draw->AddLine(previous,pixel,route,2.f);
    else draw->AddCircleFilled(pixel,2.8f,route);
    if (point.observation == selected) {
      selected_pixel = pixel;
      has_selected = true;
    }
    if (choose) {
      auto target = pixel;
      auto observation = point.observation;
      const float sx = pixel.x - previous.x, sy = pixel.y - previous.y;
      const float length_squared = sx*sx + sy*sy;
      if (point.connected && length_squared > 0.f) {
        const float t = std::clamp(((mouse.x - previous.x)*sx + (mouse.y - previous.y)*sy)/length_squared,0.f,1.f);
        target = {previous.x + t*sx,previous.y + t*sy};
        if (t < .5f) observation = previous_observation;
      }
      const float dx = mouse.x-target.x, dy = mouse.y-target.y;
      const float square = dx*dx + dy*dy;
      if (square < nearest_squared) {
        clicked = observation;
        nearest_squared = square;
      }
    }
    previous = pixel;
    previous_observation = point.observation;
  }
  if (has_selected) {
    draw->AddCircleFilled(selected_pixel,5.f,current);
    draw->AddCircle(selected_pixel,8.f,current,0,1.5f);
  }
  const auto text = IM_COL32(191,204,222,255);
  draw->AddText({origin.x+10.f,origin.y+8.f},text,"World XY");
  if (has_selected) draw->AddText({selected_pixel.x+10.f,selected_pixel.y-16.f},current,"Selected scan");
  const ImVec2 axes{origin.x + 18.f,end.y - 21.f};
  draw->AddLine(axes,{axes.x + 18.f,axes.y},text);
  draw->AddLine(axes,{axes.x,axes.y - 18.f},text);
  draw->AddText({axes.x + 20.f,axes.y-8.f},text,"X");
  draw->AddText({axes.x-3.f,axes.y-35.f},text,"Y");
  const double meters = std::pow(10.,std::floor(std::log10(78./scale)));
  const auto stop = ImVec2{end.x-18.f,end.y-19.f};
  const auto start = ImVec2{stop.x-float(meters*scale),stop.y};
  draw->AddLine(start,stop,text,2.f);
  draw->AddLine({start.x,start.y-3.f},{start.x,start.y+3.f},text);
  draw->AddLine({stop.x,stop.y-3.f},{stop.x,stop.y+3.f},text);
  char units[24];
  std::snprintf(units,sizeof(units),"%g m",meters);
  draw->AddText({stop.x-ImGui::CalcTextSize(units).x,stop.y-18.f},text,units);
  draw->PopClipRect();
  return clicked;
}
}
