#include "occtrack360_ego_path_view.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <imgui.h>
#include <nlohmann/json.hpp>
#include <optional>
#include <vector>

namespace perception {
namespace {
constexpr ImU32 pastColor = IM_COL32(126,178,248,255);
constexpr ImU32 futureColor = IM_COL32(96,221,182,255);
constexpr ImU32 currentColor = IM_COL32(244,248,252,255);
constexpr ImU32 gridColor = IM_COL32(47,61,76,255);

ImU32 Color(float seconds)
{
  if (seconds == 0.f) return currentColor;
  return seconds < 0.f ? pastColor : futureColor;
}
}

void DrawOccTrack360EgoPath(const nlohmann::json& motion, float width, float height)
{
  std::vector<EgoPathSample> poses;
  for (const auto& sample : motion.at("samples")) {
    EgoPathSample pose{sample.at("time_s").get<float>(),std::nullopt,sample.at("continuous").get<bool>()};
    if (sample.at("xy_m").is_array()) pose.xy = sample.at("xy_m").get<std::array<float,2>>();
    poses.push_back(pose);
  }
  DrawRecordedEgoPath(poses,width,height);
}

void DrawRecordedEgoPath(const std::vector<EgoPathSample>& poses, float width, float height,
                         const char* forward_axis, const char* lateral_axis)
{
  if (width <= 72.f || height <= 56.f) return;
  ImGui::TextUnformatted("Recorded ego path");
  if (poses.empty()) {
    ImGui::TextDisabled("Recorded poses unavailable");
    return;
  }
  std::array<float,2> min{}, max{};
  int missing = 0;
  for (const auto& pose : poses) {
    if (pose.xy) {
      for (std::size_t axis = 0; axis < min.size(); ++axis) {
        min[axis] = std::min(min[axis],(*pose.xy)[axis]);
        max[axis] = std::max(max[axis],(*pose.xy)[axis]);
      }
    } else ++missing;
  }
  ImGui::InvisibleButton("##Recorded path plot",{width,height});
  const auto top = ImGui::GetItemRectMin(), bottom = ImGui::GetItemRectMax();
  auto* draw = ImGui::GetWindowDrawList();
  draw->AddRectFilled(top,bottom,IM_COL32(16,22,31,255),5.f);
  draw->PushClipRect(top,bottom,true);
  const float scale = std::min((width-72.f)/std::max(3.f,max[1]-min[1]),
                               (height-56.f)/std::max(3.f,max[0]-min[0]));
  const float midX = (min[0]+max[0])*.5f, midY = (min[1]+max[1])*.5f;
  const auto project = [&](const std::array<float,2>& point) {
    return ImVec2{(top.x+bottom.x)*.5f-(point[1]-midY)*scale,
                  (top.y+bottom.y)*.5f-(point[0]-midX)*scale};
  };
  const auto origin = project({0,0});
  draw->AddLine({top.x,origin.y},{bottom.x,origin.y},gridColor);
  draw->AddLine({origin.x,top.y},{origin.x,bottom.y},gridColor);
  float scaleMeters = std::pow(10.f,std::floor(std::log10(42.f/scale)));
  if (5.f*scaleMeters*scale <= 42.f) scaleMeters *= 5.f;
  else if (2.f*scaleMeters*scale <= 42.f) scaleMeters *= 2.f;
  const float scalePx = scaleMeters*scale;
  draw->AddLine({top.x+10.f,bottom.y-10.f},{top.x+10.f+scalePx,bottom.y-10.f},currentColor,2.f);
  char scaleText[32];
  std::snprintf(scaleText,sizeof(scaleText),"%g m",scaleMeters);
  draw->AddText({top.x+10.f,bottom.y-27.f},currentColor,scaleText);
  draw->AddText({top.x+9.f,top.y+7.f},currentColor,forward_axis);

  const EgoPathSample* hovered{};
  float nearest = 9.f;
  const auto mouse = ImGui::GetIO().MousePos;
  for (std::size_t index = 0; index < poses.size(); ++index) {
    const auto& pose = poses[index];
    if (!pose.xy) continue;
    const auto current = project(*pose.xy);
    if (index && pose.connected && poses[index-1].xy) {
      const auto color = pose.seconds <= 0.f ? pastColor : futureColor;
      draw->AddLine(project(*poses[index-1].xy),current,color,2.4f);
    }
    const float distance = std::hypot(mouse.x-current.x,mouse.y-current.y);
    if (distance < nearest) {
      hovered = &pose;
      nearest = distance;
    }
  }
  for (const auto& pose : poses) {
    if (!pose.xy || pose.seconds == 0.f) continue;
    const auto current = project(*pose.xy);
    const bool wholeSecond = std::trunc(pose.seconds) == pose.seconds;
    draw->AddCircleFilled(current,wholeSecond ? 3.3f : 1.8f,Color(pose.seconds));
  }
  std::vector<ImVec2> labels;
  for (auto it = poses.rbegin(); it != poses.rend(); ++it) {
    if (!it->xy || it->seconds == 0.f || std::trunc(it->seconds) != it->seconds) continue;
    const auto current = project(*it->xy);
    const auto font = ImGui::GetFontSize();
    char time[16];
    std::snprintf(time,sizeof(time),"%+.0f s",it->seconds);
    const auto position = ImVec2{std::min(current.x+7.f,bottom.x-ImGui::CalcTextSize(time).x-4.f),current.y-font*.5f};
    if (std::any_of(labels.begin(),labels.end(),[&](const auto& label) {
          return std::abs(label.x-position.x) < 45.f && std::abs(label.y-position.y) < font+3.f;
        })) continue;
    draw->AddText(position,Color(it->seconds),time);
    labels.push_back(position);
  }
  draw->AddTriangleFilled({origin.x,origin.y-6.f},{origin.x-5.f,origin.y+5.f},{origin.x+5.f,origin.y+5.f},currentColor);
  draw->PopClipRect();
  if (hovered && ImGui::IsItemHovered())
    ImGui::SetTooltip("%+.2f s  ·  %.2f m %s  ·  %.2f m %s",
                      hovered->seconds,(*hovered->xy)[0],forward_axis,(*hovered->xy)[1],lateral_axis);
  if (missing) ImGui::TextDisabled("%d of %zu poses missing",missing,poses.size());
}
}
