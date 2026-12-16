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

struct PoseSample {
  float seconds;
  std::optional<std::array<float,2>> xy;
  bool connected;
};

ImU32 Color(float seconds)
{
  if (seconds == 0.f) return currentColor;
  return seconds < 0.f ? pastColor : futureColor;
}
}

void DrawOccTrack360EgoPath(const nlohmann::json& motion, float width, float height)
{
  std::vector<PoseSample> poses;
  std::array<float,2> min{}, max{};
  int missing = 0;
  for (const auto& sample : motion.at("samples")) {
    PoseSample pose{sample.at("time_s").get<float>(),std::nullopt,sample.at("continuous").get<bool>()};
    if (sample.at("xy_m").is_array()) {
      pose.xy = sample.at("xy_m").get<std::array<float,2>>();
      for (std::size_t axis = 0; axis < min.size(); ++axis) {
        min[axis] = std::min(min[axis],(*pose.xy)[axis]);
        max[axis] = std::max(max[axis],(*pose.xy)[axis]);
      }
    } else ++missing;
    poses.push_back(pose);
  }
  ImGui::TextUnformatted("Recorded ego path");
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
  const float scaleMeters = std::pow(10.f,std::floor(std::log10(42.f/scale)));
  const float scalePx = scaleMeters*scale;
  draw->AddLine({top.x+10.f,bottom.y-10.f},{top.x+10.f+scalePx,bottom.y-10.f},currentColor,2.f);
  char scaleText[32];
  std::snprintf(scaleText,sizeof(scaleText),"%g m",scaleMeters);
  draw->AddText({top.x+10.f,bottom.y-27.f},currentColor,scaleText);
  draw->AddText({top.x+9.f,top.y+7.f},currentColor,"Forward");

  const PoseSample* hovered{};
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
    if (wholeSecond) {
      char time[16];
      std::snprintf(time,sizeof(time),"%+.0f s",pose.seconds);
      draw->AddText({current.x+7.f,current.y-7.f},Color(pose.seconds),time);
    }
  }
  draw->AddTriangleFilled({origin.x,origin.y-6.f},{origin.x-5.f,origin.y+5.f},{origin.x+5.f,origin.y+5.f},currentColor);
  draw->PopClipRect();
  if (hovered && ImGui::IsItemHovered())
    ImGui::SetTooltip("%+.2f s  ·  %.2f m forward  ·  %.2f m left",hovered->seconds,(*hovered->xy)[0],(*hovered->xy)[1]);
  if (missing) ImGui::TextDisabled("%d of %zu poses missing",missing,poses.size());
}
}
