#include "reverse_maneuver_ui.hpp"
#include "perception/workspace.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <imgui.h>
#include <nlohmann/json.hpp>
#include <vector>

namespace perception::surround {
namespace {
using Json = nlohmann::json;
using Pose = std::array<float,3>;
constexpr ImU32 white = IM_COL32(234,242,250,255), cyan = IM_COL32(47,236,210,255);
constexpr ImU32 amber = IM_COL32(244,178,74,255), gray = IM_COL32(121,145,170,255);
constexpr const char* methods[]{"straight","bicycle","replay"};
constexpr const char* labels[]{"Straight","Hold steering","CAN replay"};
constexpr ImU32 colors[]{gray, cyan, amber};

std::array<ImVec2,4> Corners(const Pose& xy, float wheelbase)
{
  const float front = wheelbase + .80f, rear = .80f, half = .87f;
  const float c = std::cos(xy[2]), s = std::sin(xy[2]);
  const auto p = [&](float x, float y) { return ImVec2{xy[0] + c*x - s*y, xy[1] + s*x + c*y}; };
  return {p(front,half),p(front,-half),p(-rear,-half),p(-rear,half)};
}
}

const Json* Maneuver(const Json& row)
{
  const auto found = row.find("maneuver");
  if (found == row.end() || !found->is_object() || found->at("status") != "scored") return nullptr;
  return &*found;
}

bool ManeuverScores(const Json& report, int& frame)
{
  if (!ImGui::TreeNode("Maneuver scores")) return false;
  int scored = 0, continuous = 0, candidate = 0;
  double largest = -1.;
  std::array<double,3> pos{}, yaw{};
  const auto& frames = report.at("frames");
  for (int i = 0; i < int(frames.size()); ++i) {
    const auto* test = Maneuver(frames.at(i));
    if (!test) continue;
    ++scored;
    continuous += test->at("continuous_reverse").get<bool>();
    const auto error = test->at("bicycle").at("end_m").get<double>();
    if (error > largest) {
      largest = error;
      candidate = i;
    }
    for (int j = 0; j < 3; ++j) {
      const auto& model = test->at(methods[j]);
      pos[j] += model.at("end_m").get<double>();
      yaw[j] += model.at("yaw_deg").get<double>();
    }
  }
  ImGui::TextWrapped("%d / %d starts scored   ·   %d continued reversing for 1 s", scored,
                    report.at("metrics").at("reverse").at("count").get<int>(), continuous);
  if (scored && ImGui::BeginTable("##Maneuver metrics", 3, ImGuiTableFlags_RowBg)) {
    for (auto label : {"Model","Mean endpoint error","Mean heading error"}) ImGui::TableSetupColumn(label);
    ImGui::TableHeadersRow();
    for (int j = 0; j < 3; ++j) {
      ImGui::TableNextRow();
      ImGui::TableNextColumn();
      ImGui::TextColored(ImGui::ColorConvertU32ToFloat4(colors[j]), "%s", labels[j]);
      ImGui::TableNextColumn();
      ImGui::Text("%.1f cm", 100 * pos[j] / scored);
      ImGui::TableNextColumn();
      ImGui::Text("%.2f°", yaw[j] / scored);
    }
    ImGui::EndTable();
  }
  ImGui::TextDisabled("CAN replay uses the recorded speed and steering during the next second.");
  ImGui::BeginDisabled(!scored);
  const auto jump = ImGui::Button("Largest endpoint error");
  ImGui::SetItemTooltip("Jump to the largest endpoint error for the hold-steering forecast.");
  ImGui::EndDisabled();
  if (jump) frame = candidate;
  ImGui::TreePop();
  return jump;
}

void DrawManeuver(const Json& sample, float side, float wheelbase)
{
  if (side < 120.f) return;
  const auto ref = sample.at("reference").get<std::vector<Pose>>();
  std::array<std::vector<Pose>,3> estimates;
  for (int j = 0; j < 3; ++j)
    estimates[j] = sample.at(methods[j]).at("path").get<std::vector<Pose>>();
  if (ref.size() != 21 || std::any_of(estimates.begin(),estimates.end(),[&](const auto& path){
        return path.size() != ref.size();
      })) return;
  static float future = 1.f;
  const float left = ImGui::GetCursorPosX();
  ImGui::SetNextItemWidth(side);
  ImGui::SliderFloat("##Maneuver time", &future, 0.f, 1.f, "%.2f s", ImGuiSliderFlags_AlwaysClamp);
  future = std::round(future*20.f)/20.f;
  const auto step = static_cast<int>(std::lround(future*20.f));
  const auto room = ImGui::GetContentRegionAvail();
  const auto canvas = std::min(side, room.y - 36.f);
  if (canvas < 100.f) return;
  ImGui::SetCursorPosX(left);
  const auto anchor = ImGui::GetCursorScreenPos();
  const ImVec2 end{anchor.x + canvas, anchor.y + canvas};
  ImGui::Dummy({canvas,canvas});
  auto* draw = ImGui::GetWindowDrawList();
  draw->AddRectFilled(anchor,end,IM_COL32(13,21,29,255),5);
  draw->PushClipRect(anchor,end,true);
  float lo = -1.f;
  for (const std::vector<Pose>* path : std::array<const std::vector<Pose>*,3>{&ref,&estimates[1],&estimates[2]})
    for (const auto& xy : *path)
      for (const auto& corner : Corners(xy,wheelbase)) lo = std::min(lo,corner.x);
  const float hi = wheelbase + 1.f;
  const float scale = (canvas - 32.f) / (hi-lo+1.f);
  const auto project = [&](float x, float y) {
    return ImVec2{anchor.x + canvas*.5f - y*scale, anchor.y + 16.f + (hi-x)*scale};
  };
  for (int x = int(std::ceil(lo)); float(x) <= hi; ++x)
    draw->AddLine(project(x,-4),project(x,4),IM_COL32(42,58,70,165),1);
  for (int y = -4; y <= 4; ++y)
    draw->AddLine(project(lo,y),project(hi,y),IM_COL32(42,58,70,165),1);
  const auto footprint = [&](const Pose& pose, ImU32 color, float width, bool fill) {
    const auto box = Corners(pose,wheelbase);
    ImVec2 corners[4];
    for (int k = 0; k < 4; ++k) corners[k] = project(box[k].x,box[k].y);
    if (fill) draw->AddConvexPolyFilled(corners,4,color);
    else draw->AddPolyline(corners,4,color,ImDrawFlags_Closed,width);
  };
  for (int i = 0; i <= step; i += 3)
    footprint(estimates[1][i],IM_COL32(47,236,210,28),1,true);
  footprint(ref[0],gray,1,false);
  footprint(ref[step],white,1.8f,false);
  footprint(estimates[1][step],cyan,1.8f,false);
  const auto trace = [&](const std::vector<Pose>& history, ImU32 color, float width) {
    std::vector<ImVec2> points;
    for (int i = 0; i <= step; ++i) points.push_back(project(history[i][0],history[i][1]));
    draw->AddPolyline(points.data(),int(points.size()),color,0,width);
    draw->AddCircleFilled(points.back(),3.f,color,10);
  };
  trace(estimates[0],gray,1.3f);
  trace(ref,white,3.6f);
  trace(estimates[1],cyan,2.3f);
  trace(estimates[2],amber,1.3f);
  draw->AddText({anchor.x+8,anchor.y+7},white,"Front");
  draw->AddText({anchor.x+8,end.y-21},white,"Rear");
  const auto bar = ImVec2{end.x-scale-12,end.y-12};
  draw->AddLine(bar,{bar.x+scale,bar.y},white,2.f);
  draw->AddText({bar.x,end.y-28},white,"1 m");
  draw->PopClipRect();
  const auto swatch = [](ImU32 color, const char* text) {
    ImGui::TextColored(ImGui::ColorConvertU32ToFloat4(color),"%s",text);
  };
  ImGui::SetCursorPosX(left);
  swatch(white,"Recorded");
  SameLineIfFits("Hold steering");
  swatch(cyan,"Hold steering");
  SameLineIfFits("CAN replay");
  swatch(amber,"CAN replay");
  SameLineIfFits("Straight");
  swatch(gray,"Straight");
}
}
