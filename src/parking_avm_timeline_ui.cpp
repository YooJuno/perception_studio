#include "parking_avm_timeline_ui.hpp"
#include "perception/workspace.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <imgui.h>
#include <limits>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

namespace perception::surround {
namespace {
using Json = nlohmann::json;
constexpr const char* kPairs[]{"Front / Left","Front / Right","Rear / Left","Rear / Right"};
constexpr const char* kMetrics[]{"P90 offset","Median offset","Exposure gap","Match count"};
constexpr const char* kKeys[]{"p90_px","median_px","exposure_gap_ms","matches"};
constexpr const char* kUnits[]{"px","px","ms","matches"};
constexpr ImU32 kLine = IM_COL32(67, 219, 198, 255);
constexpr ImU32 kQuiet = IM_COL32(152, 170, 192, 255);

void Plot(const std::vector<float>& values, float ceiling, const Json& rows, int& selected, int metric)
{
  const int count = int(values.size());
  if (!count) return;
  const auto start = ImGui::GetCursorScreenPos();
  const float width = std::max(10.f, ImGui::GetContentRegionAvail().x);
  constexpr float height = 155.f;
  ImGui::InvisibleButton("##Sequence plot", {width,height});
  const auto* style = &ImGui::GetStyle();
  auto* draw = ImGui::GetWindowDrawList();
  draw->AddRectFilled(start, {start.x+width,start.y+height}, ImGui::GetColorU32(ImGuiCol_FrameBg), 4.f);
  const float left = start.x+8.f, right = start.x+width-8.f;
  const float top = start.y+24.f, bottom = start.y+height-23.f;
  const float spread = std::max(1.f,right-left);
  const auto x = [&](int i) { return count > 1 ? left+spread*i/(count-1) : left+spread*.5f; };
  const auto y = [&](float value) { return bottom-(bottom-top)*value/ceiling; };
  const auto label = [&](float px, float py, const char* text, ImU32 color) {
    const float w = ImGui::CalcTextSize(text).x;
    if (w < width-16.f) draw->AddText({std::clamp(px,left,start.x+width-w-8.f),py}, color,text);
  };
  char hi[40];
  if (metric == 3) std::snprintf(hi,sizeof(hi),"%.0f matches",ceiling);
  else std::snprintf(hi,sizeof(hi),"%.1f %s",ceiling,kUnits[metric]);
  label(left, start.y+5.f, hi, kQuiet);
  draw->AddLine({left,top}, {right,top}, IM_COL32(100,128,158,95));
  draw->AddLine({left,bottom}, {right,bottom}, IM_COL32(100,128,158,115));
  for (int i = 0; i < count; ++i) {
    if (!std::isfinite(values[i])) {
      draw->AddLine({x(i),bottom-4.f},{x(i),bottom+2.f},kQuiet);
      continue;
    }
    const ImVec2 here{x(i),y(values[i])};
    if (i && std::isfinite(values[i-1]))
      draw->AddLine({x(i-1),y(values[i-1])},here,kLine,1.45f);
    if (count <= 200) draw->AddCircleFilled(here,2.f,kLine,8);
  }
  if (ImGui::IsItemHovered()) {
    const auto mouse = ImGui::GetIO().MousePos;
    const int hover = std::clamp(int(std::lround((mouse.x-left)/spread*(count-1))),0,count-1);
    if (ImGui::IsMouseClicked(ImGuiMouseButton_Left)) selected = hover;
    if (std::isfinite(values[hover]))
      ImGui::SetTooltip("Frame %d  ·  %.2f %s",rows.at(hover).at("frame").get<int>()+1,values[hover],kUnits[metric]);
    else ImGui::SetTooltip("Frame %d  ·  No value",rows.at(hover).at("frame").get<int>()+1);
  }
  const float selectedX = x(selected);
  draw->AddLine({selectedX,top},{selectedX,bottom},IM_COL32(232,177,76,235),1.5f);
  if (std::isfinite(values[selected]))
    draw->AddCircleFilled({selectedX,y(values[selected])},4.f,IM_COL32(255,192,89,255),12);
  const auto first = std::to_string(rows.front().at("frame").get<int>()+1);
  const auto last = std::to_string(rows.back().at("frame").get<int>()+1);
  label(left,bottom+style->ItemSpacing.y,first.c_str(),kQuiet);
  if (count > 1) label(right-ImGui::CalcTextSize(last.c_str()).x,bottom+style->ItemSpacing.y,last.c_str(),kQuiet);
}
}

std::optional<AvmTimelinePick> DrawAvmTimeline(const Json& scan, int& selected, bool busy)
{
  static int pair{}, metric{};
  static bool groundOnly{true};
  const auto& rows = scan.at("frames");
  if (rows.empty()) return {};
  ImGui::Text("%zu sampled frames   ·   %d to %d   ·   Step %d",rows.size(),scan.at("first").get<int>()+1,
              scan.at("last").get<int>()+1,scan.at("step").get<int>());
  ImGui::SetNextItemWidth(140);
  ImGui::Combo("##Scan pair", &pair, kPairs, int(std::size(kPairs)));
  SameLineIfFits("Exposure gap");
  ImGui::SetNextItemWidth(140);
  ImGui::Combo("##Scan value", &metric, kMetrics, int(std::size(kMetrics)));
  ImGui::SetItemTooltip("Offsets summarize automatic texture matches in the shared ground projection.");
  const bool hasGround = std::any_of(rows.begin(),rows.end(),[&](const Json& row) {
    return row.at("pairs").at(pair).contains("ground");
  });
  if (hasGround) {
    SameLineIfFits("LiDAR-supported matches");
    ImGui::Checkbox("LiDAR-supported matches", &groundOnly);
  }
  const auto scores = [&](const Json& row) -> const Json& {
    const auto& pairData = row.at("pairs").at(pair);
    return hasGround && groundOnly && metric != 2 && pairData.contains("ground") ? pairData.at("ground") : pairData;
  };
  selected = std::clamp(selected,0,int(rows.size())-1);
  int worst = -1, usable = 0;
  float ceiling = 1.f;
  std::vector<float> values;
  values.reserve(rows.size());
  for (const auto& row : rows) {
    const auto& entry = scores(row);
    const float value = entry.contains(kKeys[metric]) ? entry.at(kKeys[metric]).get<float>()
                                                     : std::numeric_limits<float>::quiet_NaN();
    if (std::isfinite(value)) {
      if (worst < 0 || (metric == 3 ? value < values[worst] : value > values[worst]))
        worst = int(values.size());
      ceiling = std::max(ceiling,value);
      ++usable;
    }
    values.push_back(value);
  }
  if (metric != 3) ceiling = std::ceil(ceiling);
  Plot(values,ceiling,rows,selected,metric);
  ImGui::TextDisabled("%d of %zu samples have a value. Gray ticks mark gaps.", usable,rows.size());
  const auto& row = rows.at(selected);
  const auto& entry = scores(row);
  if (row.contains("error"))
    ImGui::TextWrapped("Frame %d · %s", row.at("frame").get<int>()+1, row.at("error").get_ref<const std::string&>().c_str());
  else if (entry.contains("p90_px"))
    ImGui::TextWrapped("Frame %d   ·   %d matches   ·   Median %.1f px   ·   P90 %.1f px",
                       row.at("frame").get<int>()+1,entry.at("matches").get<int>(),
                       entry.at("median_px").get<double>(),entry.at("p90_px").get<double>());
  else ImGui::TextWrapped("Frame %d   ·   %d matches",row.at("frame").get<int>()+1,entry.value("matches",0));
  if (row.contains("recorded_frame")) {
    SameLineIfFits("Dataset frame 0000");
    ImGui::TextDisabled("Dataset frame %d",row.at("recorded_frame").get<int>());
  }
  const auto& pairData = row.at("pairs").at(pair);
  if (pairData.contains("exposure_gap_ms")) {
    SameLineIfFits("Exposure gap 100.0 ms");
    ImGui::TextDisabled("Exposure gap %.2f ms",pairData.at("exposure_gap_ms").get<double>());
  }
  ImGui::BeginDisabled(busy || row.contains("error"));
  const bool showSelected = ImGui::Button("Open selected frame");
  ImGui::EndDisabled();
  const auto* worstLabel = metric == 3 ? "Open fewest matches" : "Open largest value";
  SameLineIfFits(worstLabel);
  ImGui::BeginDisabled(busy || worst < 0);
  const bool showWorst = ImGui::Button(worstLabel);
  ImGui::EndDisabled();
  if (!showSelected && !showWorst) return {};
  const auto& item = rows.at(showWorst ? worst : selected);
  return AvmTimelinePick{item.at("frame").get<int>(),pair,item.at("frame_source_sha256").get<std::string>(),
                         hasGround ? std::optional<bool>(groundOnly) : std::nullopt};
}
}
