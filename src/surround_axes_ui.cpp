#include "surround_axes_ui.hpp"
#include "perception/workspace.hpp"
#include <algorithm>
#include <cmath>
#include <imgui.h>
#include <nlohmann/json.hpp>
#include <string>

namespace perception::surround
{
namespace
{
using Json = nlohmann::json;
constexpr ImU32 areaColor = IM_COL32(255, 179, 78, 255), fittedColor = IM_COL32(55, 235, 218, 255);

void Plot(const Json &sample, float side)
{
  ImGui::InvisibleButton("##Axes", {side, side});
  const auto corner = ImGui::GetItemRectMin();
  const ImVec2 center{corner.x + .5f * side, corner.y + .5f * side};
  auto *draw = ImGui::GetWindowDrawList();
  draw->AddRectFilled(corner, ImGui::GetItemRectMax(), IM_COL32(13, 22, 31, 255), 6);
  draw->PushClipRect(corner, ImGui::GetItemRectMax(), true);
  const float scale = side / 6;
  const double rad = std::acos(-1.) / 180.;
  const double ego = sample.at("ego_deg").get<double>() * rad;
  for (int i = 1; i < 3; ++i)
    draw->AddCircle(center, i * scale, IM_COL32(50, 68, 85, 255), 80);
  draw->AddText({corner.x + 9, corner.y + 7}, IM_COL32_WHITE, "1 m rings");
  for (const auto &p : sample.at("points")) {
    double x = p.at(0).get<double>(), y = p.at(1).get<double>();
    ImVec2 at{center.x + scale * float(x * std::sin(ego) - y * std::cos(ego)),
              center.y - scale * float(x * std::cos(ego) + y * std::sin(ego))};
    draw->AddCircleFilled(at, 2.7f, IM_COL32(164, 188, 213, 225));
  }
  auto axis = [&](const char *key, float length, ImU32 color, float width) {
    const double angle = sample.at(key).get<double>() * rad - ego;
    const float dx = -float(std::sin(angle)) * length * scale;
    const float dy = -float(std::cos(angle)) * length * scale;
    draw->AddLine({center.x - dx, center.y - dy}, {center.x + dx, center.y + dy}, color, width);
  };
  axis("reference", 2.8f, IM_COL32_WHITE, 5.f);
  axis("area", 2.45f, areaColor, 3.6f);
  axis("lshape", 2.1f, fittedColor, 2.2f);
  draw->PopClipRect();
}
}

void AxesView(const Json &report, int &index, const AxisCamera &photo)
{
  const auto &samples = report.at("frames");
  const int n = int(samples.size());
  index = std::clamp(index, 0, n - 1);
  ImGui::TextWrapped("Car observations within 30 m   ·   %d observed   ·   %d supported   ·   %d scored",
                     report.at("observed").get<int>(), report.at("supported").get<int>(), n);
  if (ImGui::BeginTable("##AxisScores", 4, ImGuiTableFlags_RowBg)) {
    for (auto text : {"Axis fit", "Median", "90th pct.", "Within 10 deg"})
      ImGui::TableSetupColumn(text);
    ImGui::TableHeadersRow();
    auto line = [&](const char *key, const char *label, ImU32 color) {
      const auto &s = report.at("metrics").at(key);
      ImGui::TableNextRow();
      ImGui::TableNextColumn();
      ImGui::TextColored(ImGui::ColorConvertU32ToFloat4(color), "%s", label);
      for (auto q : {"median", "p90"}) {
        ImGui::TableNextColumn();
        ImGui::Text("%.2f deg", s.at(q).get<double>());
      }
      ImGui::TableNextColumn();
      ImGui::Text("%d / %d", s.at("within10").get<int>(), n);
    };
    line("area", "Min area", areaColor);
    line("lshape", "L-shape", fittedColor);
    ImGui::EndTable();
  }
  if (ImGui::Button("Next large error")) {
    for (int i = 1; i <= n; ++i) {
      int j = (index + i) % n;
      if (samples.at(j).at("lshape_error").get<double>() >= 30.) {
        index = j;
        break;
      }
    }
  }
  ImGui::SetItemTooltip("L-shape axis error of at least 30 degrees.");
  SameLineIfFits("Next disagreement");
  if (ImGui::Button("Next disagreement")) {
    for (int i = 1; i <= n; ++i) {
      int j = (index + i) % n;
      const auto &s = samples.at(j);
      if (std::abs(std::remainder(s.at("area").get<double>() - s.at("lshape").get<double>(), 180.)) >= 20.) {
        index = j;
        break;
      }
    }
  }
  ImGui::SetItemTooltip("Fitted axes differ by at least 20 degrees.");
  SameLineIfFits("Case 1234 / 1234");
  int pos = index + 1;
  ImGui::SetNextItemWidth(-1);
  if (ImGui::SliderInt("##AxisCase", &pos, 1, n, ("Case %d / " + std::to_string(n)).c_str(),
                       ImGuiSliderFlags_AlwaysClamp))
    index = pos - 1;
  const auto &s = samples.at(index);
  int frame = s.at("index").get<int>();
  ImGui::TextWrapped("%s   ·   Frame %d   ·   %d returns   ·   White reference axis, front/back ambiguous",
                     s.at("scene").get_ref<const std::string &>().c_str(), frame + 1, s.at("returns").get<int>());
  ImGui::TextColored(ImGui::ColorConvertU32ToFloat4(areaColor), "Min area error %.1f deg", s.at("area_error").get<double>());
  SameLineIfFits("L-shape error 90.0 deg");
  ImGui::TextColored(ImGui::ColorConvertU32ToFloat4(fittedColor), "L-shape error %.1f deg", s.at("lshape_error").get<double>());
  const auto start = ImGui::GetCursorPos(), size = ImGui::GetContentRegionAvail();
  if (size.y < 60 || size.x < 100)
    return;
  const bool wide = size.x > 670;
  const float side = wide ? std::min(size.y, size.x * .43f) : std::min(size.y * .52f, size.x);
  photo(frame, s.at("camera").get<int>(), s.at("id").get<int>(),
        wide ? size.x - side - 10 : size.x, wide ? size.y : size.y - side - 6);
  ImGui::SetCursorPos({start.x + (wide ? size.x - side : (size.x - side) * .5f),
                       start.y + (wide ? 0 : size.y - side)});
  Plot(s, side);
}
}
