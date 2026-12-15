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

void Plot(const Json &sample, float side, bool headings)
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
  draw->AddText({corner.x + 9, corner.y + 7}, IM_COL32_WHITE, "White reference · 1 m rings");
  for (const auto &p : sample.at("points")) {
    double x = p.at(0).get<double>(), y = p.at(1).get<double>();
    ImVec2 at{center.x + scale * float(x * std::sin(ego) - y * std::cos(ego)),
              center.y - scale * float(x * std::cos(ego) + y * std::sin(ego))};
    draw->AddCircleFilled(at, 2.7f, IM_COL32(164, 188, 213, 225));
  }
  auto axis = [&](const char *key, float length, ImU32 color, float width) {
    if (sample.at(key).is_null()) return;
    const double angle = sample.at(key).get<double>() * rad - ego;
    const float dx = -float(std::sin(angle)) * length * scale;
    const float dy = -float(std::cos(angle)) * length * scale;
    const ImVec2 end{center.x + dx, center.y + dy};
    if (headings) {
      draw->AddLine(center, end, color, width);
      const float ux = dx / (length * scale), uy = dy / (length * scale);
      draw->AddTriangleFilled(end, {end.x - 11*ux + 5*uy, end.y - 11*uy - 5*ux},
                             {end.x - 11*ux - 5*uy, end.y - 11*uy + 5*ux}, color);
    } else {
      draw->AddLine({center.x - dx, center.y - dy}, end, color, width);
    }
  };
  if (headings) {
    axis("reference_heading", 2.8f, IM_COL32_WHITE, 4.f);
    axis("motion", 2.45f, areaColor, 3.f);
    axis("heading", 2.1f, fittedColor, 2.5f);
  } else {
    axis("reference", 2.8f, IM_COL32_WHITE, 5.f);
    axis("area", 2.45f, areaColor, 3.6f);
    axis("lshape", 2.1f, fittedColor, 2.2f);
  }
  draw->PopClipRect();
}
}

void AxesView(const Json &report, int &index, const AxisCamera &photo)
{
  const auto &samples = report.at("frames");
  const int n = int(samples.size());
  index = std::clamp(index, 0, n - 1);
  static int mode{};
  const bool supports_heading = report.contains("heading_metrics");
  if (supports_heading) {
    ImGui::RadioButton("Body axis", &mode, 0);
    ImGui::SameLine();
    ImGui::RadioButton("Heading", &mode, 1);
  }
  const bool heading = supports_heading && mode == 1;
  const auto &metrics = report.at(heading ? "heading_metrics" : "metrics");
  if (heading)
    ImGui::TextWrapped("%d comparable headings   ·   %d estimates without current velocity evidence",
                       metrics.at("common").get<int>(), metrics.at("retained").get<int>());
  else
    ImGui::TextWrapped("Cars within 30 m   ·   %d observed   ·   %d supported   ·   %d scored",
                       report.at("observed").get<int>(), report.at("supported").get<int>(), n);
  if (ImGui::BeginTable("##AxisScores", 5, ImGuiTableFlags_RowBg)) {
    for (auto text : {heading ? "Heading" : "Axis fit", "Scored", "Median", "90th pct.",
                      heading ? "Reversed 150°+" : "Within 10°"})
      ImGui::TableSetupColumn(text);
    ImGui::TableHeadersRow();
    auto line = [&](const char *key, const char *label, ImU32 color) {
      const auto &score = metrics.at(key);
      ImGui::TableNextRow();
      ImGui::TableNextColumn();
      ImGui::TextColored(ImGui::ColorConvertU32ToFloat4(color), "%s", label);
      ImGui::TableNextColumn();
      ImGui::Text("%d / %d", heading ? score.at("count").get<int>() : n, n);
      for (auto q : {"median", "p90"}) {
        ImGui::TableNextColumn();
        if (score.at(q).is_null()) ImGui::TextDisabled("—");
        else ImGui::Text("%.1f°", score.at(q).get<double>());
      }
      ImGui::TableNextColumn();
      if (heading) {
        ImGui::Text("%d / %d", score.at("common_reversed").get<int>(), metrics.at("common").get<int>());
        ImGui::SetItemTooltip("Same observations where both methods show an estimated heading.");
      } else
        ImGui::Text("%d / %d", score.at("within10").get<int>(), n);
    };
    line(heading ? "motion" : "area", heading ? "Motion sign" : "Min area", areaColor);
    line(heading ? "heading" : "lshape", heading ? "Track continuity" : "L-shape", fittedColor);
    ImGui::EndTable();
  }
  auto advance = [&](const char *label, const char *tooltip, const auto &accept) {
    if (ImGui::Button(label)) {
      for (int i = 1; i <= n; ++i) {
        const int j = (index + i) % n;
        if (accept(samples.at(j))) {
          index = j;
          break;
        }
      }
    }
    ImGui::SetItemTooltip("%s", tooltip);
  };
  if (heading) {
    advance("Next reversed heading", "At least one estimate is 150 degrees or more from the labeled heading.",
            [](const Json &s) {
              return (!s.at("motion_error").is_null() && s.at("motion_error").get<double>() >= 150.) ||
                     (!s.at("heading_error").is_null() && s.at("heading_error").get<double>() >= 150.);
            });
    SameLineIfFits("Next retained heading");
    advance("Next retained heading", "Track heading with no current aligned velocity for choosing a sign.",
            [](const Json &s) { return !s.at("heading").is_null() && s.at("motion").is_null(); });
  } else {
    advance("Next large error", "L-shape axis error of at least 30 degrees.",
            [](const Json &s) { return s.at("lshape_error").get<double>() >= 30.; });
    SameLineIfFits("Next disagreement");
    advance("Next disagreement", "Fitted axes differ by at least 20 degrees.", [](const Json &s) {
      return std::abs(std::remainder(s.at("area").get<double>() - s.at("lshape").get<double>(), 180.)) >= 20.;
    });
  }
  SameLineIfFits("Case 1234 / 1234");
  int pos = index + 1;
  ImGui::SetNextItemWidth(-1);
  if (ImGui::SliderInt("##AxisCase", &pos, 1, n, ("Case %d / " + std::to_string(n)).c_str(),
                       ImGuiSliderFlags_AlwaysClamp))
    index = pos - 1;
  const auto &sample = samples.at(index);
  const int frame = sample.at("index").get<int>();
  ImGui::TextWrapped("%s   ·   Frame %d   ·   Vehicle #%d   ·   %d returns",
                     sample.at("scene").get_ref<const std::string &>().c_str(), frame + 1,
                     sample.at("id").get<int>(), sample.at("returns").get<int>());
  auto error = [&](const char *key, const char *label, ImU32 color) {
    const auto &value = sample.at(key);
    if (value.is_null()) ImGui::TextDisabled("%s unavailable", label);
    else ImGui::TextColored(ImGui::ColorConvertU32ToFloat4(color), "%s %.1f°", label, value.get<double>());
  };
  if (heading) {
    error("motion_error", "Motion error", areaColor);
    SameLineIfFits("Track error 180.0°");
    error("heading_error", "Track error", fittedColor);
    if (!sample.at("longitudinal_mps").is_null()) {
      SameLineIfFits("Along heading -20.00 m/s");
      ImGui::TextDisabled("Along heading %+.2f m/s", sample.at("longitudinal_mps").get<double>());
    }
  } else {
    error("area_error", "Min area error", areaColor);
    SameLineIfFits("L-shape error 90.0°");
    error("lshape_error", "L-shape error", fittedColor);
  }
  const auto start = ImGui::GetCursorPos(), size = ImGui::GetContentRegionAvail();
  if (size.y < 60 || size.x < 100)
    return;
  const bool wide = size.x > 670;
  const float side = wide ? std::min(size.y, size.x * .43f) : std::min(size.y * .52f, size.x);
  photo(frame, sample.at("camera").get<int>(), sample.at("id").get<int>(),
        wide ? size.x - side - 10 : size.x, wide ? size.y : size.y - side - 6);
  ImGui::SetCursorPos({start.x + (wide ? size.x - side : (size.x - side) * .5f),
                       start.y + (wide ? 0 : size.y - side)});
  Plot(sample, side, heading);
}
}
