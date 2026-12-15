#include "parking_gaps_ui.hpp"
#include "perception/workspace.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <imgui.h>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

namespace perception::surround
{
namespace
{
using Json = nlohmann::json;
constexpr auto cyan = IM_COL32(56, 213, 235, 255);
constexpr auto orange = IM_COL32(255, 163, 78, 255);
constexpr auto white = IM_COL32(245, 249, 255, 255);
constexpr auto gray = IM_COL32(141, 159, 182, 255);

float Error(const Json &row, const char *model, int steps)
{
  const auto &actual = row.at("reference").at(steps - 1);
  const auto &pred = row.at(model).at(steps - 1);
  return std::hypot(actual.at(0).get<float>() - pred.at(0).get<float>(),
                    actual.at(1).get<float>() - pred.at(1).get<float>());
}

void Graph(const Json &row, int steps)
{
  const auto area = ImGui::GetContentRegionAvail();
  if (area.x < 150 || area.y < 95)
    return;
  std::array<std::vector<ImVec2>, 4> paths;
  constexpr std::array<const char *, 4> keys{"past", "reference", "kf", "ekf"};
  constexpr std::array<ImU32, 4> colors{gray, white, cyan, orange};
  float left = -.5f, right = .5f, top = .5f, bottom = -.5f;
  for (int i = 0; i < 4; ++i) {
    if (i)
      paths[i].push_back({0, 0});
    for (int j = 0; j < (i ? steps : 11); ++j) {
      const auto p = row.at(keys[i]).at(j).get<std::array<float, 2>>();
      left = std::min(left, p[0]);
      right = std::max(right, p[0]);
      top = std::max(top, p[1]);
      bottom = std::min(bottom, p[1]);
      paths[i].push_back({p[0], p[1]});
    }
  }
  const auto start = ImGui::GetCursorScreenPos();
  ImGui::InvisibleButton("##GapPlot", area);
  auto *draw = ImGui::GetWindowDrawList();
  draw->AddRectFilled(start, ImGui::GetItemRectMax(), IM_COL32(14, 24, 35, 255), 6.f);
  const float scale = std::min((area.x - 60) / (right - left), (area.y - 60) / (top - bottom));
  const ImVec2 origin{start.x + .5f * (area.x - (right + left) * scale),
                      start.y + .5f * (area.y + (top + bottom) * scale)};
  const float grid = scale < 12 ? 5.f : scale < 55 ? 1.f : .5f;
  const auto line = IM_COL32(55, 73, 91, 125);
  for (float x = origin.x - std::floor((origin.x - start.x) / (grid * scale)) * grid * scale;
       x < start.x + area.x; x += grid * scale)
    draw->AddLine({x, start.y}, {x, start.y + area.y}, line);
  for (float y = origin.y - std::floor((origin.y - start.y) / (grid * scale)) * grid * scale;
       y < start.y + area.y; y += grid * scale)
    draw->AddLine({start.x, y}, {start.x + area.x, y}, line);
  draw->AddText({start.x + 12, start.y + 10}, gray, grid == 5 ? "5 m grid" : grid == 1 ? "1 m grid" : "0.5 m grid");
  draw->AddText({start.x + area.x - 100, start.y + 10}, gray, "^ Heading");
  for (int i = 0; i < 4; ++i) {
    auto &path = paths[i];
    for (auto &p : path)
      p = {origin.x + p.x * scale, origin.y - p.y * scale};
    draw->AddPolyline(path.data(), int(path.size()), colors[i], 0, i == 1 ? 5.f : i == 3 ? 1.6f : 3.f);
    if (i)
      draw->AddCircle(path.back(), 11.f - 2 * i, colors[i], 24, 2.f);
  }
  draw->AddCircleFilled(origin, 5, white);
  draw->AddText({origin.x + 7, origin.y - 17}, white, "0 s");
}
}

void ParkingGapsView(const Json &report)
{
  static int seconds = 2, index = 0;
  static std::string group = "Reverse estimate";
  const auto &scores = report.at("metrics");
  ImGui::TextWrapped("Dragon Lake Parking   ·   DJI 0001   ·   %.1f s   ·   Hide positions after 2 s of history",
                     report.at("duration_s").get<double>());
  if (ImGui::RadioButton("1 s gap", seconds == 1))
    seconds = 1;
  ImGui::SameLine();
  if (ImGui::RadioButton("2 s gap", seconds == 2))
    seconds = 2;
  SameLineIfFits("How to read");
  if (ImGui::TreeNode("How to read")) {
    ImGui::TextWrapped("Known track IDs and positions at 5 Hz. No detection or association errors. "
                       "Direction uses the first second of withheld motion along the annotated heading. "
                       "Reverse is inferred, without a gear signal. Windows overlap.");
    ImGui::TreePop();
  }
  const int steps = seconds * 5;
  if (ImGui::BeginTable("##ParkingGapScores", 6, ImGuiTableFlags_RowBg)) {
    ImGui::TableSetupColumn("Motion", ImGuiTableColumnFlags_WidthFixed, 140.f);
    for (const char *name : {"Cases", "Tracks", "Hold", "KF", "EKF"})
      ImGui::TableSetupColumn(name);
    ImGui::TableHeadersRow();
    for (auto key : {"Reverse estimate", "Forward estimate", "Slow or turning", "Pedestrian"}) {
      if (!scores.contains(key))
        continue;
      const auto &s = scores.at(key);
      ImGui::TableNextRow();
      ImGui::TableNextColumn();
      if (ImGui::Selectable(key, group == key, ImGuiSelectableFlags_SpanAllColumns)) {
        group = key;
        index = 0;
      }
      for (auto col : {"count", "agents"}) {
        ImGui::TableNextColumn();
        ImGui::Text("%d", s.at(col).get<int>());
      }
      for (auto model : {"hold", "kf", "ekf"}) {
        ImGui::TableNextColumn();
        const auto &e = s.at(model).at(seconds - 1);
        ImGui::Text("%.3f m", e.at("fde").get<double>());
        ImGui::SetItemTooltip("Mean path error %.3f m\n95th percentile end error %.3f m",
                              e.at("ade").get<double>(), e.at("p95").get<double>());
      }
    }
    ImGui::EndTable();
  }
  ImGui::TextDisabled("Mean end error in meters. Hold keeps the last position.");
  const auto &frames = report.at("frames");
  std::vector<const Json *> cases;
  for (const auto &row : frames)
    if (row.at("group") == group)
      cases.push_back(&row);
  if (cases.empty())
    return;
  const int count = int(cases.size());
  index = std::clamp(index, 0, count - 1);
  if (ImGui::Button("Largest error")) {
    float largest = -1;
    for (int i = 0; i < count; ++i) {
      const float value = std::max(Error(*cases[i], "kf", steps), Error(*cases[i], "ekf", steps));
      if (value > largest) {
        largest = value;
        index = i;
      }
    }
  }
  SameLineIfFits("Case   0000 / 0000");
  int number = index + 1;
  ImGui::SetNextItemWidth(-1);
  if (ImGui::SliderInt("##GapCase", &number, 1, count, ("Case %d / " + std::to_string(count)).c_str(),
                       ImGuiSliderFlags_AlwaysClamp))
    index = number - 1;
  const auto &sample = *cases.at(index);
  ImGui::TextColored(ImGui::ColorConvertU32ToFloat4(gray), "History · %.2f s", sample.at("timestamp").get<double>());
  SameLineIfFits("Recorded");
  ImGui::TextColored(ImGui::ColorConvertU32ToFloat4(white), "Recorded");
  SameLineIfFits("KF 0.000 m");
  ImGui::TextColored(ImGui::ColorConvertU32ToFloat4(cyan), "KF %.3f m", Error(sample, "kf", steps));
  SameLineIfFits("EKF 0.000 m");
  ImGui::TextColored(ImGui::ColorConvertU32ToFloat4(orange), "EKF %.3f m", Error(sample, "ekf", steps));
  Graph(sample, steps);
}
}
