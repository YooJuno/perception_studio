#include "parking_avm_ui.hpp"
#include "industrial_image.hpp"
#include "perception/workspace.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <imgui.h>
#include <nlohmann/json.hpp>
#include <opencv2/imgcodecs.hpp>
#include <optional>
#include <stdexcept>
#include <string>

namespace perception::surround {
namespace {
namespace fs = std::filesystem;
using Json = nlohmann::json;
using Point = std::array<float, 2>;
constexpr const char* kPairs[]{"Front / Left", "Front / Right", "Rear / Left", "Rear / Right"};
constexpr ImU32 kOwn = IM_COL32(69, 230, 207, 255), kOther = IM_COL32(255, 183, 73, 255);

struct State {
  fs::path folder, maskPath;
  cv::Mat mask;
  int pair{}, match{};
  bool overview{}, manual{};
  std::array<std::optional<Point>, 2> marks;
  std::string status;
};

void Mark(ImDrawList& draw, ImVec2 p, ImU32 color)
{
  draw.AddCircle(p, 8.f, IM_COL32(12, 15, 21, 250), 16, 4);
  draw.AddCircle(p, 8.f, color, 16, 2);
  draw.AddCircleFilled(p, 2.f, color);
}

void DrawPairImage(const fs::path& path, const std::array<int, 4>& crop, State& state, int view,
                   std::array<std::optional<Point>, 2> points, float width, float height, AvmPhoto photo)
{
  photo(path, view, width, height);
  const auto start = ImGui::GetItemRectMin(), end = ImGui::GetItemRectMax();
  const float sx = (end.x-start.x) / crop[2], sy = (end.y-start.y) / crop[3];
  if (sx <= 0 || sy <= 0) return;
  if (state.manual && ImGui::IsItemHovered() && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
    const auto mouse = ImGui::GetIO().MousePos;
    const Point p{(mouse.x-start.x)/sx, (mouse.y-start.y)/sy};
    const int x = std::clamp(int(p[0]), 0, crop[2]-1), y = std::clamp(int(p[1]), 0, crop[3]-1);
    if (state.mask.at<unsigned char>(y, x)) {
      state.marks[view] = points[view] = p;
      state.status.clear();
    } else {
      state.status = "Select a point in the shared camera area.";
    }
  }
  auto& draw = *ImGui::GetWindowDrawList();
  const auto imagePoint = [&](const Point& p) { return ImVec2{start.x+p[0]*sx, start.y+p[1]*sy}; };
  draw.PushClipRect(start, end, true);
  if (points[view] && points[1-view])
    draw.AddLine(imagePoint(*points[view]), imagePoint(*points[1-view]), kOther, 2);
  if (points[1-view]) Mark(draw, imagePoint(*points[1-view]), kOther);
  if (points[view]) Mark(draw, imagePoint(*points[view]), kOwn);
  draw.PopClipRect();
}
}

void AvmAlignmentView(const Json& report, const fs::path& folder, AvmPhoto photo)
{
  static State state;
  if (state.folder != folder) {
    state.folder = folder;
    state.marks = {};
    state.match = 0;
    state.status.clear();
  }
  ImGui::SetNextItemWidth(180);
  if (ImGui::Combo("##Camera pair", &state.pair, kPairs, int(std::size(kPairs)))) {
    state.marks = {};
    state.match = 0;
    state.status.clear();
  }
  SameLineIfFits("Surround view");
  ImGui::Checkbox("Surround view", &state.overview);
  const auto& pair = report.at("pairs").at(state.pair);
  if (state.overview) {
    const auto canvas = report.at("canvas").get<std::array<int, 2>>();
    const auto area = ImGui::GetContentRegionAvail();
    if (area.x < 20 || area.y < 20) return;
    photo(folder / "surround.png", 0, area.x, area.y);
    if (pair.at("crop").is_null()) return;
    const auto crop = pair.at("crop").get<std::array<int, 4>>();
    const auto lo = ImGui::GetItemRectMin(), hi = ImGui::GetItemRectMax();
    const float sx = (hi.x-lo.x)/canvas[0], sy = (hi.y-lo.y)/canvas[1];
    ImGui::GetWindowDrawList()->AddRect({lo.x+crop[0]*sx, lo.y+crop[1]*sy},
        {lo.x+(crop[0]+crop[2])*sx, lo.y+(crop[1]+crop[3])*sy}, kOwn, 0, 0, 2);
    return;
  }
  if (pair.at("crop").is_null()) {
    ImGui::TextDisabled("These cameras have no shared ground coverage.");
    return;
  }
  const auto crop = pair.at("crop").get<std::array<int, 4>>();
  const auto stem = "pair-" + std::to_string(state.pair);
  const auto& matches = pair.at("matches");
  if (pair.contains("median_px")) {
    ImGui::TextWrapped("%d candidate matches   ·   Median %.1f px   ·   P90 %.1f px", int(matches.size()),
                       pair.at("median_px").get<double>(), pair.at("p90_px").get<double>());
  } else {
    ImGui::TextDisabled("%d candidate matches   ·   Too few for a summary", int(matches.size()));
  }
  if (pair.contains("exposure_gap_ms"))
    ImGui::TextDisabled("Exposure gap %.2f ms", pair.at("exposure_gap_ms").get<double>());
  else ImGui::TextDisabled("Exposure timestamps unavailable");
  ImGui::Checkbox("Measure manually", &state.manual);
  std::array<std::optional<Point>, 2> points = state.marks;
  if (state.manual) {
    const auto maskPath = folder / (stem + "-mask.png");
    if (state.maskPath != maskPath) {
      state.mask = industrial::ReadImage(maskPath, cv::IMREAD_GRAYSCALE);
      if (state.mask.cols != crop[2] || state.mask.rows != crop[3])
        throw std::runtime_error("Ground coverage mask unavailable. Run the analysis again.");
      state.maskPath = maskPath;
    }
    if (points[0] || points[1]) {
      SameLineIfFits("Clear points");
      if (ImGui::Button("Clear points")) points = state.marks = {};
    }
    if (points[0] && points[1]) {
      const float dx = (*points[1])[0] - (*points[0])[0], dy = (*points[1])[1] - (*points[0])[1];
      ImGui::Text("Offset %.1f px   ·   x %+.1f   y %+.1f", std::hypot(dx,dy), dx, dy);
      SameLineIfFits("Copy measurement");
      if (ImGui::Button("Copy measurement")) {
        auto a = *points[0], b = *points[1];
        a[0] += crop[0]; b[0] += crop[0]; a[1] += crop[1]; b[1] += crop[1];
        const Json data{{"manifest_sha256",report.at("input_digest")},{"frame",report.at("frame")},
                        {"cameras",pair.at("cameras")},{"canvas_px",{a,b}},{"delta_px",{dx,dy}}};
        ImGui::SetClipboardText(data.dump(2).c_str());
      }
    } else ImGui::TextWrapped("Click the same ground feature in each view.");
    if (!state.status.empty()) ImGui::TextWrapped("%s", state.status.c_str());
  } else if (!matches.empty()) {
    SameLineIfFits("Candidate 00 / 00");
    ImGui::SetNextItemWidth(std::min(160.f,ImGui::GetContentRegionAvail().x));
    int candidate = std::clamp(state.match+1,1,int(matches.size()));
    const auto format = "Match %d / " + std::to_string(matches.size());
    ImGui::SliderInt("##Feature match", &candidate, 1, int(matches.size()), format.c_str(), ImGuiSliderFlags_AlwaysClamp);
    state.match = candidate-1;
    const auto& match = matches.at(state.match);
    points = {match.at("first").get<Point>(),match.at("second").get<Point>()};
    SameLineIfFits("Offset 00.0 px");
    ImGui::Text("Offset %.1f px",match.at("separation_px").get<double>());
  }
  ImGui::TextDisabled("Cyan · this view   Amber · other view   Dimmed · outside overlap");
  const auto area = ImGui::GetContentRegionAvail(), position = ImGui::GetCursorPos();
  const bool wide = area.x >= 650.f;
  const float width = wide ? (area.x-12.f)*.5f : area.x;
  const float height = (wide ? area.y : area.y*.5f)-25.f;
  if (width < 20 || height < 20) return;
  constexpr const char* kNames[4][2]{{"Front","Left"},{"Front","Right"},{"Rear","Left"},{"Rear","Right"}};
  for (int view = 0; view < 2; ++view) {
    const float x = position.x + (wide && view ? width+12.f : 0.f);
    if (wide && view) ImGui::SetCursorPos({x,position.y});
    ImGui::TextUnformatted(kNames[state.pair][view]);
    ImGui::SetCursorPosX(x);
    DrawPairImage(folder / (stem + "-" + std::to_string(view) + ".png"), crop, state, view, points, width, height, photo);
  }
}
}
