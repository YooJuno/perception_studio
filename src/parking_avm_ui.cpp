#include "parking_avm_ui.hpp"
#include "parking_avm_grid_ui.hpp"
#include "parking_avm_measurements.hpp"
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
#include <utility>

namespace perception::surround {
namespace {
namespace fs = std::filesystem;
using Json = nlohmann::json;
using Point = AvmPoint;
constexpr const char* kPairs[]{"Front / Left", "Front / Right", "Rear / Left", "Rear / Right"};
constexpr ImU32 kOwn = IM_COL32(69, 230, 207, 255), kOther = IM_COL32(255, 183, 73, 255);

struct State {
  fs::path folder, maskPath, storage;
  cv::Mat mask;
  int pair{}, match{};
  bool overview{}, map{}, manual{}, groundOnly{true};
  std::array<std::optional<Point>, 2> marks;
  std::vector<AvmMeasurement> saved;
  std::optional<AvmMeasurement> pending;
  std::string status;
};

void SavedMeasurements(State& state, const Json& report, bool busy, const std::function<void(int)>& openFrame)
{
  SameLineIfFits("Saved measurements (000)");
  const auto label = "Saved measurements (" + std::to_string(state.saved.size()) + ")##SavedAvm";
  if (ImGui::Button(label.c_str())) {
    state.saved = LoadAvmMeasurements(state.storage);
    ImGui::OpenPopup("Saved views");
  }
  const float popupWidth = std::min(525.f, ImGui::GetMainViewport()->WorkSize.x - 28.f);
  ImGui::SetNextWindowSize({popupWidth, 0}, ImGuiCond_Always);
  if (!ImGui::BeginPopup("Saved views")) return;
  if (state.saved.empty()) ImGui::TextDisabled("Save a manual measurement to review it again.");
  else {
    if (ImGui::Button("Copy CSV")) ImGui::SetClipboardText(AvmMeasurementsCsv(state.saved, report).c_str());
    std::optional<AvmMeasurement> open, remove;
    const float tableHeight = ImGui::GetTextLineHeightWithSpacing() * std::min(9.f, float(state.saved.size()+1));
    if (ImGui::BeginTable("##Measurements", 4, ImGuiTableFlags_RowBg | ImGuiTableFlags_ScrollY, {0, tableHeight})) {
      ImGui::TableSetupColumn("Frame", ImGuiTableColumnFlags_WidthFixed, 68.f);
      ImGui::TableSetupColumn("Cameras");
      ImGui::TableSetupColumn("Offset", ImGuiTableColumnFlags_WidthFixed, 78.f);
      ImGui::TableSetupColumn("##Remove", ImGuiTableColumnFlags_WidthFixed, 63.f);
      ImGui::TableSetupScrollFreeze(0, 1);
      ImGui::TableHeadersRow();
      ImGuiListClipper clipper;
      clipper.Begin(int(state.saved.size()));
      while (clipper.Step()) {
        for (int row = clipper.DisplayStart; row < clipper.DisplayEnd; ++row) {
          const auto& entry = state.saved[row];
          ImGui::PushID(entry.id.c_str());
          ImGui::TableNextRow();
          ImGui::TableNextColumn();
          ImGui::BeginDisabled(busy);
          if (ImGui::Selectable(std::to_string(entry.frame+1).c_str(), false, ImGuiSelectableFlags_NoAutoClosePopups))
            open = entry;
          ImGui::SetItemTooltip("Open saved points in this frame");
          ImGui::EndDisabled();
          ImGui::TableNextColumn();
          ImGui::TextUnformatted(kPairs[entry.pair]);
          ImGui::TableNextColumn();
          ImGui::Text("%.1f px", entry.Distance());
          ImGui::TableNextColumn();
          if (ImGui::SmallButton("Remove")) remove = entry;
          ImGui::PopID();
        }
      }
      ImGui::EndTable();
    }
    if (remove) {
      try {
        RemoveAvmMeasurement(state.storage, *remove);
        state.saved = LoadAvmMeasurements(state.storage);
      } catch (const std::exception& error) {
        ImGui::TextWrapped("%s", error.what());
      }
    }
    if (open) {
      state.pending = open;
      if (open->frame != report.at("frame").get<int>() ||
          (!open->frameDigest.empty() && !report.contains("frame_source_sha256")))
        openFrame(open->frame);
      ImGui::CloseCurrentPopup();
    }
  }
  ImGui::EndPopup();
}

void RestoreMeasurement(State& state, const Json& report)
{
  if (!state.pending || state.pending->frame != report.at("frame").get<int>() ||
      (!state.pending->frameDigest.empty() && !report.contains("frame_source_sha256"))) return;
  const auto entry = std::exchange(state.pending, {}).value();
  state.overview = state.map = false;
  state.manual = true;
  state.pair = entry.pair;
  state.match = 0;
  state.marks = {};
  state.status.clear();
  const auto digest = report.value("frame_source_sha256", std::string{});
  const auto& savedCrop = report.at("pairs").at(entry.pair).at("crop");
  if ((!entry.frameDigest.empty() && entry.frameDigest != digest) || savedCrop.is_null()) {
    state.status = "The source frame has changed. The saved points apply to the earlier frame.";
    return;
  }
  const auto crop = savedCrop.get<std::array<int, 4>>();
  for (int i = 0; i < 2; ++i)
    state.marks[i] = Point{entry.points[i][0]-crop[0], entry.points[i][1]-crop[1]};
}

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

void AvmAlignmentView(const Json& report, const fs::path& folder, const fs::path& measurementRoot, AvmPhoto photo,
                      bool busy, const std::function<void(int)>& openFrame, int requestedPair,
                      std::optional<bool> requestedGroundOnly)
{
  static State state;
  if (state.folder != folder) {
    const auto storage = AvmMeasurementsPath(measurementRoot, report);
    auto saved = LoadAvmMeasurements(storage);
    state.folder = folder;
    if (state.storage != storage) {
      state.storage = storage;
      state.pending.reset();
    }
    state.saved = std::move(saved);
    state.marks = {};
    state.match = 0;
    state.status.clear();
  }
  if (requestedPair >= 0) {
    state.pair = requestedPair;
    state.match = 0;
    state.manual = state.overview = state.map = false;
    state.pending.reset();
    state.marks = {};
    state.status.clear();
    if (requestedGroundOnly) state.groundOnly = *requestedGroundOnly;
  }
  ImGui::SetNextItemWidth(180);
  if (ImGui::Combo("##Camera pair", &state.pair, kPairs, int(std::size(kPairs)))) {
    state.marks = {};
    state.match = 0;
    state.status.clear();
  }
  SameLineIfFits("Surround view");
  if (ImGui::Checkbox("Surround view",&state.overview) && state.overview) state.map = false;
  if (report.value("lidar_grid",false)) {
    SameLineIfFits("LiDAR map");
    if (ImGui::Checkbox("LiDAR map",&state.map) && state.map) state.overview = false;
  }
  SavedMeasurements(state, report, busy, openFrame);
  RestoreMeasurement(state, report);
  if (state.map && report.value("lidar_grid",false)) {
    DrawAvmGrid(report,folder,photo);
    return;
  }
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
  const bool hasGround = pair.contains("ground");
  if (hasGround) {
    if (ImGui::Checkbox("LiDAR-supported matches", &state.groundOnly)) state.match = 0;
    ImGui::SetItemTooltip("Both points need nearby floor returns and no closer elevated return at either camera pixel.");
  }
  const bool groundOnly = hasGround && state.groundOnly;
  const auto& scope = groundOnly ? pair.at("ground") : pair;
  const auto& allMatches = pair.at("matches");
  std::vector<const Json*> matches;
  for (const auto& match : allMatches)
    if (!groundOnly || match.value("ground_status",std::string{}) == "supported") matches.push_back(&match);
  const auto count = std::to_string(matches.size()) +
      (groundOnly ? "/" + std::to_string(allMatches.size()) + " ground-supported" : " candidate matches");
  if (scope.contains("median_px")) {
    ImGui::TextWrapped("%s   ·   Median %.1f px   ·   P90 %.1f px",count.c_str(),
                       scope.at("median_px").get<double>(),scope.at("p90_px").get<double>());
  } else {
    ImGui::TextDisabled("%s   ·   Too few for a summary",count.c_str());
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
      if (ImGui::Button("Clear points")) {
        points = state.marks = {};
        state.status.clear();
      }
    }
    if (points[0] && points[1]) {
      const float dx = (*points[1])[0] - (*points[0])[0], dy = (*points[1])[1] - (*points[0])[1];
      ImGui::Text("Offset %.1f px   ·   x %+.1f   y %+.1f", std::hypot(dx,dy), dx, dy);
      auto a = *points[0], b = *points[1];
      a[0] += crop[0]; b[0] += crop[0]; a[1] += crop[1]; b[1] += crop[1];
      const AvmMeasurement measurement{{}, report.at("frame").get<int>(), state.pair, {a,b},
                                      report.value("frame_source_sha256", std::string{}),
                                      pair.value("exposure_gap_ms", -1.)};
      const auto save = [&] {
        try {
          SaveAvmMeasurement(state.storage, measurement, report);
          state.saved = LoadAvmMeasurements(state.storage);
          state.status = "Measurement saved.";
          return true;
        } catch (const std::exception& error) {
          state.status = error.what();
          return false;
        }
      };
      SameLineIfFits("Save measurement");
      if (ImGui::Button("Save measurement")) save();
      const int next = measurement.frame+1;
      if (next < report.at("frame_count").get<int>()) {
        SameLineIfFits("Save & next");
        ImGui::BeginDisabled(busy);
        if (ImGui::Button("Save & next") && save()) openFrame(next);
        ImGui::EndDisabled();
      }
      SameLineIfFits("Copy measurement");
      if (ImGui::Button("Copy measurement")) {
        ImGui::SetClipboardText(AvmMeasurementJson(measurement, report).dump(2).c_str());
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
    const auto& match = *matches.at(state.match);
    points = {match.at("first").get<Point>(),match.at("second").get<Point>()};
    SameLineIfFits("Offset 00.0 px");
    ImGui::Text("Offset %.1f px",match.at("separation_px").get<double>());
    if (hasGround && !groundOnly) {
      const auto status = match.at("ground_status").get<std::string>();
      if (status != "supported") {
        SameLineIfFits("Closer LiDAR return");
        ImGui::TextDisabled("%s",status == "foreground_return" ? "Closer LiDAR return" : "No nearby floor return");
      }
    }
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
