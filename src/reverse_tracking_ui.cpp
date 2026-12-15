#include "reverse_tracking_ui.hpp"
#include "perception/workspace.hpp"
#include <algorithm>
#include <array>
#include <imgui.h>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>

namespace perception::surround
{
namespace
{
using Json = nlohmann::json;
constexpr const char *methods[]{"kf", "ekf", "sensitive"};
constexpr const char *names[]{"KF 0.35", "EKF 0.35", "KF 0.15"};
constexpr auto green = IM_COL32(50, 240, 172, 255), gold = IM_COL32(255, 195, 78, 255);
constexpr auto red = IM_COL32(255, 92, 109, 255), blue = IM_COL32(91, 205, 255, 255);

void Overlay(const Json &results)
{
  const auto a = ImGui::GetItemRectMin(), b = ImGui::GetItemRectMax();
  const float sx = (b.x - a.x) / 1600.f, sy = (b.y - a.y) / 900.f;
  auto draw = ImGui::GetWindowDrawList();
  draw->PushClipRect(a, b, true);
  for (const auto &box : results.at("boxes")) {
    const auto v = box.at("box").get<std::array<float, 4>>();
    const auto &status = box.at("status");
    const auto color = status == "kept"      ? green
                       : status == "matched" ? blue
                       : status == "switch"  ? red
                                             : gold;
    const ImVec2 top{a.x + sx * v[0], a.y + sy * v[1]}, bottom{a.x + sx * v[2], a.y + sy * v[3]};
    draw->AddRect(top, bottom, color, 2, 0, 2);
    const auto label = box.at("kind").get<std::string>() + " #" + std::to_string(box.at("id").get<int>()) +
                       (status == "switch" ? " changed" : "");
    const auto size = ImGui::CalcTextSize(label.c_str());
    const float x = std::max(a.x, std::min(top.x, b.x - size.x - 8)), y = std::max(a.y, top.y - size.y - 5);
    draw->AddRectFilled({x, y}, {x + size.x + 8, y + size.y + 5}, IM_COL32(8, 14, 23, 235), 3);
    draw->AddText({x + 4, y + 2}, color, label.c_str());
  }
  for (const auto &miss : results.at("missed")) {
    const auto v = miss.get<std::array<float, 2>>();
    const ImVec2 p{a.x + v[0] * sx, a.y + v[1] * sy};
    draw->AddCircle(p, 6, IM_COL32(15, 16, 17, 255), 16, 4);
    draw->AddCircle(p, 6, red, 16, 2);
  }
  draw->PopClipRect();
}
} // namespace

int ReverseStart(const Json &report)
{
  const auto &frames = report.at("frames");
  if (frames.size() != 122)
    throw std::runtime_error("Incomplete nuScenes maneuver recording.");
  int first = -1, best = -1;
  for (int i = 0; i < int(frames.size()); ++i) {
    const auto &row = frames.at(i);
    if (row.at("scene") != (i < 40   ? "0778"
                            : i < 81 ? "0731"
                                     : "0945") ||
        row.at("timestamp").get<long long>() <= 0)
      throw std::runtime_error("Invalid maneuver camera frame.");
    for (const auto key : methods) {
      const auto &scores = row.at(key);
      if (!scores.at("boxes").is_array() || !scores.at("missed").is_array())
        throw std::runtime_error("Missing maneuver comparison. Run the analysis again.");
    }
    const auto &kf = row.at("kf");
    const int score = kf.at("kept").get<int>() + kf.at("matched").get<int>();
    if (row.at("direction") == "reverse" && score > best) {
      first = i;
      best = score;
    }
  }
  if (first < 0)
    throw std::runtime_error("No synchronized reverse samples.");
  return first;
}

void ReverseView(const std::filesystem::path &images, const Json &report, int &index, PhotoRenderer photo)
{
  const auto &frames = report.at("frames");
  static int method{};
  static bool playing{};
  static double tick{};
  static int last = -1;
  if (last + 1 != ImGui::GetFrameCount())
    playing = false;
  last = ImGui::GetFrameCount();
  ImGui::SetNextItemWidth(205);
  constexpr const char *scenes[]{"0778 · Parking lot", "0731 · Intersection", "0945 · Roadworks"};
  int scene = index < 40 ? 0 : index < 81 ? 1 : 2;
  constexpr int boundaries[]{0, 40, 81, 122};
  if (ImGui::Combo("##Drive", &scene, scenes, 3)) {
    index = boundaries[scene];
    while (index + 1 < boundaries[scene + 1] && frames.at(index).at("direction") != "reverse")
      ++index;
    playing = false;
  }
  SameLineIfFits("KF 0.35           ");
  ImGui::SetNextItemWidth(124);
  ImGui::Combo("##Tracker", &method, names, 3);
  ImGui::SetItemTooltip("Tracker and minimum YOLOX-s confidence. Front camera with recorded ego poses.");
  int start = boundaries[scene], end = boundaries[scene + 1];
  if (ImGui::TreeNode("Reverse scores")) {
    const auto &stats = report.at("metrics").at("reverse");
    ImGui::TextWrapped("%d reverse frames in 3 drives. Cars and pedestrians within 30 m whose centers "
                       "project into the front image. Includes occluded objects.",
                       stats.at("count").get<int>());
    if (ImGui::BeginTable("##Scores", 6, ImGuiTableFlags_RowBg)) {
      for (const char *h : {"Tracker", "Matched", "Missed", "Extra", "ID kept", "ID changed"})
        ImGui::TableSetupColumn(h);
      ImGui::TableHeadersRow();
      for (int i = 0; i < 3; ++i) {
        ImGui::TableNextRow();
        ImGui::TableNextColumn();
        ImGui::TextUnformatted(names[i]);
        for (const char *k : {"matched", "missed", "extras", "kept", "switches"}) {
          ImGui::TableNextColumn();
          ImGui::Text("%d", stats.at(methods[i]).at(k).get<int>());
        }
      }
      ImGui::EndTable();
    }
    ImGui::TextWrapped(
        "Same class within 2 m. ID continuity requires matches in both this and the previous frame.");
    ImGui::TreePop();
  }
  if (ImGui::Button(playing ? "Pause" : "Play")) {
    playing = !playing;
    if (index + 1 == end)
      index = start;
    tick = ImGui::GetTime();
  }
  auto time = [&](int i) { return frames.at(i).at("seconds").get<double>(); };
  if (playing && index + 1 < end && ImGui::GetTime() - tick >= time(index + 1) - time(index)) {
    ++index;
    tick = ImGui::GetTime();
  }
  if (index + 1 == end)
    playing = false;
  SameLineIfFits("Next reverse");
  if (ImGui::Button("Next reverse")) {
    for (int i = 1; i <= end - start; ++i) {
      const int j = start + (index - start + i) % (end - start);
      if (frames.at(j).at("direction") == "reverse") {
        index = j;
        playing = false;
        break;
      }
    }
  }
  if (report.at("metrics").at("reverse").at(methods[method]).at("switches") != 0) {
    SameLineIfFits("Next ID change");
    if (ImGui::Button("Next ID change")) {
      for (int i = 1; i <= int(frames.size()); ++i) {
        const int j = (index + i) % int(frames.size());
        const auto &candidate = frames.at(j);
        if (candidate.at("direction") == "reverse" && candidate.at(methods[method]).at("switches") != 0) {
          index = j;
          scene = j < 40 ? 0 : j < 81 ? 1 : 2;
          start = boundaries[scene];
          end = boundaries[scene + 1];
          playing = false;
          break;
        }
      }
    }
    ImGui::SetItemTooltip("Jump across all three recordings to an ID change during reverse motion.");
  }
  SameLineIfFits("Frame 123            ");
  ImGui::SetNextItemWidth(-1);
  int frame = index - start + 1;
  if (ImGui::SliderInt("##Time", &frame, 1, end - start, "Frame %d", ImGuiSliderFlags_AlwaysClamp)) {
    index = start + frame - 1;
    playing = false;
  }
  const auto &row = frames.at(index);
  const auto &data = row.at(methods[method]);
  ImGui::Text("CAM_FRONT   %.2f s   ·   %s", time(index),
              row.at("direction").get_ref<const std::string &>().c_str());
  ImGui::SetItemTooltip("Reverse requires gear code 1 and longitudinal speed at or below -0.15 m/s.");
  if (row.at("speed").is_number()) {
    SameLineIfFits("-0.00 m/s");
    ImGui::Text("%+.2f m/s", row.at("speed").get<double>());
  }
  if (row.at("gear").is_number()) {
    SameLineIfFits("Gear 1");
    ImGui::Text("Gear %d", row.at("gear").get<int>());
    ImGui::SetItemTooltip("CAN sample offset   %+.1f ms", row.at("gear_ms").get<double>());
  }
  ImGui::TextWrapped(
      "Green · ID kept    Blue · matched    Amber · extra    Red · ID changed    Red ring · missed");
  const auto area = ImGui::GetContentRegionAvail();
  if (area.x < 50 || area.y < 50)
    return;
  photo(images / (std::to_string(row.at("timestamp").get<long long>()) + ".jpg"), 0, area.x, area.y);
  Overlay(data);
}
} // namespace perception::surround
