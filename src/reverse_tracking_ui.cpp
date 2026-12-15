#include "reverse_tracking_ui.hpp"
#include "reverse_maneuver_ui.hpp"
#include "perception/workspace.hpp"
#include <algorithm>
#include <array>
#include <imgui.h>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <vector>

namespace perception::surround
{
namespace
{
using Json = nlohmann::json;
constexpr const char *methods[]{"kf", "ekf", "sensitive"};
constexpr const char *names[]{"KF 0.35", "EKF 0.35", "KF 0.15"};
constexpr auto green = IM_COL32(50, 240, 172, 255), gold = IM_COL32(255, 195, 78, 255);
constexpr auto red = IM_COL32(255, 92, 109, 255), blue = IM_COL32(91, 205, 255, 255);

constexpr const char *views[]{"All views", "Front left", "Front",     "Front right",
                              "Rear left", "Rear",       "Rear right"};

void Overlay(const Json &results, ImVec2 a, ImVec2 b, bool compact = false)
{
  const float sx = (b.x - a.x) / 1600.f, sy = (b.y - a.y) / 900.f;
  auto draw = ImGui::GetWindowDrawList();
  draw->PushClipRect(a, b, true);
  struct Caption {
    ImVec2 lo, hi;
    ImU32 color;
    std::string text;
  };
  std::vector<Caption> captions;
  for (const auto &box : results.at("boxes")) {
    const auto v = box.at("box").get<std::array<float, 4>>();
    const auto &status = box.at("status");
    const auto color = status == "kept"      ? green
                       : status == "matched" ? blue
                       : status == "switch"  ? red
                                             : gold;
    const ImVec2 top{a.x + sx * v[0], a.y + sy * v[1]}, bottom{a.x + sx * v[2], a.y + sy * v[3]};
    draw->AddRect(top, bottom, color, 2, 0, compact ? 1.5f : 2.f);
    const auto label = (compact ? std::string("#") : box.at("kind").get<std::string>() + " #") +
                       std::to_string(box.at("id").get<int>()) +
                       (status == "switch" ? (compact ? "!" : " changed") : "");
    const auto size = ImGui::CalcTextSize(label.c_str());
    const float w = size.x + 6, h = size.y + 4;
    if (w > b.x - a.x)
      continue;
    const float x = std::clamp(top.x, a.x, b.x - w);
    for (const float y : {top.y - h, bottom.y, top.y, top.y - 2 * h}) {
      if (y < a.y || y + h > b.y || (compact && y < a.y + h && x < a.x + 95))
        continue;
      if (std::any_of(captions.begin(), captions.end(), [&](const Caption &item) {
            return x < item.hi.x && x + w > item.lo.x && y < item.hi.y && y + h > item.lo.y;
          }))
        continue;
      captions.push_back({{x, y}, {x + w, y + h}, color, label});
      break;
    }
  }
  for (const auto &caption : captions) {
    draw->AddRectFilled(caption.lo, caption.hi, IM_COL32(8, 14, 23, 235), 3);
    draw->AddText({caption.lo.x + 3, caption.lo.y + 2}, caption.color, caption.text.c_str());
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
    const bool surround = report.contains("cameras") && report.at("cameras").size() == 6;
    if (surround) {
      if (row.at("filenames").size() != 6 || row.at("offset_ms").size() != 6)
        throw std::runtime_error("Incomplete camera group.");
      for (const auto &value : row.at("filenames")) {
        const auto &name = value.get_ref<const std::string &>();
        if (name.size() < 5 || name.compare(name.size() - 4, 4, ".jpg") != 0 ||
            name.find_first_not_of("0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_.+-") !=
                std::string::npos)
          throw std::runtime_error("Invalid camera image filename.");
      }
    }
    for (const auto key : methods) {
      const auto &scores = row.at(key);
      if (surround && scores.at("views").size() != 6)
        throw std::runtime_error("Missing view scores.");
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
  const bool surround = report.contains("cameras") && report.at("cameras").size() == 6;
  static int method{}, camera{};
  static bool paths{};
  static const Json *previous{};
  const bool changed = previous != &report;
  if (changed) {
    camera = 0;
    previous = &report;
  }
  static bool playing{};
  static double tick{};
  static int last = -1;
  if (changed || last + 1 != ImGui::GetFrameCount())
    playing = false;
  last = ImGui::GetFrameCount();
  ImGui::SetNextItemWidth(205);
  constexpr const char *scenes[]{"0778 · Parking lot", "0731 · Intersection", "0945 · Roadworks"};
  int scene = index < 40 ? 0 : index < 81 ? 1 : 2;
  constexpr int boundaries[]{0, 40, 81, 122};
  if (ImGui::Combo("##Drive", &scene, scenes, 3)) {
    index = boundaries[scene];
    for (int j = index; j < boundaries[scene + 1]; ++j) {
      const bool available = paths && report.contains("maneuvers")
                             ? Maneuver(frames.at(j)) != nullptr : frames.at(j).at("direction") == "reverse";
      if (available) {
        index = j;
        break;
      }
    }
    playing = false;
  }
  SameLineIfFits("KF 0.35           ");
  ImGui::SetNextItemWidth(124);
  ImGui::Combo("##Tracker", &method, names, 3);
  ImGui::SetItemTooltip("Tracker and minimum YOLOX-s confidence. Recorded ego poses.");
  if (surround) {
    SameLineIfFits("Front right        ");
    ImGui::SetNextItemWidth(145);
    ImGui::Combo("##Direction", &camera, views, 7);
    ImGui::SetItemTooltip("Click any image to zoom. Click again to return to all six cameras.");
  }
  int start = boundaries[scene], end = boundaries[scene + 1];
  if (report.contains("maneuvers")) {
    SameLineIfFits("Maneuver paths");
    if (ImGui::Checkbox("Maneuver paths", &paths)) {
      playing = false;
      if (paths && !Maneuver(frames.at(index))) {
        for (int j = start; j < end; ++j)
          if (Maneuver(frames.at(j))) { index = j; break; }
      }
      if (paths && surround) camera = 5;
    }
  }
  const bool path_mode = report.contains("maneuvers") && paths;
  if (path_mode) {
    if (ManeuverScores(report, index)) {
      scene = index < 40 ? 0 : index < 81 ? 1 : 2;
      start = boundaries[scene];
      end = boundaries[scene+1];
      playing = false;
    }
  } else if (ImGui::TreeNode("Reverse scores")) {
    const auto &stats = report.at("metrics").at("reverse");
    ImGui::TextWrapped("%d reverse frames in 3 drives. Cars and pedestrians within 30 m whose centers "
                       "project into %s. Includes occluded objects.",
                       stats.at("count").get<int>(),
                       surround ? "any of six images (455 x 256)" : "the front image (1600 x 900)");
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
      if (path_mode ? Maneuver(frames.at(j)) != nullptr : frames.at(j).at("direction") == "reverse") {
        index = j;
        playing = false;
        break;
      }
    }
  }
  if (!path_mode && report.at("metrics").at("reverse").at(methods[method]).at("switches") != 0) {
    SameLineIfFits("Next ID change");
    if (ImGui::Button("Next ID change")) {
      for (int i = 1; i <= int(frames.size()); ++i) {
        const int j = (index + i) % int(frames.size());
        const auto &candidate = frames.at(j);
        if (candidate.at("direction") == "reverse" && candidate.at(methods[method]).at("switches") != 0) {
          index = j;
          camera = 0;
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
  ImGui::Text("%s   %.2f s   ·   %s", surround ? views[camera] : "CAM_FRONT", time(index),
              row.at("direction").get_ref<const std::string &>().c_str());
  ImGui::SetItemTooltip("Reverse requires gear code 1 and longitudinal speed at or below -0.15 m/s.");
  if (surround && camera) {
    SameLineIfFits("Offset +00.0 ms");
    ImGui::TextDisabled("Offset %+.1f ms", row.at("offset_ms").at(camera - 1).get<double>());
    ImGui::SetItemTooltip("Image capture time relative to the front camera.");
  }
  const auto* maneuver = path_mode ? Maneuver(row) : nullptr;
  if (maneuver) {
    SameLineIfFits("-0.00 m/s");
    ImGui::Text("%+.2f m/s", maneuver->at("speed_mps").get<double>());
    ImGui::SetItemTooltip("Speed received %.1f ms before camera capture.",
                          maneuver->at("input_age_ms").at("pose").get<double>());
  } else if (row.at("speed").is_number()) {
    SameLineIfFits("-0.00 m/s");
    ImGui::Text("%+.2f m/s", row.at("speed").get<double>());
  }
  if (row.at("gear").is_number()) {
    SameLineIfFits("Gear 1");
    ImGui::Text("Gear %d", maneuver ? 1 : row.at("gear").get<int>());
    if (maneuver)
      ImGui::SetItemTooltip("Gear received %.1f ms before camera capture.",
                            maneuver->at("input_age_ms").at("gear").get<double>());
    else
      ImGui::SetItemTooltip("CAN sample offset   %+.1f ms", row.at("gear_ms").get<double>());
  }
  if (maneuver) {
    ImGui::TextWrapped("Road wheel %+.1f°   ·   1 s endpoint error %.1f cm   ·   %s",
                       maneuver->at("wheel_deg").get<double>(), 100 * maneuver->at("bicycle").at("end_m").get<double>(),
                       maneuver->at("continuous_reverse").get<bool>() ? "Continued reversing" : "Slowed or changed direction");
    ImGui::SetItemTooltip("Steering-wheel angle %+.1f°, received %.1f ms before camera capture.",
                          maneuver->at("steering_wheel_deg").get<double>(),
                          maneuver->at("input_age_ms").at("steering").get<double>());
  } else if (path_mode) {
    const auto state = row.at("maneuver").is_object() ? row.at("maneuver").at("status").get<std::string>() : "not_reverse";
    const char* reason = state == "unconfirmed_reverse" ? "Gear and speed available at capture did not both confirm reverse."
                         : state == "missing_input" ? "A CAN sample is missing near this frame."
                         : state == "reference_gap" ? "The next second lacks continuous CAN and pose measurements."
                         : state == "steering_out_of_range" ? "Steering is outside the bicycle model range."
                         : "Select a reverse frame to compare paths.";
    ImGui::TextWrapped("%s", reason);
  } else {
    ImGui::TextWrapped(
        "Green · ID kept    Blue · matched    Amber · extra    Red · ID changed    Red ring · missed");
  }
  const auto area = ImGui::GetContentRegionAvail(), origin = ImGui::GetCursorPos();
  if (area.x < 50 || area.y < 50)
    return;
  const bool wide = maneuver && area.x > 735.f && area.y >= 200.f;
  const float plot = !maneuver ? 0.f : wide ? std::min(area.x * .43f, area.y - 48.f)
                                         : std::min(area.x, area.y * .51f);
  const float photo_width = wide ? area.x - plot - 12.f : area.x;
  const float photo_height = maneuver && !wide ? std::max(50.f, area.y - plot - 42.f) : area.y;
  const auto finish = [&] {
    if (!maneuver) return;
    if (wide) ImGui::SetCursorPos({origin.x + photo_width + 12.f,origin.y});
    else ImGui::SetCursorPosX(origin.x + (area.x-plot)*.5f);
    DrawManeuver(*maneuver, plot, report.at("maneuvers").at("wheelbase").get<float>());
  };
  const auto filename = std::to_string(row.at("timestamp").get<long long>()) + ".jpg";
  if (!surround || camera) {
    const auto path = surround ? images / "views" / row.at("filenames").at(camera - 1).get<std::string>()
                               : images / "images" / filename;
    photo(path, 0, photo_width, photo_height);
    Overlay(surround ? data.at("views").at(camera - 1) : data, ImGui::GetItemRectMin(),
            ImGui::GetItemRectMax());
    if (surround && ImGui::IsItemClicked())
      camera = 0;
    finish();
    return;
  }
  photo(images / "mosaic" / filename, 0, photo_width, photo_height);
  const auto a = ImGui::GetItemRectMin(), b = ImGui::GetItemRectMax();
  const float w = (b.x - a.x) / 3.f, h = (b.y - a.y) / 2.f;
  auto draw = ImGui::GetWindowDrawList();
  for (int i = 0; i < 6; ++i) {
    const ImVec2 lo{a.x + (i % 3) * w, a.y + (i / 3) * h}, hi{lo.x + w, lo.y + h};
    Overlay(data.at("views").at(i), lo, hi, true);
    const char *name = views[i + 1];
    const auto size = ImGui::CalcTextSize(name);
    draw->AddRectFilled(lo, {lo.x + size.x + 10, lo.y + size.y + 6}, IM_COL32(8, 14, 23, 218));
    draw->AddText({lo.x + 5, lo.y + 3}, IM_COL32_WHITE, name);
    if (ImGui::IsItemHovered() && ImGui::IsMouseHoveringRect(lo, hi)) {
      ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
      draw->AddRect(lo, hi, blue, 0, 0, 2);
      if (ImGui::IsMouseClicked(0))
        camera = i + 1;
    }
  }
  finish();
}
} // namespace perception::surround
