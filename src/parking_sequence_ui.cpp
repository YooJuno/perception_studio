#include "parking_sequence_ui.hpp"
#include "perception/workspace.hpp"
#include <algorithm>
#include <cfloat>
#include <array>
#include <cmath>
#include <imgui.h>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>

namespace perception::surround
{
namespace
{
using Json = nlohmann::json;
constexpr auto teal = IM_COL32(36, 247, 201, 255);
constexpr auto amber = IM_COL32(255, 188, 78, 255);
constexpr auto red = IM_COL32(255, 93, 107, 255);

void Entrance(const Json &corners, ImU32 color, ImVec2 origin, float side, std::string label = {})
{
  auto point = [&](int index) {
    const auto p = corners.at(index).get<std::array<float, 2>>();
    return ImVec2{origin.x + side * p[0] / 600, origin.y + side * p[1] / 600};
  };
  const auto a = point(0), b = point(1);
  auto *draw = ImGui::GetWindowDrawList();
  draw->AddLine(a, b, IM_COL32(0, 0, 0, 165), 5);
  draw->AddLine(a, b, color, 3);
  for (int i = 0; i < 2; ++i) {
    const auto start = point(i);
    draw->AddCircleFilled(start, 3, color);
    if (corners.size() == 4) {
      auto end = point(3 - i);
      draw->AddLine(start, {start.x + .28f * (end.x - start.x), start.y + .28f * (end.y - start.y)}, color,
                    2);
    }
  }
  if (label.empty())
    return;
  const auto size = ImGui::CalcTextSize(label.c_str());
  if (side < size.x + 10 || side < size.y + 6)
    return;
  float x = std::clamp((a.x + b.x - size.x) / 2, origin.x, origin.x + side - size.x - 10);
  float y = std::clamp((a.y + b.y - size.y) / 2, origin.y, origin.y + side - size.y - 6);
  draw->AddRectFilled({x, y}, {x + size.x + 10, y + size.y + 6}, IM_COL32(9, 18, 27, 235), 3);
  draw->AddText({x + 5, y + 3}, color, label.c_str());
}

struct ParkingModel {
  const char *title;
  const char *metric;
  const char *boxes;
  const char *pairs;
  const char *help;
  int minimum;
};

constexpr ParkingModel models[] = {
    {"Past + current", "causal", "causal", "causal_pairs",
     "Current image and the previous 0.65 s. Wheel and IMU samples never come from the future.", 3},
    {"Single frame", "markings", "markings", "marking_pairs", "Paint markings in this image only.", 0},
    {"Offline", "temporal", "temporal", "temporal_pairs",
     "Uses earlier and later images to reconstruct slot entrances.", 5},
    {"VPS-Net", "vps", "detected", "pairs", "Network predictions with occupancy estimates.", 0},
};

bool HasLabel(const Json &matches, int label)
{
  return std::any_of(matches.begin(), matches.end(), [&](const Json &pair) { return pair.at(1) == label; });
}

void CompareSingle(const Json &frames, const Json &counts, int &index, bool &playing, bool &showTruth)
{
  auto jump = [&](const char *name, const char *key, bool gained) {
    ImGui::BeginDisabled(counts.at(key) == 0);
    if (ImGui::Button(name)) {
      for (int step = 1; step <= int(frames.size()); ++step) {
        const int j = (index + step) % int(frames.size());
        const auto &row = frames.at(j);
        const auto &found = row.at(gained ? "causal_pairs" : "marking_pairs");
        const auto &other = row.at(gained ? "marking_pairs" : "causal_pairs");
        if (std::any_of(found.begin(), found.end(), [&](const Json &p) {
              return !HasLabel(other, p.at(1).get<int>());
            })) {
          playing = false;
          index = j;
          showTruth = true;
          break;
        }
      }
    }
    ImGui::EndDisabled();
  };
  ImGui::TextWrapped("Compared with single frame   ·   %d shared   ·   %d gained   ·   %d lost",
                     counts.at("shared").get<int>(), counts.at("gained").get<int>(), counts.at("lost").get<int>());
  jump("Next gain", "gained", true);
  SameLineIfFits("Next loss");
  jump("Next loss", "lost", false);
}

void MotionCheck(const Json &frames, const Json &stats, int &index, bool &playing)
{
  if (!ImGui::TreeNode("Camera vs. vehicle motion"))
    return;
  const auto &motion = stats.at("motion_check");
  ImGui::TextWrapped("Camera alignment   %d / %d intervals   ·   Opposite directions   %d / %d moving",
                     motion.at("aligned").get<int>(), motion.at("intervals").get<int>(),
                     motion.at("conflicts").get<int>(), motion.at("moving").get<int>());
  ImGui::SetItemTooltip("Image alignment uses no wheel or IMU input. Direction requires both speeds to "
                        "reach 0.25 m/s. Wheel sign does not confirm the gear.");
  const auto &row = frames.at(index).at("motion_check");
  if (ImGui::BeginTable("##ParkingMotion", 5, ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingStretchProp)) {
    for (auto header : {"Motion", "Camera", "Sensor", "Median gap", "P95 gap"})
      ImGui::TableSetupColumn(header);
    ImGui::TableHeadersRow();
    auto metric = [&](int component, const char *label, const char *key) {
      ImGui::TableNextRow();
      ImGui::TableNextColumn();
      ImGui::TextUnformatted(label);
      auto number = [](const Json &v) {
        ImGui::TableNextColumn();
        if (v.is_number()) ImGui::Text("%.3f", v.get<double>());
        else ImGui::TextDisabled("-");
      };
      number(row.is_null() || row.at("visual").is_null() ? Json{} : row.at("visual").at(component));
      number(row.is_null() ? Json{} : row.at(key));
      number(motion.at(key).at("median"));
      number(motion.at(key).at("p95"));
    };
    metric(0, "Speed (m/s)", "wheel_mps");
    metric(1, "Yaw (rad/s)", "gyro_rad_s");
    ImGui::EndTable();
  }
  ImGui::TextDisabled("Wheel speed and IMU   ·   Absolute differences across paired intervals");
  if (motion.at("wheel_mps").at("count") != 0 && ImGui::Button("Largest speed gap")) {
    double largest = -1;
    for (int i = 1; i < int(frames.size()); ++i) {
      const auto &m = frames.at(i).at("motion_check");
      if (m.at("visual").is_null() || m.at("wheel_mps").is_null()) continue;
      const auto gap = std::abs(m.at("visual").at(0).get<double>() - m.at("wheel_mps").get<double>());
      if (gap > largest) {
        largest = gap;
        index = i;
        playing = false;
      }
    }
  }
  if (motion.at("conflicts") != 0) {
    SameLineIfFits("Next direction mismatch");
    if (ImGui::Button("Next direction mismatch")) {
      for (int i = 1; i <= int(frames.size()); ++i) {
        const int j = (index + i) % int(frames.size());
        if (j && frames.at(j).at("motion_check").at("conflict").get<bool>()) {
          index = j;
          playing = false;
          break;
        }
      }
    }
  }
  ImGui::TreePop();
}
} // namespace

int SequenceStart(const Json &report)
{
  const auto &frames = report.at("frames");
  const auto recording = report.value("recording", "data3");
  const auto &metrics = report.at("metrics");
  if (!metrics.contains("vps") || !metrics.contains("markings"))
    throw std::runtime_error("Missing parking baseline.");
  const bool causal = metrics.contains("causal");
  if (causal) {
    const auto &summary = metrics.at("causal");
    for (auto name : {"gained", "lost", "shared"})
      (void)summary.at("single_frame").at(name).get<int>();
    for (auto name : {"matched", "labels", "predictions", "excluded", "linked", "tracks", "flips",
                      "recovered", "resets", "wheel_fallbacks"})
      (void)summary.at(name).get<int>();
  }
  if (recording == "local") {
    if (!causal || frames.size() < 2 || frames.size() > 3000)
      throw std::runtime_error("Incomplete local recording.");
  } else {
    const auto expected = report.at("quick").get<bool>() ? 120u : recording == "data1" ? 1426u : 1870u;
    if ((recording != "data1" && recording != "data3") || frames.size() != expected)
      throw std::runtime_error("Incomplete ParkRecon3D sequence.");
  }
  long long previous = -1;
  int first = 0, best = 0;
  for (int i = 0; i < int(frames.size()); ++i) {
    const auto &row = frames.at(i);
    const auto stamp = row.at("timestamp_ns").get<long long>();
    if (stamp <= previous)
      throw std::runtime_error("Invalid AVM timestamp.");
    previous = stamp;
    if (report.at("metrics").contains("motion_check")) {
      const auto &check = row.at("motion_check");
      if (i == 0 ? !check.is_null() : !check.is_object())
        throw std::runtime_error("Invalid parking motion interval.");
      if (i) {
        if (!check.at("visual").is_null())
          (void)check.at("visual").get<std::array<double, 2>>();
        (void)check.at("conflict").get<bool>();
        for (auto key : {"wheel_mps", "gyro_rad_s"})
          if (!check.at(key).is_null() && !check.at(key).is_number())
            throw std::runtime_error("Invalid parking sensor reading.");
      }
    }
    if (causal) {
      (void)row.at("causal_reset").get<bool>();
      (void)row.at("causal_fallback").get<bool>();
    }
    for (const auto &model : models) {
      if (!metrics.contains(model.metric))
        continue;
      const auto &boxes = row.at(model.boxes);
      const auto &pairs = row.at(model.pairs);
      if (!boxes.is_array() || pairs.is_null() != row.at("truth").is_null() ||
          (!pairs.is_null() && !pairs.is_array()))
        throw std::runtime_error("Invalid parking annotation.");
      for (const auto &obj : boxes) {
        (void)obj.at("polygon").get<std::array<std::array<float, 2>, 4>>();
        if (model.minimum && (!obj.at("inferred").is_boolean() || obj.at("support").get<int>() < model.minimum))
          throw std::runtime_error("Invalid support for parking track.");
        if (obj.at("id").get<int>() < 1)
          throw std::runtime_error("Invalid parking track.");
      }
      for (const auto &pair : pairs)
        if (pair.at(0).get<std::size_t>() >= boxes.size() ||
            pair.at(1).get<std::size_t>() >= row.at("truth").size())
          throw std::runtime_error("Invalid parking match.");
    }
    // Open on a useful part of the sequence, keeping the full timeline available.
    const int matches = int(row.at("marking_pairs").size());
    const int score = matches * 2 - int(row.at("markings").size()) + int(!row.at("pairs").empty()) +
                      int(!row.at("wheel").is_null() && !row.at("gyro_z").is_null());
    if (matches >= 2 && score > best && i + 10 < int(frames.size())) {
      best = score;
      first = i;
    }
  }
  return first;
}

void SequenceView(const std::filesystem::path &images, const Json &report, int &index,
                  PhotoRenderer photo, bool show_analysis)
{
  static bool playing{}, showTruth{}, showGeometry{};
  static int preferred = 0;
  static const Json *previous = nullptr;
  if (previous != &report) {
    playing = false;
    preferred = 0;
    showTruth = showGeometry = false;
    previous = &report;
  }
  static double tick{};
  static int lastFrame = -1;
  if (ImGui::GetFrameCount() != lastFrame + 1)
    playing = false;
  lastFrame = ImGui::GetFrameCount();
  const auto &frames = report.at("frames");
  const int count = int(frames.size());
  index = std::clamp(index, 0, count - 1);
  auto stamp = [&](int i) { return frames.at(i).at("timestamp_ns").get<long long>(); };
  const auto &stats = report.at("metrics");
  const bool available = stats.contains("temporal");
  int selected = preferred;
  if (!stats.contains(models[selected].metric))
    selected = available ? 2 : 1;
  if (playing && index + 1 < count && ImGui::GetTime() - tick >= 1.e-9 * (stamp(index + 1) - stamp(index))) {
    ++index;
    tick = ImGui::GetTime();
  }
  if (index == count - 1)
    playing = false;
  const auto &style = ImGui::GetStyle();
  const float footer = ImGui::GetFrameHeight() + 2.f * style.WindowPadding.y;
  const float height = -footer - style.ItemSpacing.y;
  struct EndChild { ~EndChild() { ImGui::EndChild(); } };

  const auto draw_analysis = [&] {
    ImGui::SetNextItemWidth(176);
    if (ImGui::BeginCombo("##ParkingMethod", models[selected].title)) {
      for (int i = 0; i < int(std::size(models)); ++i) {
        if (!stats.contains(models[i].metric))
          continue;
        if (ImGui::Selectable(models[i].title, selected == i))
          selected = preferred = i;
        ImGui::SetItemTooltip("%s", models[i].help);
      }
      ImGui::EndCombo();
    }
    const auto &method = models[selected];
    ImGui::SetItemTooltip("%s", method.help);
    ImGui::Checkbox("Reference errors", &showTruth);
    const bool temporal = method.minimum > 0;
    const bool causal = selected == 0;
    const bool local = report.value("recording", "") == "local";
    const bool vps = selected == 3;
    const auto &summary = stats.at(method.metric);
    const auto geometry = summary.find("geometry");
    const bool hasGeometry = geometry != summary.end();
    if (hasGeometry) {
      SameLineIfFits("Slot shape");
      ImGui::Checkbox("Slot shape", &showGeometry);
      ImGui::SetItemTooltip("Compare the reference markings in white with the predicted entrance and sides.");
    }
    const auto &motion = causal ? summary : stats;
    const char *detections = method.boxes;
    const char *pairs = method.pairs;
    SameLineIfFits("1234/5678 matched");
    if (summary.at("excluded") == count)
      ImGui::TextDisabled("No reference labels");
    else
      ImGui::Text("%d / %d matched", summary.at("matched").get<int>(), summary.at("labels").get<int>());
    if (ImGui::TreeNode("Sequence scores")) {
      auto scores = [](const char *label, const Json &s) {
        ImGui::TextWrapped("%s   ·   %d matched   ·   %d predictions   ·   %d labeled   ·   %d skipped", label,
                           s.at("matched").get<int>(), s.at("predictions").get<int>(),
                           s.at("labels").get<int>(), s.at("excluded").get<int>());
      };
      if (available && ImGui::BeginTable("##ParkingComparison", 3, ImGuiTableFlags_RowBg)) {
        ImGui::TableSetupColumn(report.at("quick").get<bool>() ? "First 120" : "Full recording",
                                ImGuiTableColumnFlags_WidthStretch);
        ImGui::TableSetupColumn("Precision", ImGuiTableColumnFlags_WidthFixed);
        ImGui::TableSetupColumn("Recall", ImGuiTableColumnFlags_WidthFixed);
        ImGui::TableHeadersRow();
        auto modelRow = [&](const char *label, const Json &metric) {
          ImGui::TableNextRow();
          ImGui::TableNextColumn();
          ImGui::TextUnformatted(label);
          for (auto name : {"precision", "recall"}) {
            ImGui::TableNextColumn();
            if (metric.at(name).is_number())
              ImGui::Text("%.1f%%", 100 * metric.at(name).get<double>());
            else
              ImGui::TextDisabled("n/a");
          }
        };
        for (const auto &model : models)
          if (stats.contains(model.metric))
            modelRow(model.title, stats.at(model.metric));
        ImGui::EndTable();
      }
      if (causal && summary.at("excluded") != count)
        CompareSingle(frames, summary.at("single_frame"), index, playing, showTruth);
      scores("All", summary);
      if (local) {
        const auto &reverse = summary.at("reverse");
        ImGui::TextWrapped("Reverse   ·   %d frames   ·   %d scored   ·   %d / %d entrances   ·   %d extra",
                           stats.at("reverse_frames").get<int>(), reverse.at("scored").get<int>(),
                           reverse.at("matched").get<int>(), reverse.at("labels").get<int>(),
                           reverse.at("predictions").get<int>() - reverse.at("matched").get<int>());
        ImGui::SetItemTooltip("Requires reverse gear and four wheel speeds at or below -0.9 km/h.");
        if (vps) {
          for (const auto *key : {"all_occupancy", "reverse_occupancy"}) {
            const auto &occ = summary.at(key);
            if (occ.at("labeled") != 0)
              ImGui::TextWrapped("%s   ·   %d labeled matches   ·   %d / %d correct   ·   %d false vacant",
                                 key[0] == 'a' ? "Occupancy" : "Reverse occupancy", occ.at("labeled").get<int>(),
                                 occ.at("correct").get<int>(), occ.at("classified").get<int>(),
                                 occ.at("false_vacant").get<int>());
          }
        }
      }
      if (!available && summary.at("precision").is_number() && summary.at("recall").is_number())
        ImGui::Text("Precision %.1f%%   Recall %.1f%%", 100 * summary.at("precision").get<double>(),
                    100 * summary.at("recall").get<double>());
      if (summary.contains("after_preview"))
        scores("After frame 120", summary.at("after_preview"));
      ImGui::TextWrapped("%d IDs   ·   %d linked   ·   %d reacquired   ·   %d registration resets",
                         summary.at("tracks").get<int>(), summary.at("linked").get<int>(),
                         summary.at("recovered").get<int>(), motion.at("resets").get<int>());
      if (motion.contains("wheel_fallbacks"))
        ImGui::TextWrapped("Wheel + IMU fallback on %d intervals. Wheel readings assumed in km/h.",
                           motion.at("wheel_fallbacks").get<int>());
      if (hasGeometry)
        ImGui::TextWrapped("Slot shape   ·   %d scored   ·   Direction median %.1f° / p90 %.1f°   ·   Width median %.0f cm   ·   %d wrong side",
                           geometry->at("matched").get<int>(), geometry->at("direction_median").get<double>(),
                           geometry->at("direction_p90").get<double>(), 100 * geometry->at("width_median").get<double>(),
                           geometry->at("wrong_side").get<int>());
      if (!local)
        ImGui::TextWrapped("Both entrance points within 0.4 m. Track IDs and occupancy are predictions.");
      ImGui::TreePop();
    }
    if (stats.contains("motion_check"))
      MotionCheck(frames, stats, index, playing);
    auto advance = [&](const char *title, const char *key) {
      if (ImGui::Button(title)) {
        for (int i = 1; i <= count; ++i) {
          const int j = (index + i) % count;
          const auto &row = frames.at(j);
          bool match = key == nullptr ? !row.at(pairs).empty()
                                      : std::any_of(row.at(detections).begin(), row.at(detections).end(),
                                                    [&](const Json &d) { return d.at(key).get<bool>(); });
          if (match) {
            index = j;
            playing = false;
            break;
          }
        }
      }
    };
    if (local) {
      auto seek = [&](const char *title, auto accepts) {
        SameLineIfFits(title);
        if (ImGui::Button(title)) {
          for (int i = 1; i <= count; ++i) {
            const int j = (index + i) % count;
            if (accepts(frames.at(j))) {
              index = j;
              playing = false;
              break;
            }
          }
        }
      };
      if (stats.at("reverse_frames") != 0)
        seek("Next reverse", [](const Json &r) { return r.at("reverse").get<bool>(); });
      if (vps && summary.at("all_occupancy").at("classified") != summary.at("all_occupancy").at("correct"))
        seek("Occupancy error", [](const Json &r) { return !r.at("occupancy_errors").empty(); });
    }
    if (hasGeometry && showGeometry) {
      SameLineIfFits("Largest angle error");
      if (ImGui::Button("Largest angle error")) {
        double worst = -1.;
        for (int next = 0; next < count; ++next) {
          const auto &row = frames.at(next);
          if (!row.contains("geometry") || !row.at("geometry").contains(method.metric)) continue;
          for (const auto &item : row.at("geometry").at(method.metric)) {
            const auto angle = item.at("direction_deg").get<double>();
            if (angle > worst) {
              worst = angle;
              index = next;
            }
          }
        }
        playing = false;
      }
      ImGui::SetItemTooltip("Go to the largest difference in the direction into a matched slot.");
    }
    if (summary.at("matched") != 0) {
      SameLineIfFits("Next match");
      advance("Next match", nullptr);
    }
    if (temporal && summary.at("tracks") != 0) {
      SameLineIfFits("Next inferred");
      advance("Next inferred", "inferred");
    }
    if (summary.at("recovered") != 0) {
      SameLineIfFits("Reacquired ID");
      advance("Reacquired ID", "recovered");
    }
    if (summary.at("flips") != 0) {
      SameLineIfFits("Occupancy change");
      advance("Occupancy change", "changed");
    }
    const auto &row = frames.at(index);
    const std::string source = !local ? "ParkRecon3D · " + report.value("recording", "data3") :
                               report.value("assumed_10hz", false) ? "Local · assumed 10 Hz" : "Local";
    ImGui::TextDisabled("%s", source.c_str());
    if (local && row.at("reverse") == true) {
      SameLineIfFits("Reverse");
      ImGui::TextUnformatted("Reverse");
    }
    SameLineIfFits("Wheel direction unavailable");
    if (causal && !local) {
      ImGui::TextDisabled("Nearest sensors");
      ImGui::SetItemTooltip("Replay shows nearest sensor samples. Tracking only uses samples at or before this frame.");
      SameLineIfFits("Positive wheels");
    }
    const auto &wheel = row.at("wheel");
    if (wheel.is_null())
      ImGui::TextDisabled("No wheel sample");
    else {
      const auto values = wheel.get<std::array<float, 4>>();
      auto limits = std::minmax_element(values.begin(), values.end());
      ImGui::TextUnformatted(*limits.first > 0                           ? "Positive wheels"
                             : *limits.second < 0                        ? "Negative wheels"
                             : *limits.first == 0 && *limits.second == 0 ? "Stopped"
                                                                         : "Mixed wheel speeds");
      ImGui::SetItemTooltip("Wheel readings   %.2f   %.2f   %.2f   %.2f", values[0], values[1], values[2],
                            values[3]);
    }
    SameLineIfFits("Yaw rate -0.20 rad/s");
    if (row.at("gyro_z").is_null())
      ImGui::TextDisabled("No IMU sample");
    else
      ImGui::Text("Yaw rate %.2f rad/s", row.at("gyro_z").get<double>());
    if (row.at(causal ? "causal_reset" : "reset") == true) {
      SameLineIfFits("Track reset");
      ImGui::TextDisabled("Track reset");
    }
    if (row.value(causal ? "causal_fallback" : "wheel_fallback", false)) {
      SameLineIfFits("Wheel + IMU");
      ImGui::TextDisabled("Wheel + IMU");
      ImGui::SetItemTooltip(
          "Image alignment was unreliable. Motion uses wheel readings and measured yaw rate.");
    }
  };

  if (show_analysis) {
    const float width = std::clamp(ImGui::GetContentRegionAvail().x * .30f, 215.f, 300.f);
    {
      const bool visible = ImGui::BeginChild("##ParkingAnalysis", {width, height}, ImGuiChildFlags_Borders);
      EndChild child;
      if (visible) draw_analysis();
    }
    ImGui::SameLine();
  }

  const auto draw_frame = [&] {
    const auto &method = models[selected];
    const auto &row = frames.at(index);
    const auto &matches = row.at(method.pairs);
    const bool causal = selected == 0;
    const bool vps = selected == 3;
    const bool local = report.value("recording", "") == "local";
    const bool temporal = method.minimum > 0;
    const Json *shapeErrors = nullptr;
    if (showGeometry && row.contains("geometry") && row.at("geometry").contains(method.metric))
      shapeErrors = &row.at("geometry").at(method.metric);
    if (shapeErrors)
      ImGui::TextWrapped("White · reference    Teal · match    Red · %sdirection error over 20°",
                         showTruth ? "missed or " : "");
    else if (!showTruth)
      ImGui::TextDisabled("%s", temporal ? "~ · inferred    + · reacquired" : "+ · reacquired");
    else if (matches.is_null())
      ImGui::TextDisabled("No reference labels for this frame. Excluded from scores.");
    else
      ImGui::TextWrapped("Teal · matched    Amber · extra    %s%s+ · reacquired",
                         showTruth ? "Red · missed    " : "", temporal ? "~ · inferred    " : "");
    const auto area = ImGui::GetContentRegionAvail();
    if (area.x < 20 || area.y < 20)
      return;
    photo(images / (std::to_string(stamp(index)) + ".jpg"), 0, area.x, area.y);
    const auto a = ImGui::GetItemRectMin(), b = ImGui::GetItemRectMax();
    const auto side = b.x - a.x;
    auto matched = [&](int index, int column) {
      return std::any_of(matches.begin(), matches.end(),
                         [&](const Json &pair) { return pair.at(column) == index; });
    };
    auto *draw = ImGui::GetWindowDrawList();
    draw->PushClipRect(a, b, true);
    if (showTruth && !matches.is_null()) {
      int j = 0;
      for (const auto &pair : row.at("truth")) {
        if (!matched(j, 1)) {
          const bool lost = causal && HasLabel(row.at("marking_pairs"), j);
          Entrance(pair, red, a, side, lost ? "Lost" : "");
        }
        ++j;
      }
    }
    auto outline = [&](const Json &polygon, ImU32 color) {
      ImVec2 corners[4];
      for (int k = 0; k < 4; ++k) {
        const auto point = polygon.at(k).get<std::array<float,2>>();
        corners[k] = {a.x + side * point[0] / 600, a.y + side * point[1] / 600};
      }
      draw->AddPolyline(corners, 4, color, ImDrawFlags_Closed, 2);
    };
    if (shapeErrors)
      for (const auto &error : *shapeErrors)
        outline(row.at("truth_polygons").at(error.at("reference").get<std::size_t>()), IM_COL32_WHITE);
    int i = 0;
    for (const auto &obj : row.at(method.boxes)) {
      std::string caption = "#" + std::to_string(obj.at("id").get<int>());
      if (causal && showTruth) {
        for (const auto &pair : matches)
          if (pair.at(0) == i && !HasLabel(row.at("marking_pairs"), pair.at(1).get<int>()))
            caption += " Gain";
      }
      if (obj.value("inferred", false))
        caption = "~" + caption;
      if (!obj.at("state").is_null())
        caption += obj.at("state") == 0 ? " vacant" : " occupied";
      const bool wrong = showTruth && local && vps && std::any_of(row.at("occupancy_errors").begin(),
                                                     row.at("occupancy_errors").end(),
                                                     [&](const Json &id) { return id == i; });
      bool angleError = false;
      if (shapeErrors) {
        const auto match = std::find_if(shapeErrors->begin(), shapeErrors->end(),
                                        [&](const Json &item) { return item.at("prediction") == i; });
        if (match != shapeErrors->end()) {
          const auto angle = match->at("direction_deg").get<double>();
          angleError = angle > 20.;
          caption = "#" + std::to_string(obj.at("id").get<int>()) + "  " +
                    std::to_string(std::lround(angle)) + "°";
          outline(obj.at("polygon"), angleError ? red : teal);
        }
      }
      if (wrong)
        caption += " (wrong)";
      if (obj.at("recovered") == true)
        caption += " +";
      Entrance(obj.at("polygon"),
               wrong || angleError ? red
               : !showTruth ? teal
               : matches.is_null() ? IM_COL32_WHITE
               : matched(i, 0)   ? teal
                                 : amber,
               a, side, caption);
      ++i;
    }
    draw->PopClipRect();
  };
  {
    const bool visible = ImGui::BeginChild("##ParkingCanvas", {0.f, height}, ImGuiChildFlags_Borders);
    EndChild child;
    if (visible) draw_frame();
  }
  {
    const bool visible = ImGui::BeginChild("##ParkingTransport", {0.f, footer}, ImGuiChildFlags_Borders);
    EndChild child;
    if (!visible) return;
    if (ImGui::Button(playing ? "Pause" : "Play")) {
      if (index == count - 1) index = 0;
      playing = !playing;
      tick = ImGui::GetTime();
    }
    ImGui::SameLine();
    ImGui::BeginDisabled(index == 0);
    if (ImGui::Button("Prev")) { --index; playing = false; }
    ImGui::EndDisabled();
    ImGui::SameLine();
    ImGui::BeginDisabled(index == count - 1);
    if (ImGui::Button("Next")) { ++index; playing = false; }
    ImGui::EndDisabled();
    ImGui::SameLine();
    const auto show_time = ImGui::GetContentRegionAvail().x > 280.f;
    ImGui::SetNextItemWidth(show_time ? -112.f : -FLT_MIN);
    int number = index + 1;
    if (ImGui::SliderInt("##ParkingFrame", &number, 1, count, "Frame %d", ImGuiSliderFlags_AlwaysClamp)) {
      index = number - 1;
      playing = false;
    }
    if (show_time) {
      ImGui::SameLine();
      ImGui::TextDisabled("%.1f / %.1f s", (stamp(index) - stamp(0)) * 1.e-9,
                          (stamp(count - 1) - stamp(0)) * 1.e-9);
    }
  }
}
} // namespace perception::surround
