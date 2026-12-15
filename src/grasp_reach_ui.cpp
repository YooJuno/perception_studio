#include "grasp_reach_ui.hpp"
#include "grasp_workcell.hpp"

#include <imgui.h>
#include <perception/workspace.hpp>
#include <algorithm>
#include <cmath>
#include <vector>

namespace perception {
namespace {
using nlohmann::json;
using Point = std::array<float, 3>;

Point Coordinates(const json& data)
{
  auto p = data.get<Point>();
  for (float v : p)
    if (!std::isfinite(v) || std::abs(v) > 8.f) throw std::runtime_error("Invalid arm coordinate");
  return p;
}

const json& Sample(const json& path, int step)
{
  if (step > 5) return path.at("retreat").at("samples").at(step - 6);
  return path.at("samples").at(step + path.at("passed_samples").get<int>() - 6);
}

std::string Reasons(const json& segment)
{
  std::string reasons;
  for (const auto& reason : segment.at("reasons")) {
    const auto key = reason.get<std::string>();
    const char* label = key == "no_ik" ? "No joint solution" : key == "discontinuous" ? "Joint step too large" :
      key == "self_contact" ? "Arm self-contact" : key == "below_base" ? "Below base plane" :
      key == "unresolved_clearance" ? "Clearance uncertain" :
      key == "equipment" ? "Equipment contact" : key == "joint_limit" ? "Joint limit" : key == "singular" ? "Unstable pose" : "Pose error";
    if (!reasons.empty()) reasons += ", ";
    reasons += label;
  }
  return reasons;
}

void Diagram(const json& path, int step, int vertical, float width, const workcell::Boxes& boxes, const json* hit)
{
  const auto origin = ImGui::GetCursorScreenPos();
  const float h = 286.f;
  auto* draw = ImGui::GetWindowDrawList();
  Point low{}, high{};
  const auto include = [&](Point p) {
    for (int i = 0; i < 3; ++i) {
      low[i] = std::min(low[i], p[i]);
      high[i] = std::max(high[i], p[i]);
    }
  };
  const auto corner = [](const auto& box, float sign) -> Point {
    return {box[0] + sign * box[3], box[1] + sign * box[4], box[2] + sign * box[5]};
  };
  for (const auto& box : boxes) {
    include(corner(box, -.5f));
    include(corner(box, .5f));
  }
  std::vector<Point> outline;
  if (hit) {
    for (const auto& link : hit->at("links_m")) include(Coordinates(link));
    if (hit->contains("outlines_m")) {
      for (const auto& xy : hit->at("outlines_m").at(vertical - 1)) {
        Point p{};
        p[0] = xy.at(0).get<float>();
        p[vertical] = xy.at(1).get<float>();
        include(p);
        outline.push_back(p);
      }
    }
  }
  Point end_tip = Coordinates(path.at("tip_m"));
  include(end_tip);
  if (path.contains("retreat")) {
    end_tip[2] += .1f;
    include(end_tip);
    for (const auto& sample : path.at("retreat").at("samples"))
      for (const auto& link : sample.at("links_m")) include(Coordinates(link));
  }
  for (const auto& sample : path.at("samples"))
    for (const auto& link : sample.at("links_m")) include(Coordinates(link));
  const float scale = std::min(std::max(1.f, width - 64.f) / std::max(.6f, high[0] - low[0]),
                               (h - 72.f) / std::max(.55f, high[vertical] - low[vertical]));
  const auto project = [&](Point p) {
    return ImVec2(origin.x + width * .5f + (p[0] - (high[0] + low[0]) * .5f) * scale,
                  origin.y + h * .54f - (p[vertical] - (high[vertical] + low[vertical]) * .5f) * scale);
  };
  const ImVec2 end{origin.x + width, origin.y + h};
  draw->PushClipRect(origin, end, true);
  draw->AddRectFilled(origin, end, IM_COL32(15,21,29,255), 6);
  const auto zero = project({});
  const auto grid = IM_COL32(57,71,85,255);
  draw->AddLine({origin.x,zero.y}, {end.x,zero.y}, grid);
  draw->AddLine({zero.x,origin.y}, {zero.x,end.y}, grid);
  draw->AddText({origin.x + 10, origin.y + 8}, IM_COL32_WHITE, vertical == 2 ? "Side   X / Z" : "Top   X / Y");
  for (std::size_t i = 0; i < boxes.size(); ++i) {
    const auto a = project(corner(boxes[i], -.5f)), b = project(corner(boxes[i], .5f));
    const bool active = hit && hit->at("box") == i;
    const ImVec2 lower{a.x, b.y}, upper{b.x, a.y};
    const auto color = active ? IM_COL32(255,117,101,255) : IM_COL32(157,179,203,255);
    draw->AddRectFilled(lower, upper, active ? IM_COL32(221,79,66,65) : IM_COL32(146,169,194,45));
    draw->AddRect(lower, upper, color);
    const bool tiny = upper.x - lower.x < 16.f || upper.y - lower.y < 14.f;
    draw->AddText(tiny ? ImVec2{upper.x + 9, lower.y - 8} : ImVec2{lower.x + 2, lower.y}, color,
                  std::to_string(i + 1).c_str());
  }
  const Point tip = Coordinates(path.at("tip_m")), axis = Coordinates(path.at("axis"));
  auto offset = [&](int i) {
    Point p = tip;
    if (i > 5) p[2] += .01f * (i - 5);
    else for (int j = 0; j < 3; ++j) p[j] -= .01f * (5 - i) * axis[j];
    return project(p);
  };
  const auto target = offset(5);
  draw->AddCircle(target, 7, IM_COL32(255,181,77,255), 16, 2.f);
  draw->AddCircleFilled(zero, 6, IM_COL32_WHITE);
  if (hit) {
    auto last = zero;
    for (const auto& link : hit->at("links_m")) {
      const auto pos = project(Coordinates(link));
      draw->AddLine(last, pos, IM_COL32(255,117,101,180), 4.f);
      last = pos;
    }
    if (!outline.empty()) {
      std::vector<ImVec2> polygon;
      for (auto it = outline.rbegin(); it != outline.rend(); ++it) polygon.push_back(project(*it));
      const auto n = static_cast<int>(polygon.size());
      draw->AddConvexPolyFilled(polygon.data(), n, IM_COL32(255,132,105,86));
      draw->AddPolyline(polygon.data(), n, IM_COL32(255,161,139,230), ImDrawFlags_Closed, 1.4f);
    }
    const auto pos = project(Coordinates(hit->at("point_m")));
    draw->AddCircleFilled(pos, 5, IM_COL32(255,90,75,255));
    draw->AddCircle(pos, 7, IM_COL32_WHITE, 16, 1.5f);
  } else if (step >= 0) {
    auto last = zero;
    for (const auto& link : Sample(path, step).at("links_m")) {
      const auto pos = project(Coordinates(link));
      draw->AddLine(last, pos, IM_COL32(105,165,201,255), 6.f);
      draw->AddCircleFilled(pos, 4.f, IM_COL32_WHITE);
      last = pos;
    }
    draw->AddLine(last, offset(step), IM_COL32(101,230,183,255), 3.f);
  }
  draw->AddLine(offset(0), target, IM_COL32(255,181,77,255), 2.f);
  if (vertical == 2 && path.contains("retreat")) {
    const int reached = 5 + path.at("retreat").at("passed_samples").get<int>();
    draw->AddLine(target, offset(reached), IM_COL32(85,210,239,255), 2.f);
    if (reached < 15) {
      draw->AddLine(offset(reached), offset(15), IM_COL32(230,106,100,200), 2.f);
      draw->AddCircleFilled(offset(reached + 1), 4.f, IM_COL32(255,105,85,255));
    }
  }
  if (!hit && step >= 0) draw->AddCircleFilled(offset(step), 3.f, IM_COL32_WHITE);
  draw->PopClipRect();
  ImGui::Dummy({width,h});
}
}

bool GraspReachView::Settings()
{
  if (ImGui::Button("Arm setup…")) {
    fixture = result.at("fixture").get<decltype(fixture)>();
    equipment = workcell::Read(result);
    edit_box = 0;
    ImGui::OpenPopup("Virtual fixture");
  }
  if (!ImGui::BeginPopup("Virtual fixture")) return false;
  ImGui::TextUnformatted("Virtual UR5e   ·   XYZ-IBD");
  ImGui::TextDisabled("World origin in base coordinates, Z down");
  ImGui::PushItemWidth(270.f);
  ImGui::DragFloat3("XYZ (m)", fixture.data(), .005f, -3, 3, "%.3f", ImGuiSliderFlags_AlwaysClamp);
  ImGui::DragFloat("Yaw (deg)", &fixture[3], 1.f, -180, 180, "%.1f", ImGuiSliderFlags_AlwaysClamp);
  ImGui::DragFloat("Flange to tips (m)", &fixture[4], .001f, .06f, .4f, "%.3f", ImGuiSliderFlags_AlwaysClamp);
  ImGui::Separator();
  if (equipment.size() < 4 && ImGui::SmallButton("Add equipment box")) {
    edit_box = static_cast<int>(equipment.size());
    const std::array<float, 6> presets[]{{.48f,.16f,.28f,.12f,.08f,.56f}, {.50f,0.f,.82f,.50f,.30f,.05f},
                                          {.48f,-.16f,.28f,.12f,.08f,.56f}, {.75f,0.f,.28f,.08f,.4f,.56f}};
    for (const auto& box : presets)
      if (std::find(equipment.begin(), equipment.end(), box) == equipment.end()) { equipment.push_back(box); break; }
  }
  if (equipment.empty()) {
    ImGui::SameLine();
    if (ImGui::SmallButton("10 mm test box")) {
      equipment.push_back({.757123f, -.134826f, .582028f, .01f, .01f, .01f});
      edit_box = 0;
    }
    ImGui::SetItemTooltip("XYZ-IBD part 15, capture 37. Use the default arm placement and all 21 parts.");
  }
  if (!equipment.empty()) {
    ImGui::TextDisabled("Base axes, Z up   ·   Tool envelope 80 x 120 mm");
    if (equipment.size() > 1) {
      for (int i = 0; i < static_cast<int>(equipment.size()); ++i) {
        if (i) ImGui::SameLine();
        if (ImGui::RadioButton(("Box " + std::to_string(i + 1)).c_str(), edit_box == i)) edit_box = i;
      }
    }
    auto& box = equipment[edit_box];
    ImGui::DragFloat3("Center XYZ (m)", box.data(), .001f, -3, 3, "%.6f", ImGuiSliderFlags_AlwaysClamp);
    ImGui::DragFloat3("Size XYZ (m)", box.data() + 3, .005f, .01f, 3, "%.3f", ImGuiSliderFlags_AlwaysClamp);
    if (ImGui::SmallButton("Remove box")) {
      equipment.erase(equipment.begin() + edit_box);
      edit_box = std::max(0, edit_box - 1);
    }
  }
  ImGui::PopItemWidth();
  ImGui::TextDisabled("50 mm approach   ·   100 mm retreat   ·   10 mm spacing");
  const bool run = PrimaryAction("Recheck reach");
  if (run) ImGui::CloseCurrentPopup();
  ImGui::EndPopup();
  return run;
}

void GraspReachView::Load(json data)
{
  if (data.at("schema_version") != 1 || data.at("robot") != "UR5e" || data.at("sample_count") != 6 ||
      !data.at("rows").is_array() || !data.at("paths").is_array()) throw std::runtime_error("Invalid reach report");
  const bool retreat = data.contains("retreat");
  if (retreat && (data.at("retreat").at("sample_count") != 10 || data.at("retreat").at("axis") != "base_z" ||
                  data.at("retreat").at("spacing_m") != .01))
    throw std::runtime_error("Unexpected retreat settings");
  auto boxes = workcell::Read(data);
  const bool swept = workcell::Swept(data);
  bool between = false;
  for (const auto& path : data.at("paths")) {
    workcell::Validate(path, boxes, swept);
    const auto& samples = path.at("samples");
    if (!samples.is_array() || samples.size() > 6 || path.at("passed_samples") != samples.size() ||
        (path.at("status") == "reachable") != (samples.size() == 6))
      throw std::runtime_error("Inconsistent approach samples");
    if (path.contains("retreat") != (retreat && samples.size() == 6))
      throw std::runtime_error("A retreat requires a complete approach");
    if (path.contains("retreat")) {
      const auto& rise = path.at("retreat");
      workcell::Validate(rise, boxes, swept);
      const auto& steps = rise.at("samples");
      if (!steps.is_array() || steps.size() > 10 || rise.at("passed_samples") != steps.size() ||
          rise.at("status") != (steps.size() == 10 ? "reachable" : "blocked") || !rise.at("reasons").is_array())
        throw std::runtime_error("Invalid retreat samples");
      auto prev = samples.back().at("joints_deg").get<std::array<double, 6>>();
      for (const auto& point : steps) {
        const auto joints = point.at("joints_deg").get<std::array<double, 6>>();
        for (unsigned i = 0; i < 6; ++i)
          if (std::abs(joints[i] - prev[i]) > 12.00001) throw std::runtime_error("Discontinuous retreat");
        prev = joints;
      }
    }
    if (const auto* hit = workcell::Contact(path); hit && hit->contains("interval")) {
      between = true;
      const bool retreat_hit = path.contains("retreat");
      if (samples.empty()) throw std::runtime_error("Missing interval anchor");
      const auto& anchor = !retreat_hit ? samples.front() : path.at("retreat").at("samples").empty()
          ? samples.back() : path.at("retreat").at("samples").back();
      const auto& joints = hit->at("interval").at(retreat_hit ? "start_deg" : "end_deg");
      for (int i = 0; i < 6; ++i)
        if (std::abs(joints.at(i).get<double>() - anchor.at("joints_deg").at(i).get<double>()) > 1e-6)
          throw std::runtime_error("Equipment contact does not join the saved path");
    }
  }
  std::size_t retried{}, passed{}, blocked{};
  for (const auto& row : data.at("rows")) {
    const auto& path = data.at("paths").at(row.at("path").get<std::size_t>());
    if (row.at("policy") == "paired_opening" && path.at("status") == "blocked") ++blocked;
    if (!row.contains("retry")) continue;
    const auto& retry = row.at("retry");
    for (auto key : {"part", "capture", "model", "sensors", "policy"})
      if (retry.at(key) != row.at(key)) throw std::runtime_error("Alternative from a different camera trial");
    if (!data.contains("retry_summary") || row.at("policy") != "paired_opening" ||
        path.at("status") != "blocked" || !retry.at("alternative").is_number_unsigned() ||
        retry.at("alternative") >= 79 || !retry.at("candidate").is_number_unsigned() ||
        retry.at("candidate") >= 20 || !retry.at("insertion_m").is_number() || !retry.at("width_m").is_number() ||
        !retry.at("outcome").is_string() ||
        data.at("paths").at(retry.at("path").get<std::size_t>()).at("status") != "reachable")
      throw std::runtime_error("Invalid alternative approach");
    ++retried;
    if (retry.at("outcome") == "clear") ++passed;
  }
  if (data.contains("retry_summary")) {
    const auto& counts = data.at("retry_summary");
    if (counts.at("blocked") != blocked || counts.at("reachable") != retried || counts.at("both") != passed ||
        !counts.at("alternatives").is_number_unsigned() || counts.at("alternatives") < retried ||
        counts.at("alternatives") > blocked)
      throw std::runtime_error("Invalid alternative approach totals");
  }
  fixture = data.at("fixture").get<decltype(fixture)>();
  has_intervals = between;
  equipment = std::move(boxes);
  edit_box = 0;
  use_retry = false;
  selected = nullptr;
  result = std::move(data);
  index = 0;
  filter = result.at("summary").at("paired_opening").at("both") == 0 ? 2 : 0;
  method = 3;
  step = 5;
}

const json* GraspReachView::Draw(bool has_source)
{
  const char* policies[]{"One sensor", "One sensor + opening", "Two sensors", "Two sensors + opening"};
  const bool retreat = result.contains("retreat");
  const auto boxes = workcell::Read(result);
  ImGui::TextWrapped("Virtual UR5e   ·   %s   ·   50 mm approach%s", policies[method], retreat ? " + 100 mm retreat" : "");
  if (ImGui::CollapsingHeader("Compare methods and view setup")) {
    const auto f = result.at("fixture").get<decltype(fixture)>();
    ImGui::Text("Virtual UR5e    /    Origin  %.3f   %.3f   %.3f m     Yaw  %.1f deg     Tool  %.0f mm",
                f[0], f[1], f[2], f[3], f[4] * 1000);
    if (ImGui::BeginTable("Reach metrics", 7, ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingStretchProp)) {
      ImGui::TableSetupColumn("Selection", ImGuiTableColumnFlags_WidthStretch, 2.8f);
      for (auto name : {"Trials", "Picks", "Sensor clear", "End pose", "Approach", "Both"})
        ImGui::TableSetupColumn(name, ImGuiTableColumnFlags_WidthStretch, 1.f);
      ImGui::TableHeadersRow();
      const char* names[]{"One sensor", "One + opening", "Two sensors", "Two + opening"};
      for (int i = 0; i < 4; ++i) {
        ImGui::TableNextColumn();
        if (ImGui::Selectable(names[i], i == method, ImGuiSelectableFlags_SpanAllColumns | ImGuiSelectableFlags_NoAutoClosePopups)) {
          method = i;
          if (filter >= 5 && i != 3) filter = 2;
          use_retry = false;
          index = 0;
        }
        const auto& counts = result.at("summary").at(kGraspMethods[i]);
        for (auto field : {"total", "selected", "clear", "endpoint", "approach", "both"}) {
          ImGui::TableNextColumn();
          ImGui::Text("%d", counts.at(field).get<int>());
        }
      }
      ImGui::EndTable();
    }
    if (retreat) {
      int reached = 0, lifted = 0;
      for (const auto& trial : result.at("rows")) {
        if (trial.at("policy") != kGraspMethods[method]) continue;
        const auto& pick = trial.contains("retry") ? trial.at("retry") : trial;
        const auto& arm = result.at("paths").at(pick.at("path").get<std::size_t>());
        if (pick.at("outcome") != "clear" || !arm.contains("retreat")) continue;
        ++reached;
        if (arm.at("retreat").at("status") == "reachable") ++lifted;
      }
      ImGui::TextWrapped("Including alternatives   ·   Sensor and approach %d   ·   Full retreat %d   ·   Blocked %d",
                         reached, lifted, reached - lifted);
    }
  }
  const bool retries = method == 3 && result.contains("retry_summary") &&
                       result.at("retry_summary").at("blocked") != 0;
  if (retries) {
    const auto& counts = result.at("retry_summary");
    ImGui::TextWrapped("%d blocked   ·   %d alternatives reachable   ·   %d also passed the test sensor",
        counts.at("blocked").get<int>(), counts.at("reachable").get<int>(), counts.at("both").get<int>());
    ImGui::SetItemTooltip("Tries the next two-sensor picks in rank order. The test camera never selects a pick.");
    if (filter < 5 && counts.at("reachable") != 0) {
      SameLineIfFits("Review alternatives");
      if (ImGui::SmallButton("Review alternatives")) { filter = 5; index = 0; use_retry = true; }
    }
  }
  ImGui::Spacing();
  ImGui::SetNextItemWidth(230.f);
  const char* filters[]{"Sensor + approach passed", "Sensor clear, arm blocked", "All picks", "No end pose", "Approach blocked",
                        "Reachable alternatives", "Alternatives passing both", "Retreat blocked", "All three passed", "Equipment contact", "Between poses"};
  if (ImGui::BeginCombo("##Reach filter", filters[filter], ImGuiComboFlags_HeightLarge)) {
    for (const int i : {10, 9, 8, 7, 0, 1, 2, 3, 4, 5, 6}) {
      if (i == 10 && !has_intervals) continue;
      if (i == 9 && boxes.empty()) continue;
      if (((i == 5 || i == 6) && !retries) || (i >= 7 && !retreat)) continue;
      if ((i == 0 && retreat) || i == 5) ImGui::Separator();
      if (ImGui::Selectable(filters[i], i == filter)) {
        filter = i;
        index = 0;
        use_retry = filter >= 5 && filter <= 8;
        step = filter >= 7 ? 15 : 5;
      }
    }
    ImGui::EndCombo();
  }
  std::vector<const json*> picks;
  for (const auto& row : result.at("rows")) {
    if (row.at("policy") != kGraspMethods[method]) continue;
    const int count = result.at("paths").at(row.at("path").get<std::size_t>()).at("passed_samples").get<int>();
    const bool clear = row.at("outcome") == "clear";
    if (filter == 9 || filter == 10) {
      const auto* hit = workcell::Contact(result.at("paths").at(row.at("path").get<std::size_t>()));
      if (hit && (filter == 9 || hit->contains("interval"))) picks.push_back(&row);
      else if (filter == 10 && row.contains("retry")) {
        const auto* other = workcell::Contact(result.at("paths").at(row.at("retry").at("path").get<std::size_t>()));
        if (other && other->contains("interval")) picks.push_back(&row);
      }
      continue;
    }
    if (filter >= 7) {
      const auto& candidate = row.contains("retry") ? row.at("retry") : row;
      const auto& path = result.at("paths").at(candidate.at("path").get<std::size_t>());
      if (path.contains("retreat") && candidate.at("outcome") == "clear" &&
          (path.at("retreat").at("status") == "reachable") == (filter == 8)) picks.push_back(&row);
      continue;
    }
    if ((filter == 0 && clear && count == 6) || (filter == 1 && clear && count < 6) || filter == 2 ||
        (filter == 3 && !count) || (filter == 4 && count && count < 6) ||
        (filter == 5 && row.contains("retry")) ||
        (filter == 6 && row.contains("retry") && row.at("retry").at("outcome") == "clear")) picks.push_back(&row);
  }
  const auto* previous = selected;
  selected = nullptr;
  if (picks.empty()) {
    ImGui::TextDisabled("No matching picks.");
    if (has_source && ImGui::Button("Back to sensor views")) return &result;

    return nullptr;
  }
  SameLineIfFits("Pick 1000 of 1000            ");
  ImGui::SetNextItemWidth(std::min(235.f, ImGui::GetContentRegionAvail().x));
  int ordinal = index + 1;
  const auto format = "Pick %d of " + std::to_string(picks.size());
  if (ImGui::SliderInt("##Pick number", &ordinal, 1, static_cast<int>(picks.size()), format.c_str(), ImGuiSliderFlags_AlwaysClamp)) {
    index = ordinal - 1;
    use_retry = filter >= 5 && filter <= 8;
    step = filter >= 7 ? 15 : 5;
  }
  const auto& original = *picks.at(index);
  if (filter == 10 && original.contains("retry") && previous != &original && previous != &original.at("retry")) {
    const auto* first = workcell::Contact(result.at("paths").at(original.at("path").get<std::size_t>()));
    use_retry = !first || !first->contains("interval");
  }
  if (original.contains("retry")) {
    const char* change = use_retry ? "Show original" : "Show alternative";
    SameLineIfFits(change);
    if (ImGui::Button(change)) { use_retry = !use_retry; step = 5; }
  }
  const auto& row = use_retry && original.contains("retry") ? original.at("retry") : original;
  selected = &row;
  if (previous != selected) show_contact = true;
  const auto& path = result.at("paths").at(row.at("path").get<std::size_t>());
  if (has_source) {
    SameLineIfFits("Back to sensor views");
    if (ImGui::Button("Back to sensor views")) return &row;
  }
  const int count = path.at("passed_samples").get<int>();
  const auto outcome = row.at("outcome").get<std::string>();
  ImGui::TextWrapped("Part %d    Capture %d    %s    Candidate %d    /    Sensor    %s", row.at("part").get<int>(),
              row.at("capture").get<int>(), row.at("model") == "ggcnn" ? "GG-CNN" : "GG-CNN2",
              row.at("candidate").get<int>() + 1, outcome == "insufficient_target" ? "low support" : outcome.c_str());
  if (original.contains("retry")) {
    const auto& other = original.at("retry");
    const auto& opposite = use_retry ? original : other;
    ImGui::TextWrapped("%s   ·   %.0f mm insertion    /    %s   ·   Candidate %d at %.0f mm",
        use_retry ? "Alternative" : "Original", row.at("insertion_m").get<double>() * 1000.,
        use_retry ? "Original" : "Alternative", opposite.at("candidate").get<int>() + 1,
        opposite.at("insertion_m").get<double>() * 1000.);
  }
  const auto* rise = path.contains("retreat") ? &path.at("retreat") : nullptr;
  const int raised = rise ? rise->at("passed_samples").get<int>() : 0;
  const auto* hit = workcell::Contact(path);
  const bool between = hit && hit->contains("interval");
  if (count < 6 || (rise && raised < 10)) {
    ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(1,.72f,.33f,1));
    if (between) {
      const int start = rise ? raised : count;
      ImGui::TextWrapped("%s   ·   Contact between %d and %d mm   ·   %.1f%% through joint motion",
          rise ? "Retreat" : "Approach remaining", 10 * start,
          rise ? 10 * (start + 1) : 10 * (start - 1), 100. * hit->at("interval").at("fraction").get<double>());
    } else if (!count) ImGui::TextWrapped("Target blocked   ·   %s", Reasons(path).c_str());
    else if (count < 6) ImGui::TextWrapped("Approach blocked %d mm from target   ·   %s", count * 10, Reasons(path).c_str());
    else ImGui::TextWrapped("Reached target   ·   Retreat blocked at +%d mm   ·   %s", (raised + 1) * 10, Reasons(*rise).c_str());
    ImGui::PopStyleColor();
  } else {
    SameLineIfFits("Approach and retreat clear");
    ImGui::TextColored({.40f,.90f,.69f,1.f}, "%s", rise ? "Approach and retreat clear" : "Arm can reach");
  }
  if (hit) {
    std::string label = hit->at("link").get<std::string>();
    const auto suffix = label.find("_link");
    if (suffix != std::string::npos) label.erase(suffix);
    std::replace(label.begin(), label.end(), '_', ' ');
    ImGui::Text("Box %d   /   %s", hit->at("box").get<int>() + 1, label.c_str());
    if (count) {
      SameLineIfFits("Show passed samples");
      if (ImGui::SmallButton(show_contact ? "Show passed samples" : "Show contact")) show_contact = !show_contact;
    }
    if (show_contact || !count) {
      SameLineIfFits("Rejected pose");
      ImGui::TextDisabled("Rejected pose");
    } else hit = nullptr;
  }
  if (count && !hit) {
    step = std::clamp(step, 6 - count, 5 + raised);
    ImGui::SetNextItemWidth(std::min(260.f, ImGui::GetContentRegionAvail().x));
    int ordinal_step = step + 1;
    if (ImGui::SliderInt("##Sample", &ordinal_step, 7 - count, 6 + raised, "Step %d", ImGuiSliderFlags_AlwaysClamp))
      step = ordinal_step - 1;
    SameLineIfFits("Approach   ·   50 mm remaining");
    if (step > 5) ImGui::Text("Retreat   ·   +%d mm", (step - 5) * 10);
    else if (step == 5) ImGui::TextUnformatted("At target");
    else ImGui::Text("Approach   ·   %d mm remaining", (5 - step) * 10);
    if (raised) {
      SameLineIfFits("Retreat");
      if (ImGui::SmallButton(step > 5 ? "Target" : "Retreat")) step = step > 5 ? 5 : 5 + raised;
    }
  }
  const float width = std::max(1.f, (ImGui::GetContentRegionAvail().x - ImGui::GetStyle().ItemSpacing.x) * .5f);
  Diagram(path, count ? step : -1, 2, width, boxes, hit);
  ImGui::SameLine();
  Diagram(path, count ? step : -1, 1, width, boxes, hit);
  if (boxes.empty()) ImGui::TextWrapped("Sampled arm motion only. No payload or surrounding equipment.");
  else if (result.contains("equipment_sweep"))
    ImGui::TextWrapped("Equipment checked between poses   ·   Linear joint motion   ·   No payload");
  else ImGui::TextWrapped("Equipment checked at saved poses only   ·   No payload");
  if (!ImGui::CollapsingHeader("Joint angles and grasp details")) return nullptr;
  const auto sensors = row.at("sensors").get<std::array<std::string,3>>();
  ImGui::Text("Part %d    Capture %d    %s    %s + %s    Test %s    Pick #%d",
              row.at("part").get<int>(), row.at("capture").get<int>(), row.at("model").get<std::string>().c_str(),
              sensors[0].c_str(), sensors[1].c_str(), sensors[2].c_str(), row.at("candidate").get<int>() + 1);
  const auto tip = Coordinates(path.at("tip_m"));
  ImGui::Text("Sensor  %s    Target  %.0f   %.0f   %.0f mm    Opening  %.1f mm    Insertion  %.0f mm",
              row.at("outcome").get<std::string>().c_str(), tip[0]*1000, tip[1]*1000, tip[2]*1000,
              row.at("width_m").get<double>()*1000, row.at("insertion_m").get<double>()*1000);
  if (hit) {
    const auto q = hit->at("joints_deg").get<std::array<double,6>>();
    ImGui::Text("Rejected joints (deg)    %.1f      %.1f      %.1f      %.1f      %.1f      %.1f", q[0],q[1],q[2],q[3],q[4],q[5]);
  } else if (count) {
    const auto& state = Sample(path, step);
    ImGui::Text("Limit margin %.1f deg    Position residual %.4f mm",
                state.at("margin_deg").get<double>(), state.at("residual_mm").get<double>());
    const auto q = state.at("joints_deg").get<std::array<double,6>>();
    ImGui::Text("Joints (deg)    %.1f      %.1f      %.1f      %.1f      %.1f      %.1f", q[0],q[1],q[2],q[3],q[4],q[5]);
  }
  return nullptr;
}
}
