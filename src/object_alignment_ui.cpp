#include "object_alignment_ui.hpp"

#include <algorithm>
#include <stdexcept>

namespace perception {
namespace canvas = lidar_viewer::mapping_ui;

void DrawVehicleAlignment(const ObjectAlignment& result, canvas::MapView& view, VehiclePicks& picks, bool saving)
{
  static int method = 1;
  static bool show_test = true;
  const auto& report = result.report;
  const auto& scans = report.at("scans");
  struct Choice {
    const char* label;
    const char* key;
    const std::vector<Vec3>& points;
    const std::vector<bool>& matches;
  };
  const Choice choices[]{{"Original poses", "original", result.original, result.before},
                         {"PCL ICP", "adjusted", result.adjusted, result.after},
                         {"Stationary axis", "oriented", result.oriented, result.rotation_only},
                         {"Stationary pose", "stationary", result.stationary, result.consensus}};
  const int count = result.stationary.empty() ? 2 : 4;
  if (method >= count) method = 1;
  ImGui::SetNextItemWidth(175.f);
  const char* labels[]{"Original poses", "PCL ICP", "Stationary axis", "Stationary pose"};
  ImGui::Combo("##Vehicle method", &method, labels, count);
  ImGui::SameLine();
  const auto& current = report.at(choices[method].key);
  ImGui::Text("%zu / %zu match   ·   %.1f mm median",
              current.at("matched").get<std::size_t>(), result.held_out.size(),
              current.at("median_m").get<double>() * 1000.);
  ImGui::SetItemTooltip("Measured against the last scan, excluded from registration.");
  if (ImGui::TreeNode("Compare alignment methods")) {
    ImGui::Text("ICP refined %zu of %zu earlier scans  ·  %zu held-out voxels  ·  %.0f mm match radius",
                report.at("adjusted_scans").get<std::size_t>(), scans.size(), result.held_out.size(),
                report.at("radius_m").get<double>() * 1000.);
    ImGui::SetItemTooltip("The last measured crop is reserved for evaluation. Reviewed boxes stay fixed.");
    if (ImGui::BeginTable("Vehicle shape check", 4, ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingStretchProp)) {
      for (auto label : {"Vehicle shape", "Matched", "Median distance", "90th percentile"}) ImGui::TableSetupColumn(label);
      ImGui::TableHeadersRow();
      for (int i = 0; i < count; ++i) {
        const auto& score = report.at(choices[i].key);
        ImGui::TableNextColumn();
        if (ImGui::Selectable(choices[i].label, method == i,
                              ImGuiSelectableFlags_NoAutoClosePopups | ImGuiSelectableFlags_SpanAllColumns))
          method = i;
        if (i >= 2) ImGui::SetItemTooltip(i == 2 ? "Common vehicle orientation, original centers" :
                                                    "Common orientation and median center in world coordinates");
        ImGui::TableNextColumn();
        ImGui::Text("%zu / %zu", score.at("matched").get<std::size_t>(), result.held_out.size());
        for (const auto* field : {"median_m", "p90_m"}) {
          ImGui::TableNextColumn();
          ImGui::Text("%.1f mm", 1000. * score.at(field).get<double>());
        }
      }
      ImGui::EndTable();
    }
    if (ImGui::SmallButton("Copy alignment report")) ImGui::SetClipboardText(report.dump(2).c_str());
    ImGui::TreePop();
  }
  ImGui::Checkbox("Last scan", &show_test);
  const ImVec4 hit{.17f,.91f,.61f,1.f}, miss{1.f,.43f,.35f,1.f};
  if (show_test) {
    ImGui::SameLine();
    ImGui::TextColored(hit, "Matched");
    ImGui::SameLine();
    ImGui::TextColored(miss, "Unmatched");
  }
  if (ImGui::TreeNode("Review frame corrections")) {
    const char* methods[]{"", "icp", "oriented", "stationary"};
    const auto* field = method ? VehicleTransform(methods[method]) : "";
    if (!method) ImGui::TextDisabled("Choose a correction method above to select frames.");
    if (ImGui::BeginTable("Frame corrections", 5, ImGuiTableFlags_RowBg | ImGuiTableFlags_ScrollY, {0, 152.f})) {
      for (auto name : {"Frame", "ICP result", "Shift", "Rotation", "In draft"}) ImGui::TableSetupColumn(name);
      ImGui::TableSetupScrollFreeze(0, 1);
      ImGui::TableHeadersRow();
      for (const auto& row : scans) {
        const auto& frame = row.at("frame").get_ref<const std::string&>();
        const VehicleFrame key{report.at("scene"), report.at("profile"), report.at("track_id"), frame};
        const bool anchor = row.value("interpolation_anchor", false);
        const bool eligible = row.contains(field) && !anchor;
        const auto found = picks.find(key);
        ImGui::TableNextColumn();
        ImGui::PushID(frame.c_str());
        bool selected = found != picks.end() && found->second.method == methods[method];
        ImGui::BeginDisabled(!eligible || saving);
        if (ImGui::Checkbox("##Use", &selected)) {
          if (selected) picks[key] = {methods[method], row.at(field)};
          else picks.erase(key);
        }
        ImGui::EndDisabled();
        ImGui::SameLine();
        ImGui::Text("%.12s", frame.c_str());
        ImGui::SetItemTooltip("%s", frame.c_str());
        ImGui::TableNextColumn();
        ImGui::TextUnformatted(row.at("status").get_ref<const std::string&>().c_str());
        ImGui::TableNextColumn();
        if (row.contains(field)) {
          const auto [shift, angle] = VehicleDelta(row.at(field));
          ImGui::Text("%.1f mm", shift * 1000.);
          ImGui::TableNextColumn();
          ImGui::Text("%.2f°", angle);
        } else {
          if (method == 1 && row.contains("translation_m")) ImGui::TextDisabled("%.1f mm", row.at("translation_m").get<double>() * 1000.);
          ImGui::TableNextColumn();
          if (method == 1 && row.contains("rotation_deg")) ImGui::TextDisabled("%.2f°", row.at("rotation_deg").get<double>());
        }
        ImGui::TableNextColumn();
        if (anchor) ImGui::TextDisabled("Interpolation anchor");
        else if (const auto it = picks.find(key); it != picks.end()) {
          ImGui::BeginDisabled(saving);
          if (ImGui::SmallButton("Remove")) picks.erase(it);
          else {
            ImGui::SameLine();
            ImGui::TextUnformatted(it->second.method.c_str());
          }
          ImGui::EndDisabled();
        }
        ImGui::PopID();
      }
      ImGui::EndTable();
    }
    ImGui::TreePop();
  }
  const lidar_viewer::mapping::MethodResult geometry{};
  int ignored = 0;
  canvas::DrawMap(view, geometry, geometry, {}, choices[method].points, false, 0, 0, ignored, 1.f);
  if (!show_test) return;
  const auto& matched = choices[method].matches;
  const auto lo = ImGui::GetItemRectMin(), hi = ImGui::GetItemRectMax();
  const auto [right, up] = view.Axes();
  const float scale = .86f * view.zoom * std::min((hi.x - lo.x) / view.fitted_width, (hi.y - lo.y) / view.fitted_height);
  auto* draw = ImGui::GetWindowDrawList();
  draw->PushClipRect(lo, hi, true);
  for (std::size_t i = 0; i < result.held_out.size(); ++i) {
    const auto delta = result.held_out[i] - view.center;
    const ImVec2 p{(lo.x + hi.x) * .5f + canvas::Dot(delta, right) * scale,
                   (lo.y + hi.y) * .5f - canvas::Dot(delta, up) * scale};
    if (p.x >= lo.x && p.x < hi.x && p.y >= lo.y && p.y < hi.y)
      draw->AddRectFilled({p.x - 1.6f, p.y - 1.6f}, {p.x + 1.6f, p.y + 1.6f}, ImGui::GetColorU32(matched.at(i) ? hit : miss));
  }
  draw->PopClipRect();
}

void ValidateVehiclePoseAudit(const nlohmann::json& alignment)
{
  const auto validate = [](const nlohmann::json& section) {
    const auto& summary = section.at("summary");
    const auto& total = summary.at("proposals");
    const auto& n = summary.at("scored");
    if (!total.is_number_unsigned() || !n.is_number_unsigned() || n > total)
      throw std::runtime_error("Invalid vehicle alignment counts");
    if (n == 0) return;
    for (auto key : {"center_m", "heading_deg", "axis_deg"}) {
      const auto& metric = summary.at(key);
      const auto& improved = metric.at("improved");
      if (!improved.is_number_unsigned() || improved > n)
        throw std::runtime_error("Invalid vehicle improvement count");
      for (auto field : {"original", "adjusted"}) {
        const auto& flipped = summary.at("opposite_heading").at(field);
        if (!metric.at(field).is_number() || metric.at(field) < 0. || !flipped.is_number_unsigned() || flipped > n)
          throw std::runtime_error("Invalid vehicle pose metric");
      }
    }
  };
  validate(alignment);
  for (auto method : {"oriented", "stationary"})
    if (alignment.contains(method)) validate(alignment.at(method));
}

static void DrawPoseScore(const nlohmann::json& alignment, const char* name)
{
  const auto& summary = alignment.at("summary");
  const auto total = summary.at("proposals").get<std::size_t>();
  if (!total || !ImGui::TreeNode(name)) return;
  const auto n = summary.at("scored").get<std::size_t>();
  ImGui::Text("%zu / %zu proposals matched the anchor vehicle", n, total);
  ImGui::SetItemTooltip("Same class, one reference within 2 m in XY and one claim per reference. Matches use the original box.");
  if (n && ImGui::BeginTable("Pose check", 4, ImGuiTableFlags_RowBg)) {
    for (auto label : {"Mean error", "Original", "Adjusted", "Improved"}) ImGui::TableSetupColumn(label);
    ImGui::TableHeadersRow();
    const auto metric = [&](const char* label, const char* key, double scale, const char* unit) {
      const auto& entry = summary.at(key);
      ImGui::TableNextColumn();
      ImGui::TextUnformatted(label);
      for (const auto* field : {"original", "adjusted"}) {
        ImGui::TableNextColumn();
        ImGui::Text("%.2f %s", scale * entry.at(field).get<double>(), unit);
      }
      ImGui::TableNextColumn();
      ImGui::Text("%zu / %zu", entry.at("improved").get<std::size_t>(), n);
    };
    metric("3D center", "center_m", 100., "cm");
    metric("Heading", "heading_deg", 1., "°");
    metric("Axis (mod 180°)", "axis_deg", 1., "°");
    ImGui::EndTable();
    const auto& flipped = summary.at("opposite_heading");
    ImGui::TextDisabled("Heading error above 150°  ·  %zu original  ·  %zu adjusted",
                        flipped.at("original").get<std::size_t>(), flipped.at("adjusted").get<std::size_t>());
  }
  ImGui::TreePop();
}

void DrawVehiclePoseAudit(const nlohmann::json& alignment)
{
  DrawPoseScore(alignment, "Vehicle ICP vs official boxes");
  if (alignment.contains("oriented")) DrawPoseScore(alignment.at("oriented"), "Stationary axis vs official boxes");
  if (alignment.contains("stationary")) DrawPoseScore(alignment.at("stationary"), "Stationary pose vs official boxes");
}
}
