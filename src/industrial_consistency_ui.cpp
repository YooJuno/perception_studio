#include "industrial_consistency.hpp"

#include <imgui.h>

#include <algorithm>

namespace perception::industrial {
void DrawPoseConsistency(const Json& report)
{
  const auto& summary = report.at("pose_consistency");
  const auto& views = summary.at("views");
  const auto& pairs = summary.at("pairs");
  const auto& group = summary.at("agreement_group");
  const auto status = summary.at("status").get<std::string>();
  const auto usable = summary.at("usable_views").get<std::size_t>();
  const float line = ImGui::GetTextLineHeightWithSpacing() + 4.f;

  ImGui::Spacing();
  if (status == "consistent") ImGui::TextUnformatted("Usable views agree");
  else if (status == "majority_agreement") ImGui::Text("%zu of %zu usable views agree with each other", group.size(), usable);
  else if (status == "inconsistent") ImGui::TextUnformatted("Views disagree · No agreement group");
  else ImGui::TextUnformatted("Add another usable capture");
  ImGui::TextDisabled("%zu usable / %zu reports", usable, views.size());
  if (report.contains("fusion")) {
    const auto& fusion = report.at("fusion");
    if (fusion.at("status") == "ready") {
      ImGui::Text("Fused %zu views · %zu points", fusion.at("used_views").get<std::size_t>(), fusion.at("points").get<std::size_t>());
      ImGui::Text("CAD sample coverage   %.1f%% to %.1f%%   |   Residual %.2f mm",
                  fusion.at("best_single_view_coverage").get<double>() * 100,
                  fusion.at("cad_sample_coverage").get<double>() * 100,
                  fusion.at("residual").at("cad_sample_rmse_m").get<double>() * 1000);
      ImGui::TextDisabled("Coverage uses saved CAD samples at %.2f mm tolerance; no surface completion.",
                          fusion.at("correspondence_m").get<double>() * 1000);
    } else {
      ImGui::TextDisabled("Fusion needs two agreeing reports with saved RGB-D observations.");
    }
    if (ImGui::TreeNode("Fusion details")) {
      for (const auto& view : fusion.at("views")) {
        if (view.at("status") == "excluded") ImGui::TextWrapped("View %zu: %s", view.at("view").get<std::size_t>() + 1,
          view.at("reason").get_ref<const std::string&>().c_str());
        else ImGui::Text("View %zu · coverage %.1f%% · residual %.2f mm", view.at("view").get<std::size_t>() + 1,
          view.at("cad_sample_coverage").get<double>() * 100,
          view.at("residual").at("cad_sample_rmse_m").get<double>() * 1000);
      }
      ImGui::TreePop();
    }
  }

  const auto flags = ImGuiTableFlags_RowBg | ImGuiTableFlags_ScrollY | ImGuiTableFlags_SizingStretchProp;
  if (ImGui::BeginTable("Pose captures", 4, flags, {0, line * static_cast<float>(std::min<std::size_t>(views.size() + 1, 8))})) {
    ImGui::TableSetupColumn("View", ImGuiTableColumnFlags_WidthFixed, 42.f);
    ImGui::TableSetupColumn("Capture", ImGuiTableColumnFlags_WidthStretch, 3.f);
    ImGui::TableSetupColumn("Depth inliers", ImGuiTableColumnFlags_WidthFixed, 90.f);
    ImGui::TableSetupColumn("Agreement", ImGuiTableColumnFlags_WidthStretch, 2.f);
    ImGui::TableSetupScrollFreeze(0, 1);
    ImGui::TableHeadersRow();
    ImGuiListClipper clipper;
    clipper.Begin(static_cast<int>(views.size()));
    while (clipper.Step()) {
      for (int i = clipper.DisplayStart; i < clipper.DisplayEnd; ++i) {
        const auto& row = views.at(static_cast<std::size_t>(i));
        ImGui::TableNextRow();
        ImGui::TableSetColumnIndex(0);
        ImGui::Text("%d", i + 1);
        ImGui::TableSetColumnIndex(1);
        ImGui::TextUnformatted(row.at("label").get_ref<const std::string&>().c_str());
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", row.at("path").get_ref<const std::string&>().c_str());
        if (row.at("status") == "excluded") {
          ImGui::TableSetColumnIndex(3);
          ImGui::TextDisabled("Excluded");
          ImGui::SameLine();
          const auto& reason = row.at("reason").get_ref<const std::string&>();
          ImGui::TextUnformatted(reason.c_str());
          if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", reason.c_str());
          continue;
        }
        ImGui::TableSetColumnIndex(2);
        ImGui::Text("%.1f%%", row.at("depth_inlier_score").get<double>() * 100);
        ImGui::TableSetColumnIndex(3);
        const auto shares = row.at("agreeing_views").get<std::size_t>();
        const bool in_group = std::find(group.begin(), group.end(), Json(i)) != group.end();
        if (status == "majority_agreement") ImGui::Text("%zu / %zu · %s", shares, usable - 1,
                                                       in_group ? "Agreement group" : "Outside group");
        else ImGui::Text("%zu / %zu other views", shares, usable - 1);
      }
    }
    ImGui::EndTable();
  }

  if (pairs.empty() || !ImGui::CollapsingHeader("Pose pairs and TCP variation")) return;
  ImGui::Spacing();
  if (ImGui::BeginTable("Pose pairs", 5, flags, {0, line * static_cast<float>(std::min<std::size_t>(pairs.size() + 1, 12))})) {
    ImGui::TableSetupColumn("Views");
    ImGui::TableSetupColumn("Position (mm)");
    ImGui::TableSetupColumn("Rotation (deg)");
    ImGui::TableSetupColumn("TCP (mm / deg)");
    ImGui::TableSetupColumn("Result");
    ImGui::TableSetupScrollFreeze(0, 1);
    ImGui::TableHeadersRow();
    ImGuiListClipper clipper;
    clipper.Begin(static_cast<int>(pairs.size()));
    while (clipper.Step()) {
      for (int i = clipper.DisplayStart; i < clipper.DisplayEnd; ++i) {
        const auto& pair = pairs.at(static_cast<std::size_t>(i));
        ImGui::TableNextRow();
        ImGui::TableSetColumnIndex(0);
        ImGui::Text("%zu / %zu", pair.at("first_view").get<std::size_t>() + 1,
                    pair.at("second_view").get<std::size_t>() + 1);
        ImGui::TableSetColumnIndex(1);
        ImGui::Text("%.2f", pair.at("position_difference_m").get<double>() * 1000);
        ImGui::TableSetColumnIndex(2);
        ImGui::Text("%.2f", pair.at("rotation_difference_deg").get<double>());
        ImGui::TableSetColumnIndex(3);
        if (pair.contains("tcp_position_difference_m")) ImGui::Text("%.2f / %.2f",
          pair.at("tcp_position_difference_m").get<double>() * 1000, pair.at("tcp_rotation_difference_deg").get<double>());
        else ImGui::TextDisabled("—");
        ImGui::TableSetColumnIndex(4);
        if (pair.at("agrees").get<bool>()) ImGui::TextUnformatted("Within limits");
        else ImGui::TextColored({1.f, .65f, .42f, 1.f}, "Outside limits");
      }
    }
    ImGui::EndTable();
  }
}
}
