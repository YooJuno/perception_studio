#include "grasp_validation_ui.hpp"

#include <imgui.h>

namespace perception {
namespace {
using nlohmann::json;
constexpr const char* methods[]{"One sensor · depth", "One sensor · depth + opening", "Two sensors · depth", "Two sensors · depth + opening"};
constexpr const char* roles[]{"Pick", "Cross-check", "Test"};
constexpr const char* results[]{"Clear", "Collision", "Empty", "Low support", "No pick"};

std::string Sensor(const json& report, const json& fold, const char* role)
{
  return GraspView(report, fold, role).at("sensor").get<std::string>();
}

std::string Label(const json& report, const json& fold)
{
  return "Capture " + fold.at("capture").dump() + "   ·   " + (fold.at("model") == "ggcnn" ? "GG-CNN" : "GG-CNN2") +
         "   ·   " + Sensor(report, fold, "source") + " + " + Sensor(report, fold, "support") +
         "   ·   Test " + Sensor(report, fold, "test");
}

const char* Status(const json& row)
{
  for (int i = 0; i < 5; ++i)
    if (row.at("outcome") == kGraspResults[i]) return results[i];
  return "Unknown";
}

void DrawProjection(const json& view, const json* evidence, studio::render::Texture image)
{
  const float scale = std::min(ImGui::GetContentRegionAvail().x / image.width, 290.f / image.height);
  if (scale <= 0.) return;
  const auto origin = ImGui::GetCursorScreenPos();
  const ImVec2 size{scale * image.width, scale * image.height};
  ImGui::Image(ImTextureID(image.handle), size);
  if (!evidence) return;
  const auto& check = *evidence;
  const auto color = check.at("outcome") == "clear" ? IM_COL32(62,230,162,255) :
                     check.at("outcome") == "collision" ? IM_COL32(255,113,100,255) : IM_COL32(255,184,65,255);
  const auto& jaw = check.at("jaw_uv");
  if (!jaw.is_null()) {
    const auto roi = view.at("preview_roi").get<std::array<float, 4>>();
    ImVec2 line[4];
    for (int i = 0; i < 4; ++i)
      line[i] = {origin.x + (jaw.at(i).at(0).get<float>() - roi[0]) * size.x / roi[2],
                 origin.y + (jaw.at(i).at(1).get<float>() - roi[1]) * size.y / roi[3]};
    auto* draw = ImGui::GetWindowDrawList();
    draw->PushClipRect(origin, {origin.x + size.x, origin.y + size.y}, true);
    draw->AddPolyline(line, 4, IM_COL32(0,0,0,190), 0, 5.f);
    draw->AddPolyline(line, 4, color, 0, 2.5f);
    draw->AddCircleFilled(line[0], 3.5f, color);
    draw->AddCircleFilled(line[3], 3.5f, color);
    draw->PopClipRect();
  }
  ImGui::TextColored(ImGui::ColorConvertU32ToFloat4(color), "%s", Status(check));
  ImGui::SetItemTooltip("%zu visible 5 mm voxels between the fingers. Fewer than three gives low support.", check.at("target_voxels").get<std::size_t>());
  if (check.at("collision").get<bool>()) {
    const char* regions[]{"left_finger", "right_finger", "palm", "approach"};
    const char* labels[]{"Left finger", "Right finger", "Palm", "Approach"};
    int peak = 0;
    for (int i = 1; i < 4; ++i)
      if (check.at(regions[i]) > check.at(regions[peak])) peak = i;
    ImGui::SameLine();
    ImGui::TextDisabled("%s  %.1f%% occupied", labels[peak], 100. * check.at(regions[peak]).get<double>());
  }
}
}

const json& GraspFoldView::Pick(const json& fold) const
{
  if (alternative >= 0 && method == 3) return fold.at("arm_alternatives").at(alternative);
  return fold.at("policies").at(kGraspMethods[method]);
}

void GraspFoldView::Draw(const json& report, const json& study, studio::render::Texture (*upload)(const json&, unsigned))
{
  const auto& data = report.at("sensor_validation");
  const auto& folds = data.at("folds");

  ImGui::SetNextItemWidth(std::max(100.f, ImGui::GetContentRegionAvail().x - 120.f));
  const auto previous = index;
  const auto& current = folds.at(index);
  const auto preview = "Capture " + current.at("capture").dump() +
                       (current.at("model") == "ggcnn" ? "   ·   GG-CNN" : "   ·   GG-CNN2") +
                       "     (" + std::to_string(index + 1) + " / " + std::to_string(folds.size()) + ")";
  if (ImGui::BeginCombo("##Camera order", preview.c_str())) {
    for (std::size_t i = 0; i < folds.size(); ++i) {
      const auto& row = folds.at(i);
      const auto label = Label(report, row) + "   ·   " + Status(row.at("policies").at(kGraspMethods[method]));
      if (ImGui::Selectable(label.c_str(), i == index)) index = i;
      if (index == i) ImGui::SetItemDefaultFocus();
    }
    ImGui::EndCombo();
  }
  ImGui::SameLine();
  if (ImGui::ArrowButton("##Previous sensor", ImGuiDir_Left)) index = (index + folds.size() - 1) % folds.size();
  ImGui::SameLine();
  if (ImGui::ArrowButton("##Next sensor", ImGuiDir_Right)) index = (index + 1) % folds.size();
  const auto& fold = folds.at(index);
  if (previous != index) alternative = -1;
  if (alternative >= 0) {
    ImGui::TextColored({.44f,.82f,.98f,1.f}, "Arm alternative   ·   Rank %d", alternative + 2);
    ImGui::SameLine();
    if (ImGui::SmallButton("Original pick")) alternative = -1;
  }
  const auto& choice = Pick(fold);
  const bool picked = choice.contains("candidate");
  if (!picked) ImGui::TextDisabled("No grasp here. Select another capture or method.");
  const json* views[3];
  for (unsigned i = 0; i < 3; ++i) {
    views[i] = &GraspView(report, fold, kGraspRoles[i]);
    const auto file = views[i]->at("preview").get<std::string>();
    if (files[i] != file) {
      images[i] = upload(*views[i], i + 1);
      files[i] = file;
    }
  }
  const int columns = ImGui::GetContentRegionAvail().x >= 720.f ? 3 : 1;
  if (ImGui::BeginTable("Sensor projections", columns)) {
    for (int i = 0; i < 3; ++i) {
      ImGui::TableNextColumn();
      ImGui::Text("%s  ·  %s", i == 1 && method < 2 ? "Unused" : roles[i], Sensor(report, fold, kGraspRoles[i]).c_str());
      DrawProjection(*views[i], picked ? &choice.at("evidence").at(kGraspRoles[i]) : nullptr, images[i]);
    }
    ImGui::EndTable();
  }
  ImGui::Spacing();
  if (picked)
    ImGui::TextWrapped("%s    /    Candidate %zu  ·  %.1f mm opening  ·  %.0f mm insertion", methods[method],
                       choice.at("candidate").get<std::size_t>() + 1, choice.at("width_m").get<double>() * 1000.,
                       choice.at("insertion_m").get<double>() * 1000.);
  if (!ImGui::TreeNode("Compare selection methods")) return;
  if (alternative >= 0) ImGui::TextDisabled("Counts use original sensor picks, before arm checks.");
  if (!study.is_null()) ImGui::Checkbox("Totals for 21 parts", &aggregate);
  const auto& summary = (aggregate && !study.is_null() ? study : data).at("summary");

  if (ImGui::BeginTable("Grasp policies", 6, ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingStretchProp)) {
    ImGui::TableSetupColumn("Selection");
    for (auto result : results) ImGui::TableSetupColumn(result);
    ImGui::TableHeadersRow();
    for (int i = 0; i < 4; ++i) {
      ImGui::TableNextColumn();
      if (ImGui::Selectable(methods[i], method == i, ImGuiSelectableFlags_SpanAllColumns | ImGuiSelectableFlags_NoAutoClosePopups)) { method = i; alternative = -1; }
      for (auto key : kGraspResults) {
        ImGui::TableNextColumn();
        ImGui::Text("%zu", summary.at(kGraspMethods[i]).at(key).get<std::size_t>());
      }
    }
    ImGui::EndTable();
  }
  ImGui::TreePop();
}
}
