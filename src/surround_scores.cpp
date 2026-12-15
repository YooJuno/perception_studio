#include "surround_scores.hpp"
#include "perception/workspace.hpp"
#include <imgui.h>
#include <nlohmann/json.hpp>
#include <string>
#include <array>

namespace perception::surround
{
namespace
{
using Json = nlohmann::json;
constexpr const char *names[]{"Road", "Sidewalk", "Road users"};

int Mistakes(const Json &value)
{
  return value.at("labels").get<int>() + value.at("predictions").get<int>() -
         2 * value.at("matched").get<int>();
}

void Rate(const Json &value)
{
  ImGui::TableNextColumn();
  if (value.is_number())
    ImGui::Text("%.1f%%", 100 * value.get<double>());
  else
    ImGui::TextDisabled("n/a");
}
}

const Json *LabelScores::Draw(const Json &report, bool busy)
{
  if (ImGui::BeginTable("##PointMetrics", 5, ImGuiTableFlags_RowBg)) {
    for (auto name : {"Class", "IoU", "Precision", "Recall", "Labels"})
      ImGui::TableSetupColumn(name);
    ImGui::TableHeadersRow();
    for (int i = 0; i < 3; ++i) {
      const auto &s = report.at("classes").at(i);
      ImGui::TableNextRow();
      ImGui::TableNextColumn();
      if (ImGui::Selectable(names[i], group == i, ImGuiSelectableFlags_SpanAllColumns))
        group = i;
      Rate(s.at("iou"));
      Rate(s.at("precision"));
      Rate(s.at("recall"));
      ImGui::TableNextColumn();
      ImGui::Text("%d", s.at("labels").get<int>());
    }
    ImGui::EndTable();
  }
  const Json *worst = nullptr;
  int most = 0;
  for (const auto &row : report.at("frames")) {
    int count = Mistakes(row.at("classes").at(group));
    if (count > most) {
      most = count;
      worst = &row;
    }
  }
  if (!worst)
    return nullptr;
  ImGui::BeginDisabled(busy);
  const bool review = ImGui::Button("Review most errors");
  ImGui::EndDisabled();
  SameLineIfFits("Sidewalk   1234 points   scene-1234");
  ImGui::TextWrapped("%s   ·   %d disagreements   ·   %s", names[group], most,
                     worst->at("scene").get_ref<const std::string &>().c_str());
  ImGui::SetItemTooltip("False positives plus misses in one frame, across six views.");
  return review ? worst : nullptr;
}

const Json* DrawNearFieldScores(const Json& report, bool busy, int& direction)
{
  const auto& frames = report.at("frames");
  if (frames.empty() || !frames.front().contains("near_field")) return nullptr;
  if (!ImGui::TreeNode("Near-field evaluation")) return nullptr;
  ImGui::RadioButton("Front", &direction, 0);
  ImGui::SameLine();
  ImGui::RadioButton("Rear", &direction, 1);
  const char* side = direction ? "rear" : "front";
  std::array<std::array<int,4>,2> totals{};
  int fitted = 0, scored = 0, largest = 0;
  const Json* best = nullptr;
  for (const auto& frame : frames) {
    const auto& field = frame.at("near_field");
    fitted += field.at("fits").at("predicted").get<bool>();
    if (field.at(side).is_null()) continue;
    ++scored;
    const auto fixed = field.at(side).at("ego").get<std::array<int,4>>();
    const auto ground = field.at(side).at("ground").get<std::array<int,4>>();
    const auto reduction = fixed[1] - ground[1];
    if (reduction > largest) {
      largest = reduction;
      best = &frame;
    }
    for (int i = 0; i < 4; ++i) {
      totals[0][i] += fixed[i];
      totals[1][i] += ground[i];
    }
  }
  ImGui::TextWrapped("%d / %zu frames scored · Road plane fitted on %d frames", scored, frames.size(), fitted);
  if (ImGui::BeginTable("##Near-field scores", 4, ImGuiTableFlags_RowBg)) {
    for (auto label : {"Height reference","Matched","Extra","Missed"}) ImGui::TableSetupColumn(label);
    ImGui::TableHeadersRow();
    for (int i = 0; i < 2; ++i) {
      ImGui::TableNextRow();
      ImGui::TableNextColumn();
      ImGui::TextUnformatted(i ? "Road plane" : "Ego origin");
      for (int j = 0; j < 3; ++j) {
        ImGui::TableNextColumn();
        ImGui::Text("%d", totals[i][j]);
      }
    }
    ImGui::EndTable();
  }
  ImGui::TextWrapped("Measured returns · 2.2 m wide · 8 m from the bumper · 0.22 to 2.3 m high");
  ImGui::BeginDisabled(busy || !best);
  const bool review = ImGui::Button("Inspect largest reduction");
  ImGui::EndDisabled();
  ImGui::SetItemTooltip("Open the scan where the road plane removes the most extra returns from the selected corridor.");
  ImGui::TreePop();
  return review ? best : nullptr;
}

bool LabelScores::Errors(const Json &views, int &camera)
{
  if (!views.at(0).contains("scores"))
    return false;
  if (focus) {
    focus = false;
    errors = true;
    int most = -1;
    for (int i = 0; i < 6; ++i) {
      const int count = Mistakes(views.at(i).at("scores").at("classes").at(group));
      if (count > most) {
        most = count;
        camera = i;
      }
    }
  }
  SameLineIfFits("Label errors     ");
  ImGui::Checkbox("Label errors", &errors);
  if (!errors)
    return false;
  SameLineIfFits("Road users      ");
  ImGui::SetNextItemWidth(135);
  ImGui::Combo("##LabelClass", &group, names, 3);
  const auto &s = views.at(camera).at("scores").at("classes").at(group);
  int tp = s.at("matched").get<int>();
  ImGui::TextWrapped("This camera   ·   Pink: %d missed   ·   Yellow: %d extra",
                     s.at("labels").get<int>() - tp, s.at("predictions").get<int>() - tp);
  return true;
}
}
