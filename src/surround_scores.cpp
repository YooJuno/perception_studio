#include "surround_scores.hpp"
#include "perception/workspace.hpp"
#include <imgui.h>
#include <nlohmann/json.hpp>
#include <string>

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
