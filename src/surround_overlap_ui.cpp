#include "surround_overlap_ui.hpp"
#include "perception/workspace.hpp"

#include <imgui.h>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <string>
#include <vector>

namespace perception::surround {
namespace {
using Json = nlohmann::json;
constexpr const char* kNames[]{"Fusion KF","Pair assignment"};
constexpr const char* kKeys[]{"fusion","paired"};
constexpr const char* kScores[]{"joined","split","one_view","missing","merged_different"};
constexpr const char* kColumns[]{"Joined","Split IDs","One missing","Both missing","Mixed identities"};
enum CaseFilter { All, Joined, Split, OneMissing, BothMissing, Mixed, Changed };
constexpr const char* kFilters[]{"All cases","Joined","Split IDs","One view missing","Both views missing",
                                 "Mixed identities","Changed outcome"};

std::string CameraLabel(std::string name)
{
  if (name.rfind("CAM_",0) == 0) name.erase(0,4);
  std::replace(name.begin(),name.end(),'_',' ');
  return name;
}

bool Accept(const Json& row, int pair, int filter, const char* key)
{
  if (pair && row.at("pair") != pair-1) return false;
  if (filter == All) return true;
  const auto& mode = row.at("mode");
  if (filter == Changed) return mode.at("fusion").at("outcome") != mode.at("paired").at("outcome");
  if (filter == Mixed) return row.contains("references");
  if (row.contains("references")) return false;
  return mode.at(key).at("outcome") == kScores[filter-Joined];
}

const char* Status(const Json& value)
{
  if (value == "joined") return "Same ID";
  if (value == "split") return "Split IDs";
  if (value == "separate") return "Different IDs";
  if (value == "merged_different") return "One ID for two objects";
  return value == "one_view" ? "One view matched" : "Neither view matched";
}

void Scores(const Json& scores, int pair, int& model, int& filter, int& selected)
{
  const auto view = [&](int m) -> const Json& {
    const auto& all = scores.at(kKeys[m]);
    return pair ? all.at(pair-1) : all;
  };
  const auto method = [&](int m) {
    if (ImGui::Selectable(kNames[m], model == m)) model = m;
  };
  const auto count = [&](int m, int metric) {
    const int value = view(m).value(kScores[metric],0);
    const int choice = Joined + metric;
    ImGui::PushID(m);
    ImGui::PushID(metric);
    if (ImGui::Selectable(std::to_string(value).c_str(), filter == choice && model == m,
                          value ? ImGuiSelectableFlags_None : ImGuiSelectableFlags_Disabled)) {
      model = m;
      filter = choice;
      selected = -1;
    }
    if (value) ImGui::SetItemTooltip("%s", choice == Mixed ? "Compare mixed IDs from either method"
                                                          : "Open cases for this outcome");
    ImGui::PopID();
    ImGui::PopID();
  };

  const bool compact = ImGui::GetContentRegionAvail().x < 640.f;
  if (!ImGui::BeginTable("##Overlap results", compact ? 3 : 6, ImGuiTableFlags_RowBg)) return;
  if (compact) {
    ImGui::TableSetupColumn("Outcome", ImGuiTableColumnFlags_WidthStretch, 1.3f);
    for (const auto* name : kNames) ImGui::TableSetupColumn(name);
    ImGui::TableNextRow(ImGuiTableRowFlags_Headers);
    ImGui::TableNextColumn();
    ImGui::TableHeader("Outcome");
    for (int m = 0; m < 2; ++m) {
      ImGui::TableNextColumn();
      method(m);
    }
    for (int metric = 0; metric < int(std::size(kScores)); ++metric) {
      ImGui::TableNextRow();
      ImGui::TableNextColumn();
      ImGui::TextUnformatted(kColumns[metric]);
      for (int m = 0; m < 2; ++m) {
        ImGui::TableNextColumn();
        count(m, metric);
      }
    }
  } else {
    ImGui::TableSetupColumn("Association");
    for (const auto* heading : kColumns) ImGui::TableSetupColumn(heading);
    ImGui::TableHeadersRow();
    for (int m = 0; m < 2; ++m) {
      ImGui::TableNextRow();
      ImGui::TableNextColumn();
      method(m);
      for (int metric = 0; metric < int(std::size(kScores)); ++metric) {
        ImGui::TableNextColumn();
        count(m, metric);
      }
    }
  }
  ImGui::EndTable();
}
}

void OverlapView(const Json& result, const Json& frames, int& selected, const OverlapPhoto& photo)
{
  static int model{}, filter{Split}, pair{};
  static bool near{};
  if (ImGui::RadioButton("30 m", !near)) near = false;
  ImGui::SameLine();
  if (ImGui::RadioButton("15 m", near)) near = true;
  const auto radius = near ? "15" : "30";
  const auto& pairs = result.at("pairs");
  if (pairs.empty()) return;
  pair = std::clamp(pair,0,int(pairs.size()));
  auto pairName = [&](int i) {
    return CameraLabel(pairs.at(i).at(0).get<std::string>()) + " / " +
           CameraLabel(pairs.at(i).at(1).get<std::string>());
  };
  SameLineIfFits("Front left / Rear left");
  ImGui::SetNextItemWidth(std::min(220.f, ImGui::GetContentRegionAvail().x));
  const auto shownPair = pair ? pairName(pair-1) : "All camera pairs";
  if (ImGui::BeginCombo("##Overlap pair", shownPair.c_str())) {
    if (ImGui::Selectable("All camera pairs", pair == 0)) pair = 0;
    for (int i = 0; i < int(pairs.size()); ++i)
      if (ImGui::Selectable(pairName(i).c_str(), pair == i+1)) pair = i+1;
    ImGui::EndCombo();
  }
  const auto& scores = pair ? result.at("pair_metrics").at(radius) : result.at("metrics").at(radius);
  Scores(scores, pair, model, filter, selected);
  ImGui::SetNextItemWidth(184.f);
  ImGui::Combo("##Overlap filter", &filter, kFilters, int(std::size(kFilters)));
  const auto method = kKeys[model];
  const auto& cases = result.at("cases").at(radius);
  std::vector<int> visible;
  for (int k = 0; k < int(cases.size()); ++k)
    if (Accept(cases.at(k), pair, filter, method)) visible.push_back(k);
  if (visible.empty()) {
    ImGui::TextDisabled("No matching cases in this range.");
    return;
  }
  auto found = std::find(visible.begin(),visible.end(),selected);
  int position = found == visible.end() ? 0 : int(found-visible.begin());
  SameLineIfFits("Previous");
  if (ImGui::Button("Previous")) position = (position + int(visible.size()) - 1) % int(visible.size());
  ImGui::SameLine();
  if (ImGui::Button("Next")) position = (position+1) % int(visible.size());
  SameLineIfFits("Case 123 / 123");
  ImGui::SetNextItemWidth(-1);
  int number = position + 1;
  ImGui::SliderInt("##Overlap case",&number,1,int(visible.size()),("Case %d / "+std::to_string(visible.size())).c_str(),
                   ImGuiSliderFlags_AlwaysClamp);
  selected = visible.at(number-1);
  const auto& item = cases.at(selected);
  const auto& active = item.at("mode").at(method);
  const auto& observations = active.at("observations");
  const int frame = item.at("index").get<int>();
  const auto& cameras = frames.at(frame).at("cameras");
  const auto& left = cameras.at(item.at("views").at(0).get<int>());
  const auto& right = cameras.at(item.at("views").at(1).get<int>());
  const double skew = std::abs(left.at("offset_ms").get<double>() - right.at("offset_ms").get<double>());
  ImGui::TextWrapped("%s   ·   Frame %d   ·   %s", item.at("scene").get_ref<const std::string&>().c_str(),
                     frame+1, item.contains("references") ? "Two labeled objects" : "Same labeled object");
  ImGui::TextWrapped("%s   ·   %.1f ms between exposures", Status(active.at("outcome")), skew);
  ImGui::TextDisabled("White · projected nuScenes label    Teal · detection");
  if (ImGui::TreeNode("Case details")) {
    for (int i = 0; i < 2; ++i)
      ImGui::TextWrapped("%s   ·   %s",kNames[i],Status(item.at("mode").at(kKeys[i]).at("outcome")));
    for (int i = 0; i < 2; ++i) {
      const auto& camera = i == 0 ? left : right;
      const auto name = CameraLabel(camera.at("name").get<std::string>());
      const auto& hit = observations.at(i);
      if (hit.is_null()) ImGui::Text("%s   ·   No match", name.c_str());
      else ImGui::Text("%s   ·   Label overlap %.0f%%", name.c_str(),100*hit.at("iou").get<double>());
    }
    if (ImGui::Button("Copy case")) {
      const Json evidence{{"source_sha256", result.at("source_sha256")}, {"radius_m", near ? 15 : 30},
                          {"camera_exposure_gap_ms", skew}, {"cameras", Json::array({left, right})}, {"case", item}};
      ImGui::SetClipboardText(evidence.dump(2).c_str());
    }
    ImGui::TreePop();
  }
  const auto area = ImGui::GetContentRegionAvail(), start = ImGui::GetCursorPos();
  const bool wide = area.x >= 650.f;
  const float width = wide ? (area.x - 12)/2 : area.x;
  const float height = (wide ? area.y : area.y/2) - 25.f;
  if (height < 50.f) return;
  for (int i = 0; i < 2; ++i) {
    const float x = start.x + (i && wide ? width+12 : 0);
    if (i && wide) ImGui::SetCursorPos({x,start.y});
    const auto& object = observations.at(i);
    const auto name = CameraLabel(pairs.at(item.at("pair").get<int>()).at(i).get<std::string>());
    if (object.is_null()) ImGui::Text("%s   ·   No match", name.c_str());
    else ImGui::Text("%s   ·   %s #%d", name.c_str(), object.at("kind").get_ref<const std::string&>().c_str(),
                     object.at("id").get<int>());
    ImGui::SetCursorPosX(x);
    photo(frame, item.at("views").at(i).get<int>(),item.at("reference").at(i),
          object.is_null() ? nullptr : &object,i,width,height);
  }
}
}
