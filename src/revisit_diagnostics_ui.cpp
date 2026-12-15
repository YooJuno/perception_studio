#include "revisit_diagnostics_ui.hpp"
#include "perception/workspace.hpp"

#include <imgui.h>
#include <algorithm>
#include <array>
#include <string_view>

namespace perception {
namespace {
constexpr std::array<const char*, 9> filters{
  "All misses", "Not checked", "Verification failed", "Below score", "Pose mismatch",
  "Overlap below 70%", "Heading over 45 deg", "Similar views", "Matched"
};
constexpr std::array<std::string_view, 4> stages{
  "not_verified", "failed_verification", "below_threshold", "pose_disagreement"
};
bool Includes(const RevisitExample& row, int choice)
{
  if (choice == 8) return row.stage == "matched";
  if (row.stage == "matched") return false;
  if (choice == 0) return true;
  if (choice == 5) return row.overlap && *row.overlap < .70;
  if (choice == 6) return row.heading && *row.heading > 45.;
  if (choice == 7) return row.overlap && row.heading && *row.overlap >= .80 && *row.heading <= 15.;
  return row.stage == stages.at(choice-1);
}
}

void RevisitBrowser::Select(const RevisitSearch& info, int choice)
{
  active = true;
  filter = choice;
  position = 0;
  visible.clear();
  for (std::size_t i = 0; i < info.examples.size(); ++i)
    if (Includes(info.examples[i], choice)) visible.push_back(i);
}

const RevisitExample& RevisitBrowser::Current(const RevisitSearch& info) const
{
  return info.examples.at(visible.at(position));
}

bool RevisitBrowser::Draw(const RevisitSearch& info, bool busy)
{
  bool changed = false;
  ImGui::BeginDisabled(busy);
  ImGui::SetNextItemWidth(std::min(224.f, ImGui::GetContentRegionAvail().x));
  if (ImGui::BeginCombo("##Examples", filters.at(filter))) {
    for (int choice = 0; choice < int(filters.size()); ++choice) {
      const auto count = std::count_if(info.examples.begin(), info.examples.end(),
                                       [&](const auto& row) { return Includes(row, choice); });
      if (!count) continue;
      const auto title = std::string(filters[choice]) + "   " + std::to_string(count);
      if (ImGui::Selectable(title.c_str(), choice == filter)) {
        Select(info, choice);
        changed = true;
      }
      if (choice == 7) ImGui::SetItemTooltip("At least 80%% overlap and up to 15 degrees of heading change.");
    }
    ImGui::EndCombo();
  }
  if (ImGui::GetContentRegionAvail().x > 510.f) ImGui::SameLine();
  const int total = int(visible.size());
  ImGui::BeginDisabled(total < 2);
  if (ImGui::ArrowButton("##Previous return", ImGuiDir_Left)) {
    position = (position + total - 1) % total;
    changed = true;
  }
  ImGui::SameLine();
  int value = position + 1;
  const auto format = "Return %d of " + std::to_string(total);
  ImGui::SetNextItemWidth(166.f);
  if (ImGui::SliderInt("##Revisit", &value, 1, total, format.c_str(), ImGuiSliderFlags_AlwaysClamp)) {
    position = value - 1;
    changed = true;
  }
  ImGui::SameLine();
  if (ImGui::ArrowButton("##Next return", ImGuiDir_Right)) {
    position = (position + 1) % total;
    changed = true;
  }
  ImGui::EndDisabled();
  ImGui::EndDisabled();
  const auto& row = Current(info);
  const auto stage = std::find(stages.begin(), stages.end(), row.stage);
  const auto* label = stage == stages.end() ? "Matched" : filters[1 + (stage - stages.begin())];
  ImGui::Text("%s    Scans %zu and %zu    %.2f m apart", label, row.anchor, row.query, row.distance);
  ImGui::SetItemTooltip("Closest reference scan at the furthest stage reached by this query.");
  if (row.overlap) ImGui::Text("Surface overlap   %.1f%%", 100. * *row.overlap);
  else ImGui::TextDisabled("No overlap measurement");
  ImGui::SetItemTooltip("Reference-aligned keyframes at 3-50 m. Average of both directions.\n"
                        "A 0.5 m cell matches if its centroid is within 0.75 m of the other scan.");
  if (row.heading) {
    SameLineIfFits("Heading   180.0 deg");
    ImGui::Text("Heading   %.1f deg", *row.heading);
  }
  if (row.drift) {
    SameLineIfFits("Odometry error   100.0 m / 180 deg");
    ImGui::Text("Odometry error   %.2f m / %.1f deg", *row.drift, *row.rotation);
    ImGui::SetItemTooltip("Relative Studio GICP pose against the reference. Measured before loop correction.");
  } else {
    SameLineIfFits("Recording gap");
    ImGui::TextDisabled("Recording gap");
    ImGui::SetItemTooltip("The pair spans a gap. Relative odometry error is unavailable.");
  }
  return changed;
}
}
