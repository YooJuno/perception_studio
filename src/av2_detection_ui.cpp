#include "av2_detection_ui.hpp"
#include "fusion_report_job.hpp"
#include "perception/workspace.hpp"
#include "session_detector_models.hpp"

#include <imgui.h>
#include <lidar_viewer/config.hpp>
#include <cmath>
#include <stdexcept>

namespace perception {
bool Argoverse2DetectionSetup::Installed(int index) const
{
  const auto found = installations.find(SessionDetectorModels.at(index).id);
  return found != installations.end() && found->second != lidar_viewer::DetectorModelInstallation::Missing;
}

void DrawArgoverse2DetectionSetup(Argoverse2DetectionSetup& setup, const std::filesystem::path& manifest,
                                 const std::filesystem::path& reports_root, FusionReportJob& job, std::string& error)
{
  constexpr char label[] = "Compare LiDAR models...";
  SameLineIfFits(label);
  if (ImGui::Button(label)) {
    try {
      setup.installations = lidar_viewer::LearnedDetector::ModelInstallations(lidar_viewer::ProjectResourcePath("python"));
      if (!setup.Installed(setup.model)) {
        for (int index = 0; index < static_cast<int>(SessionDetectorModels.size()); ++index) {
          if (setup.Installed(index)) { setup.model = index; break; }
        }
      }
      if (setup.comparison == setup.model || (setup.comparison >= 0 && !setup.Installed(setup.comparison)))
        setup.comparison = -1;
      ImGui::OpenPopup("##Av2Detection");
    } catch (const std::exception& problem) { error = problem.what(); }
  }
  ImGui::SetItemTooltip("Run installed LiDAR detectors on this recording and compare with AV2 annotations.");
  if (!ImGui::BeginPopup("##Av2Detection")) return;
  const auto pick = [&](const char* name, int& current, bool optional) {
    ImGui::SetNextItemWidth(215.f);
    if (!ImGui::BeginCombo(name,current < 0 ? "None" : SessionDetectorModels.at(current).name)) return;
    if (optional && ImGui::Selectable("None",current < 0)) current = -1;
    for (int index = 0; index < static_cast<int>(SessionDetectorModels.size()); ++index) {
      const bool available = setup.Installed(index);
      const auto entry = std::string(SessionDetectorModels[index].name) + (available ? "" : " (not installed)");
      if (ImGui::Selectable(entry.c_str(),current == index,
                           available && (!optional || index != setup.model) ? 0 : ImGuiSelectableFlags_Disabled)) {
        current = index;
        if (!optional && setup.comparison == index) setup.comparison = -1;
      }
    }
    ImGui::EndCombo();
  };
  pick("LiDAR model",setup.model,false);
  pick("Second model",setup.comparison,true);
  ImGui::SetNextItemWidth(215.f);
  ImGui::SliderFloat("Minimum score",&setup.score,.10f,1.f,"%.2f",ImGuiSliderFlags_AlwaysClamp);
  const bool installed = setup.Installed(setup.model);
  if (!installed) ImGui::TextDisabled("Install a detector in LiDAR > Objects.");
  ImGui::BeginDisabled(!installed);
  if (PrimaryAction("Run comparison")) {
    try {
      const auto model = SessionDetectorModels.at(setup.model).id;
      const auto second = setup.comparison >= 0 ? SessionDetectorModels.at(setup.comparison).id : nullptr;
      job.StartArgoverse2Detection(manifest,reports_root,model,second,setup.score);
      setup.running = true;
      error.clear();
      ImGui::CloseCurrentPopup();
    } catch (const std::exception& problem) { error = problem.what(); }
  }
  ImGui::EndDisabled();
  ImGui::EndPopup();
}

void DrawArgoverse2Rescore(Argoverse2DetectionSetup& setup, const std::filesystem::path& manifest,
                           const std::filesystem::path& reports_root, const std::filesystem::path& saved,
                           float current, FusionReportJob& job, std::string& error)
{
  constexpr char label[] = "Change score...";
  SameLineIfFits(label);
  if (ImGui::Button(label)) {
    setup.score = current;
    ImGui::OpenPopup("##Av2Score");
  }
  ImGui::SetItemTooltip("Re-score the saved detections for all models in this report.");
  if (!ImGui::BeginPopup("##Av2Score")) return;
  ImGui::SetNextItemWidth(200.f);
  ImGui::SliderFloat("Minimum score",&setup.score,.10f,1.f,"%.2f",ImGuiSliderFlags_AlwaysClamp);
  ImGui::BeginDisabled(std::abs(setup.score - current) < .0001f);
  if (PrimaryAction("Apply score")) {
    try {
      job.StartArgoverse2Rescore(manifest,reports_root,saved,setup.score);
      setup.running = true;
      error.clear();
      ImGui::CloseCurrentPopup();
    } catch (const std::exception& problem) { error = problem.what(); }
  }
  ImGui::EndDisabled();
  ImGui::EndPopup();
}
}
