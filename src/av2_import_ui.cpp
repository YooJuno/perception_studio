#include "av2_import_ui.hpp"

#include "fusion_report_job.hpp"
#include "perception/workspace.hpp"

#include <algorithm>
#include <array>
#include <fstream>
#include <imgui.h>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <utility>

namespace perception {
namespace {
namespace fs = std::filesystem;

struct Recording {
  const char* key;
  const char* title;
  const char* log;
};

constexpr std::array<Recording,2> recordings{{
    {"intersection","Busy intersection","04994d08-156c-3018-9717-ba0e29be8153"},
    {"street","Street with cyclists","02678d04-cc9f-3148-9f95-1ba66347dff9"},
}};

FusionReportJob job;
bool show{};
int selected{};
std::string error;
}

void OpenArgoverse2Import()
{
  show = true;
}

const char* Argoverse2RecordingName(std::string_view log)
{
  for (const auto& recording : recordings)
    if (log == recording.log) return recording.title;
  return nullptr;
}

std::optional<fs::path> DrawArgoverse2Import(const fs::path& datasets, bool busy)
{
  constexpr auto title = "Argoverse 2 Sensor recordings";
  if (std::exchange(show,false)) ImGui::OpenPopup(title);
  const auto viewport = ImGui::GetMainViewport();
  ImGui::SetNextWindowPos(viewport->GetCenter(),ImGuiCond_Appearing,{.5f,.5f});
  ImGui::SetNextWindowSizeConstraints({std::min(420.f,viewport->WorkSize.x-24.f),0.f},
                                      {std::min(510.f,viewport->WorkSize.x-24.f),viewport->WorkSize.y-24.f});
  if (!ImGui::BeginPopupModal(title,nullptr,ImGuiWindowFlags_AlwaysAutoResize)) return {};
  std::optional<fs::path> result;
  try {
    if (const auto file = job.Poll()) {
      std::ifstream input(*file);
      const auto report = nlohmann::json::parse(input);
      const auto& scene = recordings.at(selected);
      const auto manifest = fs::canonical(fs::u8path(report.at("recording").get<std::string>()));
      const auto expected = fs::canonical(datasets / "argoverse2/recordings" / scene.log / "frames.jsonl");
      if (report.at("type") != "Argoverse2Import" || report.at("schema_version") != 1 ||
          report.at("log_id") != scene.log || manifest != expected)
        throw std::runtime_error("Invalid Argoverse 2 recording report");
      result = manifest;
      ImGui::CloseCurrentPopup();
    }
    ImGui::BeginDisabled(job.Active());
    for (int index = 0; index < static_cast<int>(recordings.size()); ++index) {
      const auto& scene = recordings.at(index);
      if (ImGui::RadioButton(scene.title,selected == index)) {
        selected = index;
        error.clear();
      }
    }
    ImGui::EndDisabled();
    const auto& scene = recordings.at(selected);
    if (job.Active()) {
      const auto status = job.SurroundProgress();
      ImGui::TextUnformatted(status.empty() ? "Preparing the original AV2 runtime and recording…" : status.c_str());
      if (ImGui::SmallButton("Cancel download")) job.Cancel();
    } else {
      const auto manifest = datasets / "argoverse2/recordings" / scene.log / "frames.jsonl";
      const bool available = fs::is_regular_file(manifest);
      ImGui::TextDisabled("Seven ring cameras · LiDAR · official 3D tracks");
      ImGui::BeginDisabled(busy || datasets.empty());
      const bool start = ImGui::Button(available ? "Open recording" : "Download and open");
      ImGui::EndDisabled();
      if (start) {
        error.clear();
        if (available) {
          result = manifest;
          ImGui::CloseCurrentPopup();
        } else job.StartArgoverse2Import(datasets,scene.key);
      }
      SameLineIfFits("Close");
      if (ImGui::Button("Close")) ImGui::CloseCurrentPopup();
    }
  } catch (const std::exception& problem) { error = problem.what(); }
  if (!error.empty()) ImGui::TextWrapped("%s",error.c_str());
  ImGui::EndPopup();
  return result;
}
}
