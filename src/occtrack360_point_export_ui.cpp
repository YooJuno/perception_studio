#include "occtrack360_point_export_ui.hpp"

#include "fusion_report_job.hpp"
#include "perception/workspace.hpp"

#include <algorithm>
#include <array>
#include <fstream>
#include <imgui.h>
#include <lidar_viewer/file_dialog.hpp>
#include <nlohmann/json.hpp>
#include <optional>
#include <stdexcept>
#include <utility>

namespace perception {
namespace {
namespace fs = std::filesystem;
using Json = nlohmann::json;
enum class ExportKind { PointLabels, TrainingSamples };
struct ExportRequest {
  fs::path home,source;
  std::array<int,3> range;
  bool adjacent;
  ExportKind kind;
};
FusionReportJob job;
lidar_viewer::FileDialog picker;
std::optional<ExportRequest> pending;
std::array<int,3> range{1,1,1};
Json result;
std::string error;
int suggestedFrame{};
bool adjacent{};
ExportKind kind = ExportKind::PointLabels;
}

void PollOccTrack360PointExport()
{
  try {
    if (const auto picked = picker.Poll()) {
      const auto request = std::exchange(pending,std::nullopt);
      if (!picked->error.empty()) throw std::runtime_error(picked->error);
      if (request && !picked->path.empty()) {
        if (request->kind == ExportKind::TrainingSamples)
          job.StartOccTrack360TrainingExport(request->home,request->source,picked->path,request->range);
        else job.StartOccTrack360PointExport(request->home,request->source,picked->path,request->range,request->adjacent);
        result = nullptr;
        error.clear();
      }
    }
    if (const auto report = job.Poll()) {
      std::ifstream stream(*report);
      auto parsed = Json::parse(stream);
      const auto& type = parsed.at("type");
      if ((type != "OccTrack360PointLabels" && type != "OccTrack360TrainingSet") || parsed.at("schema_version") != 1)
        throw std::runtime_error("Invalid OccTrack360 export report");
      result = std::move(parsed);
    }
  } catch (const std::exception& problem) { error = problem.what(); }
}

void DrawOccTrack360PointExport(const fs::path& home, const fs::path& source, int frame, int frameCount,
                               const std::vector<int>& rawFrames, const std::vector<int>& pairs)
{
  constexpr auto title = "Export OccTrack360 dataset";
  SameLineIfFits("Export dataset…");
  ImGui::BeginDisabled(home.empty() || rawFrames.empty());
  if (ImGui::Button("Export dataset…")) {
    if (!job.Active()) {
      if (pairs.empty()) kind = ExportKind::PointLabels;
      const auto& candidates = kind == ExportKind::TrainingSamples ? pairs : rawFrames;
      auto nearest = std::lower_bound(candidates.begin(),candidates.end(),frame);
      if (nearest != candidates.begin() && (nearest == candidates.end() || frame-*(nearest-1) < *nearest-frame)) --nearest;
      const int available = *nearest;
      range = {available,available,1};
      suggestedFrame = available == frame ? 0 : available;
    }
    ImGui::OpenPopup(title);
  }
  ImGui::EndDisabled();
  const auto viewport = ImGui::GetMainViewport();
  ImGui::SetNextWindowPos(viewport->GetCenter(),ImGuiCond_Always,{.5f,.5f});
  const float width = std::min(viewport->WorkSize.x-26,510.f);
  ImGui::SetNextWindowSizeConstraints({width,0.f},{width,viewport->WorkSize.y-26});
  if (!ImGui::BeginPopupModal(title,nullptr,ImGuiWindowFlags_AlwaysAutoResize)) return;
  if (job.Active()) {
    const auto status = job.SurroundProgress();
    ImGui::TextUnformatted(status.empty() ? "Preparing the recordings…" : status.c_str());
    SameLineIfFits("Cancel export");
    if (ImGui::Button("Cancel export")) job.Cancel();
  } else {
    ImGui::BeginDisabled(picker.Active());
    if (ImGui::RadioButton("LiDAR point labels",kind == ExportKind::PointLabels)) {
      kind = ExportKind::PointLabels;
      suggestedFrame = 0;
    }
    SameLineIfFits("Camera + LiDAR samples");
    ImGui::BeginDisabled(pairs.empty());
    if (ImGui::RadioButton("Camera + LiDAR samples",kind == ExportKind::TrainingSamples)) {
      kind = ExportKind::TrainingSamples;
      suggestedFrame = 0;
    }
    ImGui::EndDisabled();
    const bool training = kind == ExportKind::TrainingSamples;
    if (suggestedFrame && range[0] == suggestedFrame && range[1] == suggestedFrame)
      ImGui::TextDisabled("Nearest available frame %d",suggestedFrame);
    constexpr const char* labels[]{"First frame","Last frame","Step"};
    for (std::size_t index = 0; index < range.size(); ++index) {
      if (index) SameLineIfFits("000000000000000");
      ImGui::SetNextItemWidth(65.f);
      ImGui::InputInt(labels[index],&range[index],0,0);
    }
    const bool valid = range[0] >= 1 && range[1] >= range[0] && range[1] <= frameCount && range[2] >= 1;
    const auto& candidates = training ? pairs : rawFrames;
    const auto available = valid ? std::count_if(candidates.begin(),candidates.end(),[](int candidate) {
      return candidate >= range[0] && candidate <= range[1] && (candidate-range[0])%range[2] == 0;
    }) : 0;
    const int requested = valid ? (range[1]-range[0])/range[2]+1 : 0;
    if (valid) ImGui::TextDisabled("%td / %d selected frames have %s",available,requested,
                                  training ? "camera and LiDAR" : "raw LiDAR");
    else ImGui::TextDisabled("Use frame numbers from 1 to %d",frameCount);
    if (!training) {
      ImGui::Checkbox("Fill static labels from adjacent scans",&adjacent);
      ImGui::SetItemTooltip("Fill an unlabelled return when both nearby scans agree on its static class.");
    }
    ImGui::BeginDisabled(available == 0);
    if (ImGui::Button("Choose folder and export…")) {
      try {
        picker.OpenDirectory(home);
        pending = ExportRequest{home,source,range,adjacent,kind};
        error.clear();
      } catch (const std::exception& problem) { error = problem.what(); }
    }
    ImGui::EndDisabled();
    ImGui::EndDisabled();
  }
  std::error_code comparison;
  if (!result.is_null() && fs::equivalent(fs::u8path(result.at("source_recording").get<std::string>()),source,comparison)) {
    if (result.at("type") == "OccTrack360TrainingSet") {
      ImGui::Text("Saved %d samples  ·  %d camera views",result.at("samples").get<int>(),result.at("camera_views").get<int>());
      ImGui::TextDisabled("%d complete future paths  ·  %zu unavailable pairs",
                          result.at("complete_future_paths").get<int>(),result.at("skipped_scans").size());
    } else {
      ImGui::Text("Exported frames %zu  ·  Labelled returns %zu",result.at("frames").size(),result.at("labelled_count").get<std::size_t>());
      if (result.value("adjacent_static_labels",false))
        ImGui::TextDisabled("%zu original labels  ·  %zu filled from adjacent scans",
                            result.at("direct_labelled_count").get<std::size_t>(),result.at("recovered_static_count").get<std::size_t>());
    }
    ImGui::TextWrapped("%s",result.at("export_path").get_ref<const std::string&>().c_str());
    if (ImGui::SmallButton("Copy dataset folder"))
      ImGui::SetClipboardText(result.at("export_path").get_ref<const std::string&>().c_str());
  }
  if (!error.empty()) ImGui::TextWrapped("%s",error.c_str());
  if (ImGui::Button("Close")) {
    picker.Cancel();
    pending.reset();
    ImGui::CloseCurrentPopup();
  }
  ImGui::EndPopup();
}

void ReleaseOccTrack360PointExport()
{
  picker.Cancel();
  pending.reset();
  job.Cancel();
  result = nullptr;
  suggestedFrame = 0;
}
}
