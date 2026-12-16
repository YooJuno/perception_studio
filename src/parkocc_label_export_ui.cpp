#include "parkocc_label_export_ui.hpp"

#include "fusion_report_job.hpp"
#include "perception/workspace.hpp"

#include <array>
#include <fstream>
#include <imgui.h>
#include <lidar_viewer/file_dialog.hpp>
#include <nlohmann/json.hpp>
#include <optional>
#include <stdexcept>
#include <utility>

namespace perception::surround {
namespace {
namespace fs = std::filesystem;
using Json = nlohmann::json;

struct Export {
  fs::path home, manifest;
  std::array<int, 3> range;
  std::string digest;
};

lidar_viewer::FileDialog picker;
FusionReportJob job;
std::optional<Export> pending;
std::string currentDigest, error;
std::array<int, 3> range{1, 1, 1};
Json result;
}

void PollParkOccLabelExport()
{
  try {
    if (auto selection = picker.Poll()) {
      auto request = std::exchange(pending, std::nullopt);
      error = selection->error;
      if (request && !selection->path.empty()) {
        job.StartParkOccLabelExport(request->home, request->manifest, selection->path, request->range, request->digest);
        result = nullptr;
      }
    }
    if (const auto file = job.Poll()) {
      std::ifstream input(*file);
      auto document = Json::parse(input);
      if (document.at("type") != "ParkOccPointLabelExport" || document.at("schema_version") != 1)
        throw std::runtime_error("Unexpected point-label export result");
      result = std::move(document);
    }
  } catch (const std::exception& problem) {
    error = problem.what();
  }
}

void CancelParkOccLabelExport()
{
  picker.Cancel();
  pending.reset();
  job.Cancel();
}

void DrawParkOccLabelExport(const fs::path& home, const Json& recording)
{
  constexpr auto title = "Export ParkOcc sequence";
  const auto& digest = recording.at("input_digest").get_ref<const std::string&>();
  const auto count = recording.at("frame_count").get<int>();
  if (digest != currentDigest) {
    currentDigest = digest;
    range = {1, count, 1};
  }
  SameLineIfFits("Export sequence…");
  if (ImGui::Button("Export sequence…")) ImGui::OpenPopup(title);
  ImGui::SetNextWindowPos(ImGui::GetMainViewport()->GetCenter(), ImGuiCond_Appearing, {.5f,.5f});
  if (!ImGui::BeginPopupModal(title, nullptr, ImGuiWindowFlags_AlwaysAutoResize)) return;
  if (job.Active()) {
    const auto status = job.SurroundProgress();
    ImGui::TextUnformatted(status.empty() ? "Preparing point labels…" : status.c_str());
    SameLineIfFits("Cancel export");
    if (ImGui::Button("Cancel export")) job.Cancel();
  } else {
    ImGui::BeginDisabled(picker.Active());
    constexpr const char* labels[]{"First frame", "Last frame", "Step"};
    for (std::size_t i = 0; i < range.size(); ++i) {
      if (i) ImGui::SameLine();
      ImGui::SetNextItemWidth(65.f);
      ImGui::InputInt(labels[i], &range[i], 0, 0);
    }
    const bool valid = range[0] >= 1 && range[1] >= range[0] && range[1] <= count && range[2] >= 1;
    ImGui::BeginDisabled(!valid);
    if (ImGui::Button("Choose folder and export…")) {
      error.clear();
      try {
        const auto manifest = fs::u8path(recording.at("source").get<std::string>());
        picker.OpenDirectory(home);
        pending = Export{home, manifest, range, digest};
      } catch (const std::exception& problem) { error = problem.what(); }
    }
    ImGui::EndDisabled();
    if (valid) {
      ImGui::SameLine();
      ImGui::TextDisabled("%d/%d frames", (range[1]-range[0])/range[2]+1, count);
    }
    ImGui::EndDisabled();
  }
  if (!result.is_null() && result.at("input_sha256") == digest) {
    ImGui::Text("Exported %d frames  ·  %llu labeled points", result.at("frames").get<int>(),
                result.at("occupancy_labelled").get<unsigned long long>());
    if (ImGui::SmallButton("Copy dataset folder path"))
      ImGui::SetClipboardText(result.at("export_path").get_ref<const std::string&>().c_str());
  }
  if (!error.empty()) ImGui::TextWrapped("%s", error.c_str());
  if (ImGui::Button("Close")) ImGui::CloseCurrentPopup();
  ImGui::EndPopup();
}
}
