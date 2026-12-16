#include "occtrack360_image_export_ui.hpp"

#include "fusion_report_job.hpp"
#include "perception/workspace.hpp"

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
struct ExportRequest {
  fs::path home;
  int drive, frame;
};
lidar_viewer::FileDialog picker;
FusionReportJob job;
std::optional<ExportRequest> pending;
Json result;
std::string error;
}

void PollOccTrack360ImageExport()
{
  try {
    if (const auto picked = picker.Poll()) {
      const auto request = std::exchange(pending,std::nullopt);
      if (!picked->error.empty()) throw std::runtime_error(picked->error);
      if (request && !picked->path.empty()) {
        job.StartOccTrack360ImageExport(request->home,picked->path,request->drive,request->frame);
        result = nullptr;
      }
    }
    if (const auto report = job.Poll()) {
      std::ifstream input(*report);
      auto parsed = Json::parse(input);
      if (parsed.at("type") != "OccTrack360ImageLabels" || parsed.at("schema_version") != 1)
        throw std::runtime_error("Invalid OccTrack360 camera label report");
      result = std::move(parsed);
    }
  } catch (const std::exception& problem) { error = problem.what(); }
}

void DrawOccTrack360ImageExport(const fs::path& home, int drive, int frame)
{
  SameLineIfFits("Save training sample…");
  ImGui::BeginDisabled(job.Active() || picker.Active());
  if (ImGui::SmallButton("Save training sample…")) {
    try {
      picker.OpenDirectory(home);
      pending = ExportRequest{home,drive,frame};
      error.clear();
    } catch (const std::exception& problem) { error = problem.what(); }
  }
  ImGui::EndDisabled();
  if (job.Active()) {
    SameLineIfFits("Cancel export");
    if (ImGui::SmallButton("Cancel export")) job.Cancel();
  }
  if (!result.is_null() && result.at("drive") == drive && result.at("recorded_frame") == frame) {
    ImGui::TextDisabled("Saved %zu camera views  ·  %zu labelled pixels%s",
                        result.at("views").size(),result.at("labelled_pixels").get<std::size_t>(),
                        result.at("lidar_file").is_string() ? "  ·  original LiDAR" : "");
    const auto& motion = result.at("ego_motion");
    if (motion.contains("file")) {
      SameLineIfFits("Recorded future poses 12/12");
      ImGui::TextDisabled("Recorded future poses %d/12",motion.at("valid_future_samples").get<int>());
    } else {
      SameLineIfFits("Recorded poses unavailable");
      ImGui::TextDisabled("Recorded poses unavailable");
      if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s",motion.at("unavailable_reason").get_ref<const std::string&>().c_str());
    }
    SameLineIfFits("Copy sample folder");
    if (ImGui::SmallButton("Copy sample folder"))
      ImGui::SetClipboardText(result.at("export_path").get_ref<const std::string&>().c_str());
  }
  if (!error.empty()) ImGui::TextWrapped("%s",error.c_str());
}

void ReleaseOccTrack360ImageExport()
{
  picker.Cancel();
  job.Cancel();
  pending.reset();
  result = nullptr;
  error.clear();
}
}
