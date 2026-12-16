#include "parkocc_odometry_ui.hpp"

#include "content_digest.hpp"
#include "fusion_report_job.hpp"
#include "mapping_review_ui.hpp"

#include <imgui.h>
#include <nlohmann/json.hpp>

#include <fstream>
#include <iterator>
#include <utility>

namespace perception {
namespace {
namespace fs = std::filesystem;
using Json = nlohmann::json;

struct Result {
  fs::path file;
  PreparedSession recording;
  MappingReview metrics;
  std::map<std::string, double> times;
  std::map<std::string, std::string> failures;
};

FusionReportJob job;
std::optional<Result> result;
std::string error;
bool open{};

Result ReadResult(const fs::path& file)
{
  std::ifstream stream(file);
  const auto data = Json::parse(stream);
  if (data.at("type") != "ParkOccOdometry" || data.at("schema_version") != 1)
    throw std::runtime_error("Unexpected ParkOcc odometry result");
  const auto manifest = fs::u8path(data.at("manifest").get<std::string>());
  std::ifstream input(manifest, std::ios::binary);
  const std::string contents{std::istreambuf_iterator<char>(input), {}};
  if (ContentSha256(contents) != data.at("manifest_sha256"))
    throw std::runtime_error("The ParkOcc recording changed. Run the comparison again.");
  auto recording = ReadPreparedSession(manifest);
  auto metrics = ReadMappingReview(file.parent_path() / "evaluation/summary.json", recording);
  return {file, std::move(recording), std::move(metrics),
          data.at("mapping_seconds").get<std::map<std::string, double>>(),
          data.at("failures").get<std::map<std::string, std::string>>()};
}

fs::path LatestResult(const fs::path& runs)
{
  fs::path latest;
  fs::file_time_type time{};
  std::error_code problem;
  for (const auto& run : fs::directory_iterator(runs, problem)) {
    const auto file = run.path() / "result/report.json";
    const auto modified = fs::last_write_time(file, problem);
    if (!problem && (latest.empty() || modified > time)) {
      latest = file;
      time = modified;
    }
  }
  return latest;
}
}

void OpenParkOccOdometry() { open = true; }

std::optional<ParkOccScanSelection> DrawParkOccOdometry(const fs::path& home, bool busy)
{
  constexpr auto title = "ParkOcc garage odometry";
  const auto runs = home / "parkocc-odometry/runs";
  try {
    if (auto file = job.Poll()) result = ReadResult(*file);
    if (open && !result && !home.empty()) {
      if (const auto file = LatestResult(runs); !file.empty()) result = ReadResult(file);
    }
  } catch (const std::exception& problem) {
    error = problem.what();
  }
  if (std::exchange(open, false)) ImGui::OpenPopup(title);
  if (!ImGui::BeginPopupModal(title, nullptr, ImGuiWindowFlags_AlwaysAutoResize)) return {};
  std::optional<ParkOccScanSelection> selection;
  ImGui::TextDisabled("Scene 25  ·  128 consecutive LiDAR scans  ·  Approx. 67 MB");
  if (job.Active()) {
    const auto progress = job.ParkOccOdometryProgress();
    ImGui::TextUnformatted(progress.empty() ? "Preparing the ParkOcc recording…" : progress.c_str());
    ImGui::SameLine();
    if (ImGui::Button("Cancel")) job.Cancel();
  } else {
    ImGui::BeginDisabled(busy || home.empty());
    if (ImGui::Button(result ? "Run again" : "Compare ICP, GICP and NDT")) {
      try {
        job.StartParkOccOdometry(home, runs);
        error.clear();
      } catch (const std::exception& problem) { error = problem.what(); }
    }
    ImGui::EndDisabled();
  }
  if (!error.empty()) {
    ImGui::PushTextWrapPos(ImGui::GetCursorPosX() + 525.f);
    ImGui::TextUnformatted(error.c_str());
    ImGui::PopTextWrapPos();
  }
  if (result) {
    ImGui::Separator();
    DrawMappingMetrics(result->metrics, "Published ParkOcc poses", &result->times);
    for (const auto& [method, failure] : result->failures)
      ImGui::TextWrapped("%s: %s", method.c_str(), failure.c_str());
    ImGui::BeginDisabled(busy);
    if (ImGui::Button("Open LiDAR scans…")) selection = ParkOccScanSelection{result->recording.manifest, {}};
    ImGui::SameLine();
    if (ImGui::SmallButton("Copy report path")) ImGui::SetClipboardText(result->file.u8string().c_str());
    if (ImGui::TreeNode("Inspect largest position errors")) {
      for (const auto& method : result->metrics.methods) {
        ImGui::PushID(method.name.c_str());
        const auto& worst = method.frames.front();
        const auto& frame = result->recording.frames.at(worst.index);
        if (ImGui::SmallButton((method.name + " · scan " + frame.token).c_str()))
          selection = ParkOccScanSelection{result->recording.manifest, frame.token};
        ImGui::SameLine();
        ImGui::TextDisabled("%.3f m", worst.position_error_m);
        ImGui::PopID();
      }
      ImGui::TreePop();
    }
    ImGui::EndDisabled();
  }
  if (ImGui::Button("Close") || selection) ImGui::CloseCurrentPopup();
  ImGui::EndPopup();
  return selection;
}
}
