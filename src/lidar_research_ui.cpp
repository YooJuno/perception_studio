#include "lidar_research_ui.hpp"
#include "perception/loop_review.hpp"
#include "perception/workspace.hpp"

#include <imgui.h>
#include <lidar_viewer/training_job.hpp>

#include <algorithm>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <utility>

namespace perception {
namespace {
namespace fs = std::filesystem;
constexpr const char* kTitle = "Compare LiDAR scans or find revisits";
constexpr const char* kMethods[]{"kiss-matcher", "map-closures"};

struct Dialog {
  std::shared_ptr<const PreparedSession> session;
  std::vector<std::size_t> frames;
  fs::path directory, pending_report;
  std::string scene, error;
  int method{}, anchor = 1, query = 2;
  bool show{}, preparing{}, supports_kiss{};
};

Dialog dialog;
lidar_viewer::TrainingJob worker;

fs::path NewRun()
{
  const auto runs = dialog.directory / "runs";
  fs::create_directories(runs);
  for (int number = 1; number < 100000; ++number) {
    const auto run = runs / ("run-" + std::to_string(number));
    if (fs::create_directory(run)) return run;
  }
  throw std::runtime_error("Choose a new mapping research folder");
}

void Start(bool prepare)
{
  const auto run = NewRun();
  const auto result = run / "result";
  const auto* configured = std::getenv("VISION_STUDIO_PYTHON");
  const auto python = configured && *configured ? fs::path(configured) : fs::u8path(PERCEPTION_PYTHON);
  const auto script = fs::u8path(PERCEPTION_TOOLS) / "lidar_research_workflow.py";
  std::vector<std::string> command{python.u8string(), "-u", script.u8string(), prepare ? "prepare" : "run",
    "--method", kMethods[dialog.method], "--cache", (dialog.directory / "models").u8string()};
  if (!prepare) {
    command.insert(command.end(), {"--recording", dialog.session->manifest.u8string(), "--scene", dialog.scene,
                                   "--output", result.u8string()});
    if (dialog.method == 0) {
      const auto& anchor = dialog.session->frames.at(dialog.frames.at(dialog.anchor - 1));
      const auto& query = dialog.session->frames.at(dialog.frames.at(dialog.query - 1));
      command.insert(command.end(), {"--anchor-frame", anchor.token, "--query-frame", query.token});
    }
  }
  worker.StartCommand(command, run / "worker.log");
  dialog.error.clear();
  dialog.preparing = prepare;
  dialog.pending_report = prepare ? fs::path{} : result / "report.json";
}

bool Poll()
{
  if (!worker.Running()) return false;
  const bool canceled = worker.Stopping();
  worker.Poll();
  if (worker.Running() || canceled) return false;
  if (worker.ExitCode().value_or(1) != 0) {
    dialog.error = worker.LogTail(1600);
    if (dialog.error.empty()) dialog.error = "The original mapping tool exited before publishing results";
  } else if (!dialog.preparing && fs::is_regular_file(dialog.pending_report)) {
    OpenLoopReview(dialog.pending_report);
    return true;
  } else if (!dialog.preparing) {
    dialog.error = "The mapping tool completed without a report";
  }
  return false;
}
}

bool CanRunLidarResearch(const SessionFrame& frame)
{
#if defined(__linux__) && defined(__x86_64__)
  return frame.scan.extension() == ".bin" && (frame.dataset == "nuscenes" || frame.dataset == "kitti-raw" ||
         frame.dataset == "boreas-objects-v1" || frame.dataset == "kitti-odometry");
#else
  (void) frame;
  return false;
#endif
}

void OpenLidarResearch(std::shared_ptr<const PreparedSession> session, std::size_t frame, fs::path directory)
{
  if (worker.Running()) return;
  dialog = {};
  dialog.session = std::move(session);
  dialog.directory = std::move(directory);
  const auto& selected = dialog.session->frames.at(frame);
  dialog.scene = selected.scene;
  dialog.supports_kiss = selected.dataset != "kitti-odometry";
  dialog.method = dialog.supports_kiss ? 0 : 1;
  for (std::size_t i = 0; i < dialog.session->frames.size(); ++i) {
    const auto& row = dialog.session->frames[i];
    if (row.scene != selected.scene || row.dataset != selected.dataset || !CanRunLidarResearch(row)) continue;
    dialog.frames.push_back(i);
    if (frame == i && dialog.frames.size() <= static_cast<std::size_t>(std::numeric_limits<int>::max()))
      dialog.anchor = static_cast<int>(dialog.frames.size());
  }
  if (dialog.frames.size() >= 2 && dialog.frames.size() <= static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    const auto count = static_cast<int>(dialog.frames.size());
    dialog.query = dialog.anchor == count ? count - 1 : dialog.anchor + 1;
  }
  dialog.show = true;
}

void DrawLidarResearch(bool busy)
{
  if (std::exchange(dialog.show, false)) ImGui::OpenPopup(kTitle);
  const auto area = ImGui::GetMainViewport()->WorkSize;
  const float width = std::clamp(area.x - 24.f, 1.f, 480.f);
  ImGui::SetNextWindowSizeConstraints({width, 0.f}, {width, std::max(1.f, area.y - 24.f)});
  if (!ImGui::BeginPopupModal(kTitle, nullptr, ImGuiWindowFlags_AlwaysAutoResize)) return;
  try {
    if (Poll()) {
      ImGui::CloseCurrentPopup();
      ImGui::EndPopup();
      return;
    }
    ImGui::Text("%s · %zu scans", dialog.scene.c_str(), dialog.frames.size());
    ImGui::BeginDisabled(busy || worker.Running());
    ImGui::BeginDisabled(!dialog.supports_kiss);
    ImGui::RadioButton("Align two scans", &dialog.method, 0);
    if (!dialog.supports_kiss && ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
      ImGui::SetTooltip("Choose a nuScenes, KITTI Raw, or Boreas Objects recording to align two scans.");
    ImGui::EndDisabled();
    ImGui::SameLine();
    ImGui::RadioButton("Find revisits in recording", &dialog.method, 1);
    const bool align = dialog.method == 0;
    ImGui::TextWrapped("%s", align ?
      "See how two scans line up. If the dataset supplies reference poses, the report shows the error in meters and degrees." :
      "Search the recording for places visited again. Open each candidate to compare the two local maps.");
    ImGui::TextDisabled("Original research method · %s", align ? "KISS-Matcher" : "MapClosures");
    ImGui::Spacing();
    const bool usable = dialog.frames.size() >= 2 && dialog.frames.size() <= static_cast<std::size_t>(std::numeric_limits<int>::max());
    if (!usable) {
      ImGui::TextWrapped("Open a scene with at least two usable scans.");
    } else if (align) {
      const auto count = static_cast<int>(dialog.frames.size());
      ImGui::SetNextItemWidth(150);
      if (ImGui::InputInt("Reference scan", &dialog.anchor)) dialog.anchor = std::clamp(dialog.anchor, 1, count);
      ImGui::SetNextItemWidth(150);
      if (ImGui::InputInt("Scan to align", &dialog.query)) dialog.query = std::clamp(dialog.query, 1, count);
      if (dialog.anchor == dialog.query) ImGui::TextDisabled("Choose two different scans.");
    }
    std::error_code status;
    const bool installed = fs::is_regular_file(dialog.directory / "models" / kMethods[dialog.method] / "SOURCE.json", status);
    bool start = false;
    if (installed) {
      ImGui::BeginDisabled(!usable || (align && dialog.anchor == dialog.query));
      start = PrimaryAction(align ? "Align scans" : "Search recording");
      ImGui::EndDisabled();
    } else {
      start = PrimaryAction(align ? "Download scan alignment tool" : "Download revisit search tool");
    }
    ImGui::EndDisabled();
    if (start) Start(!installed);
    if (worker.Running()) {
      ImGui::TextDisabled("%s", worker.Stopping() ? "Canceling..." : dialog.preparing ? "Preparing the tool..." :
        align ? "Aligning the selected scans..." : "Looking for revisits...");
      ImGui::BeginDisabled(worker.Stopping());
      if (ImGui::Button("Cancel")) worker.Cancel();
      ImGui::EndDisabled();
    }
  } catch (const std::exception& error) {
    dialog.error = error.what();
  }
  if (!dialog.error.empty()) ImGui::TextWrapped("%s", dialog.error.c_str());
  ImGui::BeginDisabled(worker.Running());
  if (ImGui::Button("Close")) ImGui::CloseCurrentPopup();
  ImGui::EndDisabled();
  ImGui::EndPopup();
}
}
