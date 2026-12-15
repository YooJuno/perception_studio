#include "lidar_research_ui.hpp"
#include "content_digest.hpp"
#include "perception/loop_review.hpp"
#include "perception/workspace.hpp"

#include <imgui.h>
#include <lidar_viewer/training_job.hpp>
#include <lidar_viewer/platform.hpp>

#include <algorithm>
#include <charconv>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <utility>

namespace perception {
namespace {
namespace fs = std::filesystem;
constexpr const char* kMethods[]{"kiss-matcher", "map-closures", "inlier"};

constexpr const char* kProfiles[]{"default", "sparse", "neighbor"};

struct Dialog {
  std::shared_ptr<const PreparedSession> session;
  std::vector<std::size_t> frames;
  fs::path directory, pending_report, search_runs, recent;
  std::string scene, error, phase;
  double next_phase_read{};
  int method{}, anchor = 1, query = 2, accumulation{}, profile{};
  bool show{}, preparing{}, supports_kiss{}, supports_maps{}, timed{};
  float duration{}, exclusion = 30.f, threshold = .35f;
};

Dialog dialog;
lidar_viewer::TrainingJob worker;

fs::path LatestResult(const fs::path& root, std::string_view prefix, const fs::path& suffix)
{
  fs::path file;
  unsigned newest{};
  std::error_code status;
  fs::directory_iterator cursor(root, status);
  while (!status && cursor != fs::directory_iterator{}) {
    const auto name = cursor->path().filename().u8string();
    if (name.compare(0, prefix.size(), prefix) == 0) {
      unsigned version{};
      const auto end = name.data()+name.size();
      const auto parsed = std::from_chars(name.data()+prefix.size(), end, version);
      std::error_code check;
      if (parsed.ec == std::errc{} && parsed.ptr == end && version > newest &&
          fs::is_regular_file(cursor->path()/suffix, check)) {
        file = cursor->path()/suffix;
        newest = version;
      }
    }
    cursor.increment(status);
  }
  return file;
}

fs::path NewRun()
{
  const auto runs = dialog.method == 2 ? dialog.search_runs : dialog.directory / "runs";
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
  const bool inlier = dialog.method == 2;
  const auto script = fs::u8path(PERCEPTION_TOOLS) / (inlier ? "inlier_workflow.py" : "lidar_research_workflow.py");
  std::vector<std::string> command{python.u8string(), "-u", script.u8string(), prepare ? "prepare" : "run",
                                    "--cache", (dialog.directory / "models").u8string()};
  if (!inlier) command.insert(command.end(), {"--method", kMethods[dialog.method]});
  if (!prepare) {
    command.insert(command.end(), {"--recording", dialog.session->manifest.u8string(), "--scene", dialog.scene,
                                   "--output", result.u8string()});
    if (inlier) {
      command.insert(command.end(), {"--runner", lidar_viewer::ExecutablePath().u8string(),
                                     "--exclusion-seconds", std::to_string(dialog.exclusion),
                                     "--submap-scans", std::to_string(1 + 2 * dialog.accumulation),
                                     "--profile", kProfiles[dialog.profile],
                                     "--threshold", std::to_string(dialog.threshold)});
    } else if (dialog.method == 0) {
      const auto& anchor = dialog.session->frames.at(dialog.frames.at(dialog.anchor - 1));
      const auto& query = dialog.session->frames.at(dialog.frames.at(dialog.query - 1));
      command.insert(command.end(), {"--anchor-frame", anchor.token, "--query-frame", query.token});
    }
  }
  worker.StartCommand(command, run / "worker.log");
  dialog.error.clear();
  dialog.preparing = prepare;
  dialog.next_phase_read = 0.;
  dialog.phase = prepare ? "Preparing InLiER…" : "Estimating scan poses with GICP…";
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
    if (const auto start = dialog.error.rfind("\nInLiER: "); start != std::string::npos)
      dialog.error.erase(0, start + 1);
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
  const auto ext = frame.scan.extension();
  return ext == ".npy" || (ext == ".bin" && (frame.dataset == "nuscenes" || frame.dataset == "kitti-raw" ||
         frame.dataset == "boreas-objects-v1" || frame.dataset == "kitti-odometry" || frame.dataset == "kitti"));
}

const char* LidarResearchLabel(const SessionFrame& frame)
{
#if defined(__linux__) && defined(__x86_64__)
  if (frame.scan.extension() == ".bin" && frame.dataset != "kitti" && frame.dataset != "kitti-odometry")
    return "Align scans or find revisits…";
#else
  (void)frame;
#endif
  return "Find revisits…";
}

void OpenLidarResearch(std::shared_ptr<const PreparedSession> session, std::size_t frame, fs::path directory, bool inlier)
{
  if (worker.Running()) return;
  dialog = {};
  dialog.session = std::move(session);
  dialog.directory = std::move(directory);
  const auto& selected = dialog.session->frames.at(frame);
  dialog.scene = selected.scene;
  const auto identity = dialog.session->manifest.u8string() + "\n" + dialog.scene;
  dialog.search_runs = dialog.directory / "runs" / ("inlier-" + ContentSha256(identity));
  dialog.recent = LatestResult(dialog.search_runs, "run-", "result/report.json");
  if (!dialog.recent.empty()) {
    const auto saved = LatestResult(dialog.recent.parent_path() / "loop-reviews/report", "v", "loops.json");
    if (!saved.empty()) dialog.recent = saved;
  }
#if defined(__linux__) && defined(__x86_64__)
  dialog.supports_maps = selected.scan.extension() == ".bin" && selected.dataset != "kitti";
  dialog.supports_kiss = dialog.supports_maps && selected.dataset != "kitti-odometry";
#endif
  dialog.method = inlier ? 2 : dialog.supports_kiss ? 0 : dialog.supports_maps ? 1 : 2;
  dialog.timed = !selected.timestamp_domain.empty();
  std::optional<std::int64_t> previous;
  for (std::size_t i = 0; i < dialog.session->frames.size(); ++i) {
    const auto& row = dialog.session->frames[i];
    if (row.scene != selected.scene) continue;
    if (!CanRunLidarResearch(row) || row.dataset != selected.dataset || !row.timestamp_ns ||
        row.timestamp_domain != selected.timestamp_domain || (previous && *row.timestamp_ns <= *previous))
      dialog.timed = false;
    previous = row.timestamp_ns;
    dialog.frames.push_back(i);
    if (frame == i && dialog.frames.size() <= static_cast<std::size_t>(std::numeric_limits<int>::max()))
      dialog.anchor = static_cast<int>(dialog.frames.size());
  }
  if (dialog.frames.size() >= 2 && dialog.frames.size() <= static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    if (dialog.timed) {
      const auto begin = *dialog.session->frames[dialog.frames.front()].timestamp_ns;
      dialog.duration = float((static_cast<long double>(*previous) - begin) / 1e9L);
      dialog.exclusion = std::min(30.f, dialog.duration * .6f);
    }
    const auto count = static_cast<int>(dialog.frames.size());
    dialog.query = dialog.anchor == count ? count - 1 : dialog.anchor + 1;
  }
  dialog.show = true;
}

void DrawLidarResearch(bool busy)
{
  const auto* kTitle = dialog.supports_kiss ? "Align scans or find revisits" : "Find revisits";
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
    if (dialog.supports_maps) {
      if (dialog.supports_kiss) {
        ImGui::RadioButton("Align two scans", &dialog.method, 0);
        ImGui::SameLine();
      }
      if (dialog.supports_kiss && ImGui::RadioButton("Find revisits", dialog.method != 0) && dialog.method == 0)
        dialog.method = 1;
      if (dialog.method != 0) {
        int method = dialog.method - 1;
        ImGui::SetNextItemWidth(180.f);
        if (ImGui::Combo("Method", &method, "MapClosures\0InLiER\0")) dialog.method = method + 1;
      }
    }
    const bool align = dialog.method == 0, inlier = dialog.method == 2;
    if (inlier) {
      ImGui::TextDisabled("InLiER 1.2.1   ·   GICP odometry   ·   %.1f s", dialog.duration);
      ImGui::SetNextItemWidth(218.f);
      ImGui::Combo("Scan input", &dialog.accumulation, "Single scan\0Compare 1 and 3 scans\0Compare 1 and 5 scans\0");
      if (dialog.accumulation)
        ImGui::TextWrapped("Same GICP poses for both searches. Accumulation restarts after recording gaps.");
      if (ImGui::TreeNode("Search settings")) {
        ImGui::SetNextItemWidth(190.f);
        ImGui::Combo("Matching", &dialog.profile, "InLiER default\0Sparse heights\0Sparse + nearby bins\0");
        ImGui::SetItemTooltip("Sparse lowers the minimum shared height rows from 3 to 1. Nearby bins also allows a one-bin offset during verification.");
        ImGui::SetNextItemWidth(190.f);
        ImGui::SliderFloat("Ignore recent scans", &dialog.exclusion, .1f, std::max(.1f, dialog.duration - .1f),
                           "%.1f s", ImGuiSliderFlags_AlwaysClamp);
        ImGui::SetNextItemWidth(190.f);
        ImGui::SliderFloat("Minimum score", &dialog.threshold, .01f, 1.f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
        ImGui::TreePop();
      }
    } else ImGui::TextDisabled("%s", align ? "KISS-Matcher" : "MapClosures");
    const bool usable = (!inlier || (dialog.timed && dialog.duration > dialog.exclusion)) && dialog.frames.size() >= 2 && dialog.frames.size() <= static_cast<std::size_t>(std::numeric_limits<int>::max());
    if (!usable) {
      ImGui::TextWrapped("%s", inlier ? "Open a longer scene with increasing scan timestamps." : "Open a scene with at least two usable scans.");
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
    bool start = false, open_recent = false;
    if (installed) {
      ImGui::BeginDisabled(!usable || (align && dialog.anchor == dialog.query));
      start = PrimaryAction(align ? "Align scans" : inlier && dialog.accumulation ? "Compare searches" : "Search recording");
      ImGui::EndDisabled();
    } else {
      ImGui::BeginDisabled(!usable);
      start = PrimaryAction(inlier ? "Install InLiER" : align ? "Download scan alignment tool" : "Download revisit search tool");
      ImGui::EndDisabled();
    }
    if (inlier && !dialog.recent.empty()) {
      const auto label = dialog.recent.filename() == "loops.json" ? "Resume review" : "Open last search";
      SameLineIfFits(label);
      open_recent = ImGui::Button(label);
    }
    ImGui::EndDisabled();
    if (open_recent) {
      OpenLoopReview(dialog.recent);
      ImGui::CloseCurrentPopup();
    }
    if (!worker.Running() && !busy && inlier && installed && !dialog.error.empty()) {
      SameLineIfFits("Reinstall");
      if (ImGui::Button("Reinstall")) Start(true);
    }
    if (start) Start(!installed);
    if (worker.Running()) {
      if (inlier && ImGui::GetTime() >= dialog.next_phase_read) {
        dialog.next_phase_read = ImGui::GetTime() + .5;
        const auto tail = worker.LogTail(4096);
        const auto search = tail.rfind("Searching for revisits");
        const auto checking = tail.rfind("Checking candidate transforms");
        if (checking != std::string::npos && (search == std::string::npos || checking > search))
          dialog.phase = "Checking reference poses…";
        else if (dialog.accumulation && search != std::string::npos)
          dialog.phase = tail.find(" 1 scan(s)", search) != std::string::npos ?
            "1 / 2   Single scans…" : "2 / 2   Accumulated scans…";
        else if (tail.find("GICP refinement") != std::string::npos) dialog.phase = "Refining scan pairs…";
        else if (!dialog.accumulation && (search != std::string::npos || tail.find("Encoding query") != std::string::npos))
          dialog.phase = "Searching earlier scans…";
        else if (tail.find("Building wheel for inlier") != std::string::npos) dialog.phase = "Building InLiER…";
      }
      ImGui::TextDisabled("%s", worker.Stopping() ? "Canceling..." : inlier ? dialog.phase.c_str() : dialog.preparing ? "Preparing the tool..." :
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
