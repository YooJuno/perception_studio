#include "occupancy_run_ui.hpp"
#include "perception/workspace.hpp"

#include <imgui.h>
#include <lidar_viewer/file_dialog.hpp>
#include <lidar_viewer/training_job.hpp>

#include <algorithm>
#include <array>
#include <charconv>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace perception {
namespace {
namespace fs = std::filesystem;
lidar_viewer::TrainingJob worker;
lidar_viewer::FileDialog picker;
struct Input {
  const char* label;
  const char* arg;
  fs::path path;
};
struct Run {
  bool setup = true, cuda{}, prepare{}, opened{}, refresh = true;
  int method{}, selected{};
  double next_read{};
  std::string phase, error;
  fs::path folder, latest, resume;
  std::array<Input, 4> inputs{{
    {"Python environment…", "--environment", {}}, {"CAN bus folder…", "--canbus", {}},
    {"Weights…", "--checkpoint", {}}, {"CVT-Occ checkout…", "--upstream", {}}
  }};
  bool IsModel() const { return method == 2; }
  const char* Method() const { return IsModel() ? "model" : method == 1 ? "tracks" : "coverage"; }
};
Run state;

fs::path Runs(const fs::path& datasets)
{
  return datasets.parent_path() / "occupancy-reviews" / state.Method();
}

void ListRuns(const fs::path& root)
{
  state.refresh = false;
  state.latest.clear();
  state.resume.clear();
  unsigned latest{}, pending{};
  std::error_code error;
  fs::directory_iterator it(root, error);
  while (!error && it != fs::directory_iterator{}) {
    const auto name = it->path().filename().u8string();
    if (name.rfind("run-", 0) == 0) {
      unsigned number{};
      const auto end = name.data() + name.size();
      const auto parsed = std::from_chars(name.data() + 4, end, number);
      if (parsed.ec == std::errc{} && parsed.ptr == end) {
        const auto& path = it->path();
        if (fs::is_regular_file(path / "complete.json")) {
          if (number > latest && fs::is_regular_file(path / "review.json")) {
            state.latest = path;
            latest = number;
          }
        } else if (state.IsModel() && number > pending && fs::is_regular_file(path / "evaluation/history.pth")) {
          state.resume = path;
          pending = number;
        }
      }
    }
    it.increment(error);
  }
  if (pending <= latest) state.resume.clear();
}

void Start(const fs::path& datasets, bool prepare, bool resume)
{
  state.error.clear();
  state.next_read = 0;
  state.prepare = prepare;
  state.opened = false;
  state.phase = "Checking inputs…";
  const auto* configured = std::getenv("VISION_STUDIO_PYTHON");
  const auto python = configured && *configured ? fs::u8path(configured) : fs::u8path(PERCEPTION_PYTHON);
  const auto script = fs::u8path(PERCEPTION_TOOLS) / "occupancy_workflow.py";
  std::vector<std::string> args{python.u8string(), "-Bu", script.u8string(),
                                prepare ? "prepare" : state.Method(), "--datasets", datasets.u8string()};
  fs::create_directories(datasets);
  if (prepare) {
    worker.StartCommand(args, datasets / "occupancy-setup.log");
    return;
  }
  const auto root = Runs(datasets);
  fs::create_directories(root);
  if (resume) {
    state.folder = state.resume;
    args.push_back("--resume");
  } else {
    for (unsigned n = 1; ; ++n) {
      state.folder = root / ("run-" + std::to_string(n));
      if (fs::create_directory(state.folder)) break;
      if (n == std::numeric_limits<unsigned>::max()) throw std::runtime_error("No free evaluation folders");
    }
  }
  args.insert(args.end(), {"--output", state.folder.u8string()});
  if (state.IsModel()) {
    for (const auto& input : state.inputs)
      if (!input.path.empty()) args.insert(args.end(), {input.arg, input.path.u8string()});
    if (state.cuda) args.insert(args.end(), {"--device", "cuda:0"});
  }
  worker.StartCommand(args, state.folder / (resume ? "resume.log" : "worker.log"));
  state.setup = false;
}

void ChooseInput(int index)
{
  auto& input = state.inputs[index];
  if (ImGui::Button(input.label)) {
    state.selected = index;
    const auto initial = input.path.empty() ? fs::current_path() : input.path.parent_path();
    if (index == 2) picker.OpenFile(initial);
    else picker.OpenDirectory(initial);
  }
  if (input.path.empty()) return;
  const auto name = input.path.filename().u8string();
  SameLineIfFits(name.c_str());
  ImGui::TextUnformatted(name.c_str());
  ImGui::SetItemTooltip("%s", input.path.u8string().c_str());
  SameLineIfFits("Clear");
  if (ImGui::SmallButton(index == 0 ? "Clear##env" : index == 1 ? "Clear##can" :
                         index == 2 ? "Clear##weights" : "Clear##source")) input.path.clear();
}
}

void SetupOccupancyRun()
{
  if (!worker.Running()) state.setup = state.refresh = true;
}

bool OccupancySetupVisible() { return state.setup || (worker.Running() && !state.opened); }
void HideOccupancySetup() { state.setup = false; state.error.clear(); }
bool OccupancyRunBusy() { return worker.Running() || picker.Active(); }
void ReleaseOccupancyPicker() { picker.Cancel(); }

std::optional<fs::path> PollOccupancyRun()
{
  if (auto selection = picker.Poll()) {
    if (!selection->error.empty()) state.error = selection->error;
    else if (!selection->path.empty()) {
      state.inputs[state.selected].path = selection->path;
      state.error.clear();
    }
  }
  if (!worker.Running()) return {};
  const bool cancel = worker.Stopping();
  worker.Poll();
  if (!worker.Running()) {
    state.refresh = true;
    if (cancel || state.prepare || worker.ExitCode().value_or(1) != 0) {
      state.setup = true;
      if (!cancel && worker.ExitCode().value_or(1)) {
        auto tail = worker.LogTail(2048);
        const auto at = tail.rfind("Occupancy: ");
        if (at != std::string::npos) tail.erase(0, at + 11);
        tail.erase(tail.find_last_not_of("\r\n ") + 1);
        state.error = tail.substr(tail.find_last_of("\r\n") + 1);
        if (state.error.empty()) state.error = "The evaluation did not finish.";
      }
      return {};
    }
    if (!fs::is_regular_file(state.folder / "complete.json")) {
      state.setup = true;
      state.error = "The evaluation did not publish a complete report.";
      return {};
    }
    if (!state.opened) return state.folder;
  } else if (ImGui::GetTime() >= state.next_read) {
    state.next_read = ImGui::GetTime() + .45;
    const auto tail = worker.LogTail(4096);
    const auto at = tail.rfind("Occupancy | ");
    if (at != std::string::npos) state.phase = tail.substr(at+12, tail.find_first_of("\r\n", at+12) - (at+12));
    if (!state.prepare && !state.opened && fs::is_regular_file(state.folder / "review.json")) {
      state.opened = true;
      return state.folder;
    }
  }
  return {};
}

std::optional<fs::path> DrawOccupancyRun(const fs::path& datasets, bool has_report)
{
  if (worker.Running()) {
    ImGui::TextWrapped("%s", worker.Stopping() ? "Canceling…" : state.phase.c_str());
    if (!worker.Stopping()) {
      SameLineIfFits("Cancel");
      if (ImGui::Button("Cancel")) worker.Cancel();
    }
    return {};
  }
  if (datasets.empty()) {
    ImGui::TextWrapped("Set a writable dataset folder to evaluate nuScenes Mini.");
    return {};
  }
  if (has_report && !state.setup) {
    if (ImGui::Button("New evaluation")) state.setup = state.refresh = true;
    return {};
  }
  if (picker.Active()) return {};
  std::optional<fs::path> result;
  ImGui::TextDisabled("nuScenes Mini   ·   2 validation scenes   ·   81 frames");
  ImGui::SetNextItemWidth(std::min(360.f, ImGui::GetContentRegionAvail().x));
  if (ImGui::Combo("##OccupancyMethod", &state.method,
                   "LiDAR coverage · reference boxes\0LiDAR coverage · saved tracks\0BEVFormer-Occ · 6 cameras\0")) {
    state.refresh = true;
    state.error.clear();
  }
  if (state.refresh) ListRuns(Runs(datasets));
  const bool raw = fs::is_regular_file(datasets / "nuscenes-mini/raw/v1.0-mini/scene.json");
  const bool ready = raw && fs::is_regular_file(datasets / "occ3d-mini/provenance.json");
  if (!ready) {
    ImGui::TextWrapped("%s", raw ? "Download Occ3D labels · 2.89 GB source archives" :
                                   "Download nuScenes Mini and Occ3D labels. Allow 12 GB of free space.");
    if (PrimaryAction("Prepare data")) Start(datasets, true, false);
  } else {
    if (state.IsModel()) {
      ImGui::TextWrapped("CVT-Occ requires its Python 3.8 environment and the nuScenes CAN bus pose logs.");
      ChooseInput(0);
      ChooseInput(1);
      ImGui::Checkbox("Use CUDA", &state.cuda);
      if (ImGui::CollapsingHeader("Model files")) {
        ImGui::TextWrapped("Automatic download · Original source and weights (757 MB). Choose existing files below to reuse them.");
        ChooseInput(2);
        ChooseInput(3);
      }
    } else if (state.method == 1) {
      ImGui::TextWrapped("Use saved tracks for scene-0103 and scene-0916. Both need Track at full LiDAR rate with the same model and score.");
    } else {
      ImGui::TextWrapped("Compare 1 vs 5 scans with Occ3D and inspect motion using nuScenes reference boxes.");
    }
    const bool needCan = state.inputs[1].path.empty() && !fs::is_directory(datasets / "nuscenes-mini/raw/can_bus");
    ImGui::BeginDisabled(state.IsModel() && (needCan || state.inputs[0].path.empty()));
    const bool run = PrimaryAction(state.IsModel() ? "Run inference" : "Compare scans");
    bool resume = false;
    if (!state.resume.empty()) {
      SameLineIfFits("Resume inference");
      resume = ImGui::Button("Resume inference");
    }
    ImGui::EndDisabled();
    if (run || resume) Start(datasets, false, resume);
  }
  if (!state.latest.empty()) {
    SameLineIfFits("Last results");
    if (ImGui::Button("Last results")) {
      state.setup = false;
      result = state.latest;
    }
  }
  if (has_report && !worker.Running()) {
    SameLineIfFits("Back");
    if (ImGui::Button("Back")) { state.error.clear(); state.setup = false; }
  }
  if (!state.error.empty()) ImGui::TextWrapped("%s", state.error.c_str());
  return result;
}
}
