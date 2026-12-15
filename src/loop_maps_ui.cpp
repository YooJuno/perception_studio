#include "loop_maps_ui.hpp"
#include "loop_maps.hpp"
#include "mapping_canvas.hpp"

#include <lidar_viewer/file_dialog.hpp>
#include <lidar_viewer/platform.hpp>
#include <lidar_viewer/training_job.hpp>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <future>
#include <optional>

namespace perception {
namespace {
namespace fs = std::filesystem;
namespace canvas = lidar_viewer::mapping_ui;
constexpr char kTitle[] = "Loop map comparison";

std::future<LoopMaps> running;
lidar_viewer::FileDialog picker;
lidar_viewer::TrainingJob update;
fs::path update_queue;
std::optional<LoopMaps> result;
std::string error, map_status;
bool cancelled{};
canvas::MapView view;
float voxel = .4f;
int selected = 1;
int inspected{};
bool separate_dialog{}, opening{};

void FitMaps()
{
  auto bounds = std::vector<Vec3>{};
  bounds.reserve(result->maps[0].map.size() + result->maps[1].map.size());
  for (const auto& map : result->maps) bounds.insert(bounds.end(), map.map.begin(), map.map.end());
  view.Fit(bounds);
}

void Poll()
{
  if (auto picked = picker.Poll()) {
    if (!picked->error.empty()) {
      error = std::move(picked->error);
      opening = true;
    } else if (!picked->path.empty()) {
      OpenSavedLoopMaps(picked->path, separate_dialog);
    }
  }
  if (update.Running()) {
    update.Poll();
    if (!update.Running() && !cancelled) {
      try {
        if (update.ExitCode().value_or(1) != 0) {
          const auto log = update.LogTail(1700);
          throw std::runtime_error(log.empty() ? "3D map update ended before saving a result." : log);
        }
        std::ifstream file(update_queue / "queue.json");
        const auto queue = nlohmann::json::parse(file);
        const auto& job = queue.at("jobs").at(0);
        if (queue.at("type") != "LoopMapQueue" || queue.at("status") != "complete" ||
            job.at("stage") != "loop_maps" || (job.at("status") != "complete" && job.at("status") != "cached"))
          throw std::runtime_error("No completed map comparison in the update queue.");
        map_status = job.at("status") == "cached" ? "Reused saved map" : "Saved new map version";
        const auto comparison = fs::u8path(job.at("output").get<std::string>()) / "maps-1/comparison.json";
        running = std::async(std::launch::async, ReadLoopMaps, comparison);
      } catch (const std::exception& problem) {
        error = problem.what();
      }
    } else if (!update.Running()) {
      map_status = "Map update stopped.";
    }
  }
  if (!running.valid() || running.wait_for(std::chrono::seconds(0)) != std::future_status::ready) return;
  try {
    auto maps = running.get();
    if (!maps.directory.empty()) {
      result = std::move(maps);
      view = {};
      FitMaps();
    }
  } catch (const std::exception& problem) {
    error = problem.what();
  }
}
}

bool LoopMapsBusy() { return running.valid() || picker.Active() || update.Running(); }
float LoopMapVoxel() { return voxel; }

void ResetLoopMaps()
{
  result.reset();
  error.clear();
  map_status.clear();
  selected = 1;
  inspected = 0;
}

void OpenSavedLoopMaps(const std::filesystem::path& file, bool standalone)
{
  if (LoopMapsBusy()) return;
  ResetLoopMaps();
  separate_dialog = standalone;
  opening = true;
  try {
    running = std::async(std::launch::async, ReadLoopMaps, file);
  } catch (const std::exception& problem) {
    error = problem.what();
  }
}

void PickSavedLoopMaps(const std::filesystem::path& start, bool standalone)
{
  if (LoopMapsBusy()) return;
  try {
    separate_dialog = standalone;
    picker.OpenFile(start);
  } catch (const std::exception& problem) {
    ResetLoopMaps();
    error = problem.what();
    opening = true;
  }
}

void OpenLoopMapUpdate(const fs::path& source, float step, bool standalone)
{
  if (LoopMapsBusy()) return;
  ResetLoopMaps();
  separate_dialog = standalone;
  opening = true;
  cancelled = false;
  try {
    const auto absolute = fs::absolute(source);
    const auto graph = fs::canonical(fs::is_directory(absolute) ? absolute : absolute.parent_path());
    if ((!fs::is_directory(source) && source.filename() != "summary.json") || !fs::is_regular_file(graph / "summary.json"))
      throw std::runtime_error("Choose a pose graph summary.json.");
    update_queue = graph / "map-processing";
    fs::create_directories(update_queue);
#ifdef _WIN32
    const auto* configured = _wgetenv(L"VISION_STUDIO_PYTHON");
#else
    const auto* configured = std::getenv("VISION_STUDIO_PYTHON");
#endif
    const auto python = configured && *configured ? fs::path(configured) : fs::u8path(PERCEPTION_PYTHON);
    const auto script = fs::u8path(PERCEPTION_TOOLS) / "loop_map_queue.py";
    update.StartCommand({python.u8string(), "-u", script.u8string(), "--runner", lidar_viewer::ExecutablePath().u8string(),
      "--graph", graph.u8string(), "--queue", update_queue.u8string(), "--voxel", std::to_string(step)},
      update_queue / "worker.log");
  } catch (const std::exception& problem) {
    error = problem.what();
  }
}

void DrawLoopMapControls(const fs::path& graph, bool awaiting_export)
{
  ImGui::BeginDisabled(LoopMapsBusy() || awaiting_export);
  ImGui::SetNextItemWidth(115);
  ImGui::SliderFloat("Voxel (m)", &voxel, .2f, 2.f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
  if (ImGui::Button("Update 3D maps")) OpenLoopMapUpdate(graph, voxel, false);
  ImGui::EndDisabled();
  ImGui::SameLine();
  ImGui::BeginDisabled(LoopMapsBusy());
  if (ImGui::Button("Open saved maps…")) PickSavedLoopMaps(graph, false);
  ImGui::EndDisabled();
  if (result) {
    ImGui::SameLine();
    if (ImGui::Button("Compare maps")) opening = true;
  }
  if (!error.empty()) ImGui::TextWrapped("%s", error.c_str());
}

void DrawLoopMapDialog(bool standalone)
{
  if (standalone != separate_dialog) return;
  Poll();
  if (opening) {
    ImGui::OpenPopup(kTitle);
    opening = false;
  }
  if (!ImGui::IsPopupOpen(kTitle)) return;
  const auto display = ImGui::GetIO().DisplaySize;
  ImGui::SetNextWindowSize({std::min(1100.f, display.x - 24), std::min(730.f, display.y - 24)}, ImGuiCond_Appearing);
  if (!ImGui::BeginPopupModal(kTitle, nullptr)) return;
  if (update.Running()) {
    ImGui::TextUnformatted(cancelled ? "Stopping map update…" : "Checking or rebuilding 3D maps…");
    ImGui::BeginDisabled(cancelled);
    if (ImGui::Button("Cancel")) {
      cancelled = true;
      update.Cancel();
    }
    ImGui::EndDisabled();
  } else if (running.valid()) {
    ImGui::TextUnformatted("Opening saved 3D maps…");
  } else {
    if (ImGui::Button("Close")) ImGui::CloseCurrentPopup();
    if (!error.empty()) ImGui::TextWrapped("%s", error.c_str());
    if (!map_status.empty()) ImGui::TextDisabled("%s", map_status.c_str());
    if (result) {
      ImGui::SameLine();
      ImGui::RadioButton("Initial", &selected, 0);
      ImGui::SameLine();
      ImGui::RadioButton("Optimized", &selected, 1);
      ImGui::SameLine();
      if (ImGui::Checkbox("Top", &view.top)) FitMaps();
      ImGui::SameLine();
      if (ImGui::SmallButton("Fit both")) FitMaps();
      const auto& map = result->maps[static_cast<std::size_t>(selected)];
      ImGui::Text("%zu points · %.2f m voxels", map.map.size(), result->voxel_m);
      if (map.map_limit_reached) {
        ImGui::SameLine();
        ImGui::TextColored({1.f, .69f, .34f, 1.f}, "Map limit reached. Increase the voxel size.");
      }
      if (map.scans.empty()) ImGui::TextDisabled("No trajectory snapshot in this saved version.");
      canvas::DrawMap(view, map, result->maps[0], {}, map.map, false, 0, 0, inspected, 1.f);
      const auto filename = selected == 0 ? "initial.pcd" : "optimized.pcd";
      const auto path = (result->directory / filename).u8string();
      if (ImGui::SmallButton("Copy PCD path")) ImGui::SetClipboardText(path.c_str());
      ImGui::TextWrapped("%s", path.c_str());
    }
  }
  ImGui::EndPopup();
}
}
