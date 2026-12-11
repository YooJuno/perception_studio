#include "loop_maps_ui.hpp"
#include "loop_maps.hpp"
#include "mapping_canvas.hpp"

#include <algorithm>
#include <chrono>
#include <future>
#include <memory>
#include <optional>

namespace perception {
namespace {
namespace mapping = lidar_viewer::mapping;
namespace canvas = lidar_viewer::mapping_ui;
constexpr char kTitle[] = "Loop map comparison";

std::future<LoopMaps> running;
std::shared_ptr<mapping::Progress> progress;
std::optional<LoopMaps> result;
std::string error;
std::size_t total{};
canvas::MapView view;
float voxel = .4f;
int selected = 1;
int inspected{};

void FitMaps()
{
  auto bounds = std::vector<Vec3>{};
  bounds.reserve(result->maps[0].map.size() + result->maps[1].map.size());
  for (const auto& map : result->maps) bounds.insert(bounds.end(), map.map.begin(), map.map.end());
  view.Fit(bounds);
}

void Poll()
{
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
  progress.reset();
}
}

bool LoopMapsBusy() { return running.valid(); }

void ResetLoopMaps()
{
  result.reset();
  error.clear();
  selected = 1;
  inspected = 0;
}

void DrawLoopMapControls(const std::filesystem::path& graph, std::size_t poses, bool awaiting_export)
{
  ImGui::BeginDisabled(LoopMapsBusy() || awaiting_export);
  ImGui::SetNextItemWidth(115);
  ImGui::SliderFloat("Voxel (m)", &voxel, .2f, 2.f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
  if (ImGui::Button("Rebuild both 3D maps")) {
    error.clear();
    total = poses * 2;
    progress = std::make_shared<mapping::Progress>();
    try {
      running = std::async(std::launch::async, [graph, step = voxel, activity = progress] {
        return RebuildLoopMaps(graph, step, *activity);
      });
      ImGui::OpenPopup(kTitle);
    } catch (const std::exception& problem) {
      progress.reset();
      error = problem.what();
    }
  }
  ImGui::EndDisabled();
  if (result) {
    ImGui::SameLine();
    if (ImGui::Button("Compare maps")) ImGui::OpenPopup(kTitle);
  }
  if (!error.empty()) ImGui::TextWrapped("%s", error.c_str());
}

void DrawLoopMapDialog()
{
  Poll();
  const auto display = ImGui::GetIO().DisplaySize;
  ImGui::SetNextWindowSize({std::min(1100.f, display.x - 24), std::min(730.f, display.y - 24)}, ImGuiCond_Appearing);
  if (!ImGui::BeginPopupModal(kTitle, nullptr)) return;
  if (progress) {
    const auto count = progress->completed.load();
    const bool saving = count >= total;
    if (saving) ImGui::TextUnformatted("Saving PCD files…");
    else ImGui::Text("Rebuilding 3D maps · %zu / %zu scans", count, total);
    ImGui::ProgressBar(total ? static_cast<float>(count) / static_cast<float>(total) : 0.f);
    const bool cancelling = progress->cancel.load();
    ImGui::BeginDisabled(cancelling || saving);
    if (ImGui::Button(cancelling ? "Cancelling…" : "Cancel")) progress->cancel.store(true);
    ImGui::EndDisabled();
  } else {
    if (ImGui::Button("Close")) ImGui::CloseCurrentPopup();
    if (!error.empty()) ImGui::TextWrapped("%s", error.c_str());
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
      ImGui::Text("%zu points", map.map.size());
      if (map.map_limit_reached) {
        ImGui::SameLine();
        ImGui::TextColored({1.f, .69f, .34f, 1.f}, "Map limit reached. Increase the voxel size.");
      }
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
