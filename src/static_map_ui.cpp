#include "static_map_ui.hpp"
#include "static_map.hpp"
#include "mapping_canvas.hpp"

#include <lidar_viewer/file_dialog.hpp>
#include <lidar_viewer/training_job.hpp>

#include <algorithm>
#include <chrono>
#include <future>
#include <utility>

namespace perception {
namespace {
namespace fs = std::filesystem;
namespace mapping = lidar_viewer::mapping;
namespace canvas = lidar_viewer::mapping_ui;
constexpr auto kTitle = "Static background";
lidar_viewer::FileDialog picker;
lidar_viewer::TrainingJob filtering;
std::future<MapPair> rebuilding;
std::shared_ptr<mapping::Progress> progress;
std::optional<StaticSceneSummary> summary;
std::optional<MapPair> result;
fs::path tracklets, runs, filtered;
std::string scene, error;
std::array<char, 120> profile{};
bool approved_only{}, show{};
float voxel = .4f;
int selected = 1, inspected{};
canvas::MapView view;

void FitBoth()
{
  std::vector<Vec3> bounds;
  bounds.reserve(result->maps[0].map.size() + result->maps[1].map.size());
  for (const auto& map : result->maps) bounds.insert(bounds.end(), map.map.begin(), map.map.end());
  view.Fit(bounds);
}

void Build()
{
  progress = std::make_shared<mapping::Progress>();
  try {
    rebuilding = std::async(std::launch::async, [capture = filtered, size = voxel, activity = progress] {
      return CompareStaticMaps(capture, size, *activity);
    });
  } catch (...) {
    progress.reset();
    throw;
  }
}

void Poll()
{
  if (auto picked = picker.Poll()) {
    if (!picked->error.empty()) throw std::runtime_error(picked->error);
    if (!picked->path.empty()) {
      tracklets = std::move(picked->path);
      approved_only = false;
      error.clear();
    }
  }
  if (filtering.Running()) {
    const bool cancelled = filtering.Stopping();
    filtering.Poll();
    if (!filtering.Running() && !cancelled) {
      if (filtering.ExitCode().value_or(1) != 0) {
        const auto log = filtering.LogTail(1200);
        throw std::runtime_error(log.empty() ? "Could not create the filtered recording" : log);
      }
      summary = ReadStaticSceneSummary(filtered);
      if (summary->posed_frames >= 2) Build();
    }
  }
  if (rebuilding.valid() && rebuilding.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
    progress.reset();
    auto completed = rebuilding.get();
    if (!completed.directory.empty()) {
      result = std::move(completed);
      view = {};
      FitBoth();
    }
  }
}

void DrawInput(const PreparedSession& session, bool busy)
{
  ImGui::TextUnformatted(scene.c_str());
  ImGui::BeginDisabled(busy || filtering.Running() || picker.Active());
  const bool choose = ImGui::Button("Track file…");
  if (!tracklets.empty()) {
    ImGui::SameLine();
    ImGui::TextUnformatted(tracklets.filename().u8string().c_str());
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", tracklets.u8string().c_str());
  }
  ImGui::SetNextItemWidth(125.f);
  ImGui::InputText("Tracker profile", profile.data(), profile.size());
  if (tracklets.extension() == ".json") ImGui::Checkbox("Approved detections only", &approved_only);
  ImGui::SetNextItemWidth(125.f);
  ImGui::SliderFloat("Map voxel (m)", &voxel, .2f, 2.f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
  ImGui::BeginDisabled(tracklets.empty() || profile.front() == '\0');
  const bool run = ImGui::Button("Create filtered recording");
  ImGui::EndDisabled();
  ImGui::EndDisabled();
  if (choose) picker.OpenFile(tracklets.empty() ? session.manifest.parent_path() : tracklets.parent_path());
  if (run) {
    error.clear();
    filtered = StartStaticScene(filtering, session, scene, tracklets, profile.data(), approved_only, runs);
  }
}

void DrawResult()
{
  ImGui::RadioButton("Original", &selected, 0);
  ImGui::SameLine();
  ImGui::RadioButton("Filtered", &selected, 1);
  ImGui::SameLine();
  if (ImGui::Checkbox("Top", &view.top)) FitBoth();
  ImGui::SameLine();
  if (ImGui::SmallButton("Fit both")) FitBoth();
  ImGui::SameLine();
  ImGui::TextDisabled("%zu shared scan poses", summary->posed_frames);
  const auto& map = result->maps[static_cast<std::size_t>(selected)];
  ImGui::Text("%zu map points", map.map.size());
  if (map.map_limit_reached) {
    ImGui::SameLine();
    ImGui::TextDisabled("Map voxel limit reached");
  }
  canvas::DrawMap(view, map, result->maps[0], {}, map.map, false, 0, 0, inspected, 1.f);
  if (ImGui::SmallButton("Copy PCD path")) {
    const auto path = result->directory / (selected == 0 ? "original.pcd" : "filtered.pcd");
    ImGui::SetClipboardText(path.u8string().c_str());
  }
}
}

void OpenStaticMap(std::string selected_scene, fs::path tracks, std::string_view selected_profile, fs::path location)
{
  scene = std::move(selected_scene);
  tracklets = std::move(tracks);
  runs = std::move(location);
  filtered.clear();
  error.clear();
  approved_only = false;
  profile.fill('\0');
  std::copy_n(selected_profile.begin(), std::min(selected_profile.size(), profile.size() - 1), profile.begin());
  summary.reset();
  result.reset();
  selected = 1;
  inspected = 0;
  show = true;
}

void DrawStaticMap(const std::shared_ptr<const PreparedSession>& session, bool busy, void (*open_recording)(fs::path))
{
  if (std::exchange(show, false)) ImGui::OpenPopup(kTitle);
  const auto display = ImGui::GetIO().DisplaySize;
  ImGui::SetNextWindowSize({std::min(1030.f, display.x - 24), std::min(680.f, display.y - 24)}, ImGuiCond_Appearing);
  if (!ImGui::BeginPopupModal(kTitle)) return;
  try {
    Poll();
    if (!summary && session) DrawInput(*session, busy);
    if (filtering.Running()) {
      ImGui::TextDisabled("%s", filtering.Stopping() ? "Cancelling…" : "Filtering moving-object points…");
      ImGui::BeginDisabled(filtering.Stopping());
      if (ImGui::Button("Cancel")) filtering.Cancel();
      ImGui::EndDisabled();
    }
    if (summary) {
      ImGui::Text("%zu points removed across %zu / %zu scans", summary->removed_points, summary->changed_scans, summary->frames);
      if (summary->posed_frames != summary->frames) ImGui::TextDisabled("%zu scans have a reference pose", summary->posed_frames);
      if (!filtering.Running() && !progress) {
        ImGui::BeginDisabled(busy);
        const bool open = ImGui::Button("Open filtered session");
        ImGui::EndDisabled();
        if (open) {
          open_recording(filtered);
          ImGui::CloseCurrentPopup();
        }
      }
    }
    if (progress) {
      const auto total = summary->posed_frames * 2;
      const auto count = progress->completed.load();
      ImGui::Text("Building maps from shared poses · %zu / %zu", count, total);
      ImGui::ProgressBar(static_cast<float>(count) / static_cast<float>(total));
      ImGui::BeginDisabled(progress->cancel.load() || count >= total);
      if (ImGui::Button("Cancel map build")) progress->cancel.store(true);
      ImGui::EndDisabled();
    }
    if (result) DrawResult();
  } catch (const std::exception& problem) {
    error = problem.what();
  }
  if (!error.empty()) ImGui::TextWrapped("%s", error.c_str());
  ImGui::BeginDisabled(filtering.Running() || progress);
  if (ImGui::Button("Close")) {
    picker.Cancel();
    ImGui::CloseCurrentPopup();
  }
  ImGui::EndDisabled();
  ImGui::EndPopup();
}
}
