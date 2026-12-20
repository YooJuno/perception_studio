#include "perception/workspace.hpp"

#include "session_review_bundle_ui.hpp"

#include <imgui.h>
#include <lidar_viewer/file_dialog.hpp>

#include <algorithm>
#include <chrono>
#include <future>
#include <utility>

namespace perception {
namespace {
namespace fs = std::filesystem;

struct ExportDialog {
  std::shared_ptr<const PreparedSession> session;
  fs::path labels, destination, track_revision, road_labels;
  std::string scene, error;
  std::vector<ReviewedFrameSelection> frames;
  std::vector<bool> selected;
  std::optional<std::size_t> initial_frame;
  std::function<void()> resume;
  bool open{}, finished{}, picking_road_labels{};
};

ExportDialog dialog;
std::future<std::vector<ReviewedFrameSelection>> reading;
std::future<void> writing;
lidar_viewer::FileDialog picker;

void ReadSelection()
{
  if (reading.valid()) return;
  dialog.frames.clear();
  dialog.selected.clear();
  dialog.error.clear();
  reading = std::async(std::launch::async, [session = dialog.session, labels = dialog.labels, scene = dialog.scene,
                       revision = dialog.track_revision] {
    return FindReviewedFrames(*session, labels, scene, revision);
  });
}

void StartExport(const fs::path& parent)
{
  std::vector<ReviewedFrameSelection> selection;
  for (std::size_t index = 0; index < dialog.frames.size(); ++index) {
    if (dialog.selected[index]) selection.push_back(dialog.frames[index]);
  }
  const auto name = dialog.scene + (dialog.track_revision.empty() ? "-reviewed" : "-reviewed-tracks");
  dialog.destination = parent / fs::u8path(name);
  for (std::size_t n = 2; fs::exists(dialog.destination); ++n) {
    dialog.destination = parent / fs::u8path(name + "-" + std::to_string(n));
  }
  dialog.error.clear();
  dialog.finished = false;
  writing = std::async(std::launch::async, [session = dialog.session, labels = dialog.labels, scene = dialog.scene,
                       selection = std::move(selection), output = dialog.destination, revision = dialog.track_revision,
                       roads = dialog.road_labels] {
    ExportReviewedScene(*session, labels, scene, selection, output, revision, roads);
  });
}

void PollExport()
{
  using namespace std::chrono_literals;
  if (reading.valid() && reading.wait_for(0ms) == std::future_status::ready) {
    dialog.frames = reading.get();
    for (const auto& frame : dialog.frames)
      dialog.selected.push_back(!dialog.initial_frame || frame.index == *dialog.initial_frame);
  }
  if (const auto path = picker.Poll()) {
    const bool roads = std::exchange(dialog.picking_road_labels, false);
    if (!path->error.empty()) dialog.error = path->error;
    else if (!path->path.empty()) {
      if (roads) {
        dialog.road_labels = path->path;
        dialog.error.clear();
      } else StartExport(path->path);
    }
  }
  if (writing.valid() && writing.wait_for(0ms) == std::future_status::ready) {
    writing.get();
    dialog.finished = true;
  }
}

void DrawFrames()
{
  if (dialog.frames.empty()) {
    if (!reading.valid() && dialog.error.empty()) ImGui::TextWrapped("Save a revision with at least one accepted box.");
    return;
  }
  if (ImGui::SmallButton("Select all")) std::fill(dialog.selected.begin(), dialog.selected.end(), true);
  ImGui::SameLine();
  if (ImGui::SmallButton("Clear selection")) std::fill(dialog.selected.begin(), dialog.selected.end(), false);
  const auto count = std::min<std::size_t>(dialog.frames.size(), 9);
  if (!ImGui::BeginTable("Reviewed frames", 3, ImGuiTableFlags_ScrollY | ImGuiTableFlags_RowBg |
                        ImGuiTableFlags_SizingStretchProp, {0.f, ImGui::GetFrameHeightWithSpacing() * float(count + 1)})) return;
  ImGui::TableSetupColumn("Frame");
  ImGui::TableSetupColumn("Revision");
  ImGui::TableSetupColumn("Approved boxes");
  ImGui::TableSetupScrollFreeze(0, 1);
  ImGui::TableHeadersRow();
  for (std::size_t index = 0; index < dialog.frames.size(); ++index) {
    const auto& frame = dialog.frames[index];
    ImGui::TableNextRow();
    ImGui::TableSetColumnIndex(0);
    const auto label = std::to_string(frame.index + 1);
    bool selected = dialog.selected[index];
    if (ImGui::Checkbox(label.c_str(), &selected)) dialog.selected[index] = selected;
    ImGui::TableSetColumnIndex(1);
    ImGui::Text("v%zu", frame.version);
    ImGui::TableSetColumnIndex(2);
    ImGui::Text("%zu", frame.accepted);
  }
  ImGui::EndTable();
}
}

void OpenReviewedSceneExport(std::shared_ptr<const PreparedSession> session, const fs::path& labels, std::string scene,
                             const fs::path& track_revision, std::optional<std::size_t> initial_frame,
                             std::function<void()> resume)
{
  if (!reading.valid() && !writing.valid() && !picker.Active()) {
    dialog = {};
    dialog.session = std::move(session);
    dialog.labels = labels;
    dialog.scene = std::move(scene);
    dialog.track_revision = track_revision;
    dialog.initial_frame = initial_frame;
    dialog.resume = std::move(resume);
  } else if (resume) {
    throw std::runtime_error("Finish the current label export first.");
  }
  dialog.open = true;
}

void DrawReviewedSceneExport(const fs::path& road_reports_root)
{
  if (!dialog.session) return;
  try {
    if (std::exchange(dialog.open, false)) {
      OpenWorkspacePage("Export reviewed frames");
      if (!writing.valid() && !picker.Active()) ReadSelection();
    }
    PollExport();
  } catch (const std::exception& error) {
    dialog.error = error.what();
  }
  if (!BeginWorkspacePage("Export reviewed frames")) return;
  ImGui::TextUnformatted(dialog.scene.c_str());
  const bool busy = reading.valid() || writing.valid() || picker.Active();
  if (reading.valid()) ImGui::TextDisabled("Reading saved reviews…");
  if (writing.valid()) ImGui::TextDisabled("Copying sensor files and approved labels…");
  ImGui::BeginDisabled(busy);
  DrawFrames();
  const auto count = std::count(dialog.selected.begin(), dialog.selected.end(), true);
  ImGui::BeginDisabled(count == 0);
  if (ImGui::Button(dialog.road_labels.empty() ? "Attach road labels…" : "Change road labels…")) {
    try {
      auto folder = dialog.session->manifest.parent_path();
      if (!dialog.road_labels.empty()) folder = dialog.road_labels.parent_path();
      else if (!road_reports_root.empty() && fs::is_directory(road_reports_root)) folder = road_reports_root;
      picker.OpenFile(folder);
      dialog.picking_road_labels = true;
    } catch (const std::exception& error) { dialog.error = error.what(); }
  }
  ImGui::SetItemTooltip("Select the report.json from Camera + LiDAR → Build road labels.");
  if (!dialog.road_labels.empty()) {
    ImGui::SameLine();
    if (ImGui::SmallButton("Remove")) {
      dialog.road_labels.clear();
      dialog.error.clear();
    }
    ImGui::SetItemTooltip("%s", dialog.road_labels.u8string().c_str());
  }
  const auto button = "Export " + std::to_string(count) + (count == 1 ? " frame…" : " frames…");
  if (ImGui::Button(button.c_str())) {
    try { picker.OpenDirectory(dialog.finished ? dialog.destination.parent_path() : fs::current_path()); }
    catch (const std::exception& error) { dialog.error = error.what(); }
  }
  ImGui::EndDisabled();
  if (!dialog.error.empty()) {
    ImGui::SameLine();
    if (ImGui::SmallButton("Reload reviews")) {
      try { ReadSelection(); }
      catch (const std::exception& error) { dialog.error = error.what(); }
    }
  }
  ImGui::SameLine();
  if (ImGui::Button(dialog.resume ? "Back to failure review" : "Close")) {
    auto resume = std::move(dialog.resume);
    CloseWorkspacePage();
    dialog = {};
    if (resume) resume();
  }
  ImGui::EndDisabled();
  if (dialog.finished) {
    ImGui::TextWrapped("%s", dialog.destination.u8string().c_str());
    if (ImGui::SmallButton("Copy export path")) ImGui::SetClipboardText(dialog.destination.u8string().c_str());
  }
  if (!dialog.error.empty()) ImGui::TextWrapped("%s", dialog.error.c_str());
  EndWorkspacePage();
}
}
