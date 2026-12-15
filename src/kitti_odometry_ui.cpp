#include "kitti_odometry_ui.hpp"
#include "perception/workspace.hpp"

#include <imgui.h>
#include <lidar_viewer/training_job.hpp>

#include <array>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>

namespace perception
{
namespace
{
namespace fs = std::filesystem;
struct Drive {
  const char *number;
  int scans;
  float seconds, gigabytes;
};
constexpr std::array<Drive, 11> drives{{{"00", 4541, 470.6f, 8.83f},
                                        {"01", 1101, 114.f, 1.86f},
                                        {"02", 4661, 483.3f, 9.37f},
                                        {"03", 801, 82.7f, 1.59f},
                                        {"04", 271, 28.1f, .55f},
                                        {"05", 2761, 287.5f, 5.52f},
                                        {"06", 1101, 114.3f, 2.15f},
                                        {"07", 1101, 114.3f, 2.14f},
                                        {"08", 4071, 422.9f, 7.99f},
                                        {"09", 1591, 165.f, 3.17f},
                                        {"10", 1201, 124.5f, 2.42f}}};
struct Installer {
  lidar_viewer::TrainingJob worker;
  int choice{6}, completed{};
  double next_poll{};
  bool open{}, running{}, cancelled{};
  std::string error;
} state;

fs::path Python()
{
#ifdef _WIN32
  const auto *configured = _wgetenv(L"VISION_STUDIO_PYTHON");
#else
  const auto *configured = std::getenv("VISION_STUDIO_PYTHON");
#endif
  return configured && *configured ? fs::path(configured) : fs::u8path(PERCEPTION_PYTHON);
}

fs::path Recording(const fs::path &root, const Drive &drive)
{
  return root / (std::string("prepared-odometry-") + drive.number) / "frames.jsonl";
}

void Poll()
{
  if (!state.running)
    return;
  state.worker.Poll();
  if (state.worker.Running()) {
    if (ImGui::GetTime() >= state.next_poll) {
      const auto log = state.worker.LogTail(256);
      if (auto i = log.rfind("Scans "); i != std::string::npos) {
        int n{}, total{};
        if (std::sscanf(log.c_str() + i, "Scans %d/%d", &n, &total) == 2 && n >= 0 && n <= total &&
            total == drives[state.choice].scans)
          state.completed = n;
      }
      state.next_poll = ImGui::GetTime() + .3;
    }
    return;
  }
  state.running = false;
  if (!state.cancelled && state.worker.ExitCode().value_or(1) != 0) {
    state.error = state.worker.LogTail(700);
    if (const auto i = state.error.rfind("KITTI Odometry: "); i != std::string::npos)
      state.error.erase(0, i);
    if (state.error.empty())
      state.error = "Download stopped. Retry to resume.";
  }
}

void Start(const fs::path &datasets)
{
  state.completed = 0;
  state.cancelled = false;
  state.error.clear();
  try {
    fs::create_directories(datasets);
    const auto script = fs::u8path(PERCEPTION_TOOLS) / "kitti_odometry.py";
    state.worker.StartCommand(
        {Python().u8string(), "-u", script.u8string(), datasets.u8string(), drives[state.choice].number},
        datasets / "kitti-odometry.log");
    state.running = true;
  } catch (const std::exception &e) {
    state.error = e.what();
  }
}
} // namespace

void OpenKittiOdometry() { state.open = true; }

std::optional<fs::path> DrawKittiOdometry(const fs::path &datasets, bool busy)
{
  Poll();
  constexpr auto title = "KITTI Odometry";
  if (std::exchange(state.open, false))
    ImGui::OpenPopup(title);
  if (!ImGui::BeginPopupModal(title, nullptr, ImGuiWindowFlags_AlwaysAutoResize))
    return {};
  std::optional<fs::path> selected;
  std::error_code ec;
  ImGui::BeginDisabled(state.running || busy);
  ImGui::SetNextItemWidth(220.f);
  const auto preview = std::string("Sequence ") + drives[state.choice].number;
  if (ImGui::BeginCombo("##Sequence", preview.c_str())) {
    for (int i = 0; i < int(drives.size()); ++i) {
      const auto &item = drives[i];
      const bool ready = fs::is_regular_file(Recording(datasets, item), ec);
      char name[80];
      std::snprintf(name, sizeof(name), "%s    %4d scans    %s", item.number, item.scans,
                    ready ? "Installed" : "");
      if (ImGui::Selectable(name, state.choice == i)) {
        state.choice = i;
        state.error.clear();
      }
      if (state.choice == i)
        ImGui::SetItemDefaultFocus();
    }
    ImGui::EndCombo();
  }
  ImGui::EndDisabled();
  const auto &drive = drives[state.choice];
  const auto manifest = Recording(datasets, drive);
  const bool installed = fs::is_regular_file(manifest, ec);
  ImGui::Text("LiDAR and reference poses   ·   %d scans   ·   %.1f s", drive.scans, drive.seconds);
  if (state.running) {
    const auto text = state.cancelled ? std::string("Stopping...")
                      : state.completed
                          ? std::to_string(state.completed) + " / " + std::to_string(drive.scans)
                          : "Checking files...";
    ImGui::ProgressBar(float(state.completed) / drive.scans, {320, 0}, text.c_str());
    ImGui::BeginDisabled(state.cancelled);
    if (ImGui::Button("Stop")) {
      state.cancelled = true;
      state.worker.Cancel();
    }
    ImGui::EndDisabled();
    ImGui::SameLine();
    if (ImGui::Button("Run in background"))
      ImGui::CloseCurrentPopup();
  } else {
    if (!state.error.empty()) {
      ImGui::PushTextWrapPos(ImGui::GetCursorPosX() + 370.f);
      ImGui::TextUnformatted(state.error.c_str());
      ImGui::PopTextWrapPos();
    }
    const bool partial = fs::is_directory(manifest.parent_path() / "scans", ec);
    if (!installed)
      ImGui::TextDisabled("%.2f GB   ·   Shared index and poses 18 MB", drive.gigabytes);
    ImGui::BeginDisabled(busy);
    if (PrimaryAction(installed ? "Open recording" : partial ? "Resume download" : "Download")) {
      if (installed) {
        selected = manifest;
        ImGui::CloseCurrentPopup();
      } else
        Start(datasets);
    }
    if (installed) {
      ImGui::SameLine();
      if (ImGui::Button("Verify files"))
        Start(datasets);
      ImGui::SetItemTooltip(
          "Check every scan against the official archive. Download missing or damaged scans.");
    }
    ImGui::EndDisabled();
    ImGui::SameLine();
    if (ImGui::Button("Close"))
      ImGui::CloseCurrentPopup();
  }
  ImGui::EndPopup();
  return selected;
}
} // namespace perception
