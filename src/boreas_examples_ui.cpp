#include "boreas_examples_ui.hpp"
#include "perception/runtime_paths.hpp"

#include <imgui.h>
#include <lidar_viewer/training_job.hpp>

#include <cstdlib>
#include <string>

namespace perception {
void DrawBoreasInstall(const std::filesystem::path& datasets)
{
  static lidar_viewer::TrainingJob install;
  static std::string install_error;
  if (datasets.empty()) return;
  install.Poll();
  const auto output = datasets / "prepared-boreas-revisit";
  std::error_code error;
  const bool ready = std::filesystem::is_regular_file(output / "reference/session-imu.json", error) &&
                     std::filesystem::is_regular_file(output / "revisit/session-imu.json", error);
  if (ready && !install.Running()) return;
  ImGui::BeginDisabled(install.Running());
  if (ImGui::MenuItem("Install Boreas revisit · LiDAR + IMU")) {
    install_error.clear();
    try {
      std::filesystem::create_directories(datasets);
      install.StartCommand({perception::PythonExecutable().u8string(), "-u",
                            (perception::ToolsDirectory() / "boreas_imu.py").u8string(),
                            output.u8string(), "--cache", (datasets / "boreas-multisession-raw").u8string(), "--install"},
                           datasets / "boreas-revisit-install.log");
    } catch (const std::exception& problem) {
      install_error = problem.what();
    }
  }
  ImGui::EndDisabled();
  if (install.Running()) {
    ImGui::TextDisabled("Downloading and preparing 525 LiDAR scans and IMU…");
  } else if (!install_error.empty()) {
    ImGui::TextWrapped("%s", install_error.c_str());
  } else if (install.ExitCode().value_or(0) != 0) {
    ImGui::TextWrapped("%s", install.LogTail(600).c_str());
  }
}
}
