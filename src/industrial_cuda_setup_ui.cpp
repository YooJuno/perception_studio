#include "industrial_cuda_setup_ui.hpp"
#include "industrial_segmentation.hpp"
#include "perception/workspace.hpp"

#include <imgui.h>
#include <lidar_viewer/file_dialog.hpp>
#include <lidar_viewer/training_job.hpp>

#include <algorithm>
#include <cstdlib>

namespace perception::industrial {
namespace {
namespace fs = std::filesystem;
constexpr const char* title = "FoundationPose CUDA setup";

struct Setup {
  fs::path source, environment;
  std::string error;
  bool selecting_source{};
  lidar_viewer::FileDialog picker;
  lidar_viewer::TrainingJob check;

  void Choose(const char* label, bool repository)
  {
    const auto& folder = repository ? source : environment;
    if (ImGui::Button(label)) {
      selecting_source = repository;
      picker.OpenDirectory(folder.empty() ? fs::current_path() : folder);
    }
    if (!folder.empty()) {
      SameLineIfFits(folder.filename().u8string().c_str());
      ImGui::TextWrapped("%s", folder.filename().u8string().c_str());
      ImGui::SetItemTooltip("%s", folder.u8string().c_str());
    }
  }

  void Start()
  {
    const auto cache = IndustrialCache();
    if (cache.empty()) throw std::runtime_error("Choose a writable dataset cache first.");
    const auto* configured = std::getenv("VISION_STUDIO_PYTHON");
    const auto python = configured && *configured ? fs::u8path(configured) : fs::u8path(PERCEPTION_PYTHON);
    const auto script = fs::u8path(PERCEPTION_INDUSTRIAL_TOOLS) / "python/foundationpose_nvidia.py";
    fs::create_directories(cache / "foundationpose-nvidia");
    error.clear();
    check.StartCommand({python.u8string(), "-B", "-u", script.u8string(), "--cache", cache.u8string(),
                        "--repository", source.u8string(), "--environment", environment.u8string()},
                       cache / "foundationpose-nvidia/setup.log");
  }

  bool Poll()
  {
    if (auto picked = picker.Poll()) {
      error = picked->error;
      if (!picked->path.empty()) (selecting_source ? source : environment) = picked->path;
    }
    if (!check.Running()) return false;
    const bool canceled = check.Stopping();
    check.Poll();
    if (check.Running() || canceled) return false;
    if (check.ExitCode().value_or(1) == 0 && FoundationPoseInstalled()) return true;
    error = check.LogTail(1000);
    constexpr std::string_view prefix = "NVIDIA runtime is not ready: ";
    const auto marker = error.rfind(prefix);
    if (marker != std::string::npos) error.erase(0, marker + prefix.size());
    if (error.empty()) error = "The CUDA check stopped before saving the configuration.";
    return false;
  }
};
}

bool DrawCudaSetup(bool busy, bool configured)
{
#ifdef __APPLE__
  SameLineIfFits("CUDA requires an NVIDIA GPU");
  ImGui::TextDisabled("CUDA unavailable on macOS");
  return false;
#else
  static Setup setup;
  const char* action = configured ? "Change CUDA setup…" : "Set up CUDA…";
  SameLineIfFits(action);
  ImGui::BeginDisabled(busy);
  if (ImGui::Button(action)) {
    setup.error.clear();
    if (configured) {
      try {
        const auto record = ReadJson(IndustrialCache() / "foundationpose-nvidia/RUNTIME.json");
        setup.source = fs::u8path(record.at("repository").get<std::string>());
        setup.environment = fs::u8path(record.at("python").get<std::string>()).parent_path();
        if (setup.environment.filename() == "bin" || setup.environment.filename() == "Scripts")
          setup.environment = setup.environment.parent_path();
      } catch (const std::exception&) {
        setup.error = "Select both folders to replace the unreadable configuration.";
      }
    }
    ImGui::OpenPopup(title);
  }
  ImGui::EndDisabled();
  const auto size = ImGui::GetIO().DisplaySize;
  const float width = std::clamp(size.x - 48, 1.f, 520.f);
  ImGui::SetNextWindowSizeConstraints({width, 0}, {width, std::max(1.f, size.y - 48)});
  if (!ImGui::BeginPopupModal(title, nullptr, ImGuiWindowFlags_AlwaysAutoResize)) return false;

  bool ready = false;
  try { ready = setup.Poll(); }
  catch (const std::exception& e) { setup.error = e.what(); }
  if (ready) ImGui::CloseCurrentPopup();
  ImGui::TextWrapped("Use an existing NVIDIA installation with the original weights and compiled CUDA extensions.");
  ImGui::BeginDisabled(setup.check.Running() || setup.picker.Active());
  try {
    setup.Choose("FoundationPose folder…", true);
    ImGui::TextDisabled("NVlabs/FoundationPose · a1b694b · weights/");
    setup.Choose("Python environment…", false);
    ImGui::TextDisabled("Conda or venv folder containing Python");
  } catch (const std::exception& e) { setup.error = e.what(); }
  ImGui::EndDisabled();
  if (!setup.error.empty()) {
    ImGui::PushStyleColor(ImGuiCol_Text, ImVec4{1.f,.68f,.46f,1.f});
    ImGui::TextWrapped("%s", setup.error.c_str());
    ImGui::PopStyleColor();
  }
  if (setup.check.Running()) {
    ImGui::TextUnformatted("Checking weights, extensions and GPU…");
    if (!setup.check.Stopping() && ImGui::Button("Cancel check")) setup.check.Cancel();
  } else {
    ImGui::BeginDisabled(setup.picker.Active());
    ImGui::BeginDisabled(setup.source.empty() || setup.environment.empty());
    if (PrimaryAction("Check and save")) {
      try { setup.Start(); }
      catch (const std::exception& e) { setup.error = e.what(); }
    }
    ImGui::EndDisabled();
    SameLineIfFits("Close");
    if (ImGui::Button("Close")) ImGui::CloseCurrentPopup();
    ImGui::EndDisabled();
  }
  ImGui::EndPopup();
  return ready;
#endif
}
}
