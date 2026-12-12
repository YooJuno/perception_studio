#include "nuscenes_import_ui.hpp"

#include <imgui.h>
#include <lidar_viewer/training_job.hpp>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <set>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace perception {
namespace {
namespace fs = std::filesystem;
using Json = nlohmann::json;
constexpr const char* Releases[]{"v1.0-mini", "v1.0-trainval", "v1.0-test"};

struct Scene {
  std::string name, description;
  std::size_t frames;
  bool selected;
};

struct Release {
  std::string name;
  std::vector<Scene> scenes;
};

struct ImportDialog {
  fs::path dataset;
  std::vector<Release> releases;
  std::size_t release{};
  std::array<char, 128> filter{};
  std::string error, progress;
  double next_log_poll{};
  bool show{}, start{}, running{}, cancelled{};
};

struct ImportScratch {
  fs::path path;
  void Clean() {
    if (path.empty()) return;
    std::error_code status;
    fs::remove_all(path, status);
    path.clear();
  }
  ~ImportScratch() { Clean(); }
};

ImportDialog dialog;
// The worker stops before its staging directory is cleaned when the app exits.
ImportScratch scratch;
lidar_viewer::TrainingJob worker;
lidar_viewer::TrainingJob download_worker;
bool show_download{}, download_active{}, download_cancelled{};
std::string download_error, download_progress;
double download_poll{};

Json ReadCatalog(const fs::path& file)
{
  if (fs::file_size(file) > 8 * 1024 * 1024) throw std::runtime_error("nuScenes catalog is too large: " + file.u8string());
  std::ifstream input(file);
  if (!input) throw std::runtime_error("Cannot open " + file.u8string());
  return Json::parse(input);
}

fs::path Python()
{
#ifdef _WIN32
  const auto* configured = _wgetenv(L"VISION_STUDIO_PYTHON");
#else
  const auto* configured = std::getenv("VISION_STUDIO_PYTHON");
#endif
  return configured && *configured ? fs::path(configured) : fs::u8path(PERCEPTION_PYTHON);
}

void StartImport(const fs::path& cache)
{
  const auto& release = dialog.releases.at(dialog.release);
  const auto script = fs::u8path(PERCEPTION_TOOLS) / "nuscenes_import.py";
  if (!fs::is_regular_file(script)) throw std::runtime_error("The nuScenes import helper is missing from this build.");
  std::vector<std::string> command{Python().u8string(), "-u", script.u8string(), dialog.dataset.u8string(),
                                   "--version", release.name, "--cache", cache.u8string()};
  const auto selected = std::count_if(release.scenes.begin(), release.scenes.end(), [](const auto& scene){return scene.selected;});
  if (!selected) throw std::runtime_error("Select at least one scene to import.");
  if (static_cast<std::size_t>(selected) < release.scenes.size()) {
    for (const auto& scene : release.scenes) {
      if (!scene.selected) continue;
      command.push_back("--scene");
      command.push_back(scene.name);
    }
  }
  const auto stamp = std::chrono::system_clock::now().time_since_epoch().count();
  const auto logs = cache / ".jobs";
  fs::create_directories(logs);
  const auto job = logs / std::to_string(stamp);
  if (!fs::create_directory(job)) throw std::runtime_error("Cannot create a separate nuScenes job directory.");
  scratch.path = job / "staging";
  command.push_back("--scratch");
  command.push_back(scratch.path.u8string());
  worker.StartCommand(command, job / "import.log");
  dialog.running = true;
  dialog.cancelled = false;
  dialog.error.clear();
  dialog.progress.clear();
  dialog.next_log_poll = 0.;
}

std::string LastLine(std::string log)
{
  const auto end = log.find_last_not_of("\r\n");
  if (end == std::string::npos) return {};
  log.resize(end + 1);
  const auto previous = log.find_last_of('\n');
  return previous == std::string::npos ? log : log.substr(previous + 1);
}

std::optional<fs::path> FinishedImport(const fs::path& cache)
{
  worker.Poll();
  if (!dialog.running || worker.Running()) return std::nullopt;
  dialog.running = false;
  scratch.Clean();
  if (dialog.cancelled) return std::nullopt;
  if (worker.ExitCode().value_or(1) != 0) {
    dialog.error = LastLine(worker.LogTail(2000));
    if (dialog.error.empty()) dialog.error = "The nuScenes import helper exited without a result.";
    return std::nullopt;
  }
  const auto result = Json::parse(LastLine(worker.LogTail(65536)));
  const auto recording = fs::canonical(fs::u8path(result.at("recording").get<std::string>()));
  if (recording.parent_path() != fs::canonical(cache) || !fs::is_regular_file(recording / "frames.jsonl")) {
    throw std::runtime_error("The nuScenes import did not publish a prepared recording.");
  }
  return recording;
}

void DrawMiniDownload(const fs::path& cache)
{
  const auto target = cache.parent_path() / "nuscenes-mini";
  const auto raw = target / "raw";
  if (std::exchange(show_download, false)) ImGui::OpenPopup("nuScenes Mini download");
  if (!ImGui::BeginPopupModal("nuScenes Mini download", nullptr, ImGuiWindowFlags_AlwaysAutoResize)) return;
  if (download_active) {
    download_worker.Poll();
    if (!download_worker.Running()) {
      download_active = false;
      if (!download_cancelled && download_worker.ExitCode().value_or(1) == 0) {
        OpenNuScenesImport(raw, false, "v1.0-mini", {"scene-0103", "scene-0916"});
        ImGui::CloseCurrentPopup();
      } else if (!download_cancelled) {
        download_error = LastLine(download_worker.LogTail(2000));
      }
    }
  }
  ImGui::TextUnformatted("Official nuScenes Mini · 10 scenes · about 4 GB download");
  ImGui::TextWrapped("Stores the archive and extracted sensors in %s", target.u8string().c_str());
  try {
    if (!download_active) {
      if (ImGui::Button(fs::is_regular_file(raw / "download.json") ? "Choose installed scenes" : "Download and extract")) {
        if (fs::is_regular_file(raw / "download.json")) {
          OpenNuScenesImport(raw, false, "v1.0-mini", {"scene-0103", "scene-0916"});
          ImGui::CloseCurrentPopup();
        } else {
          fs::create_directories(target);
          download_error.clear();
          download_progress.clear();
          download_cancelled = false;
          download_worker.StartCommand({Python().u8string(), "-u",
            (fs::u8path(PERCEPTION_TOOLS) / "nuscenes_download.py").u8string(), "--cache", target.u8string()},
            target / "download.log");
          download_active = true;
        }
      }
      ImGui::SameLine();
      if (ImGui::Button("Close")) ImGui::CloseCurrentPopup();
    } else {
      if (download_poll <= ImGui::GetTime()) {
        download_progress = LastLine(download_worker.LogTail(1200));
        download_poll = ImGui::GetTime() + .3;
      }
      ImGui::TextWrapped("%s", download_progress.c_str());
      ImGui::BeginDisabled(download_cancelled);
      if (ImGui::Button(download_cancelled ? "Cancelling…" : "Cancel download")) {
        download_cancelled = true;
        download_worker.Cancel();
      }
      ImGui::EndDisabled();
    }
  } catch (const std::exception& error) {
    download_error = error.what();
  }
  if (!download_error.empty()) ImGui::TextWrapped("%s", download_error.c_str());
  ImGui::EndPopup();
}

void DrawSceneSelection(Release& release)
{
  const auto selected = std::count_if(release.scenes.begin(), release.scenes.end(), [](const auto& scene){return scene.selected;});
  ImGui::SetNextItemWidth(-1.f);
  ImGui::InputTextWithHint("##scene-filter", "Find a scene", dialog.filter.data(), dialog.filter.size());
  if (ImGui::SmallButton("Select all")) for (auto& scene : release.scenes) scene.selected = true;
  ImGui::SameLine();
  if (ImGui::SmallButton("Clear")) for (auto& scene : release.scenes) scene.selected = false;
  ImGui::SameLine();
  ImGui::TextDisabled("%zu of %zu selected", static_cast<std::size_t>(selected), release.scenes.size());
  ImGui::BeginChild("##scene-list", {0.f, 270.f}, ImGuiChildFlags_Borders);
  ImGuiTextFilter filter(dialog.filter.data());
  for (auto& scene : release.scenes) {
    if (filter.IsActive() && !filter.PassFilter((scene.name + " " + scene.description).c_str())) continue;
    ImGui::Checkbox(scene.name.c_str(), &scene.selected);
    ImGui::SameLine(150.f);
    ImGui::TextDisabled("%zu frames", scene.frames);
    if (!scene.description.empty()) {
      ImGui::SameLine(244.f);
      ImGui::TextUnformatted(scene.description.c_str());
      if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", scene.description.c_str());
    }
  }
  ImGui::EndChild();
}
}

void OpenNuScenesMiniDownload()
{
  if (!download_active) download_error.clear();
  show_download = true;
}

void OpenNuScenesImport(const fs::path& folder, bool start, const std::string& release_name,
                        const std::vector<std::string>& scene_names)
{
  if (dialog.running) return;
  dialog = {};
  dialog.show = true;
  try {
    auto path = fs::canonical(folder);
    const auto metadata_folder = std::find(Releases, Releases + std::size(Releases), path.filename().u8string());
    const bool is_metadata_folder = metadata_folder != Releases + std::size(Releases);
    dialog.dataset = is_metadata_folder ? path.parent_path() : std::move(path);
    for (const auto* name : Releases) {
      if ((is_metadata_folder && std::string_view(name) != *metadata_folder) ||
          (!release_name.empty() && release_name != name)) continue;
      const auto table = dialog.dataset / name / "scene.json";
      if (!fs::is_regular_file(table)) continue;
      const auto catalog = ReadCatalog(table);
      if (!catalog.is_array()) throw std::runtime_error("Expected a nuScenes scene catalog in " + table.u8string());
      Release release{name, {}};
      std::set<std::string> seen;
      for (const auto& entry : catalog) {
        auto scene = entry.at("name").get<std::string>();
        const auto frames = entry.at("nbr_samples").get<int>();
        if (scene.empty() || frames <= 0 || !seen.emplace(scene).second)
          throw std::runtime_error("Invalid or duplicate scene in " + table.u8string());
        const auto selected = scene_names.empty() ? (start || release.name == "v1.0-mini") :
                               std::find(scene_names.begin(), scene_names.end(), scene) != scene_names.end();
        release.scenes.push_back({std::move(scene), entry.value("description", ""), static_cast<std::size_t>(frames), selected});
      }
      if (!release.scenes.empty()) dialog.releases.push_back(std::move(release));
    }
    if (dialog.releases.empty()) throw std::runtime_error("Choose an extracted nuScenes folder containing a release catalog.");
    if (start && dialog.releases.size() != 1) throw std::runtime_error("Choose the nuScenes release with --release.");
    if (!scene_names.empty()) {
      for (const auto& name : scene_names) {
        const auto& scenes = dialog.releases.front().scenes;
        if (std::none_of(scenes.begin(), scenes.end(), [&](const auto& scene){return scene.name == name;}))
          throw std::runtime_error("Scene is not in the selected release: " + name);
      }
    }
    dialog.start = start;
  } catch (const std::exception& error) {
    dialog.error = error.what();
    if (start) throw;
  }
}

std::optional<fs::path> DrawNuScenesImport(const fs::path& cache, bool busy)
{
  DrawMiniDownload(cache);
  if (std::exchange(dialog.show, false)) ImGui::OpenPopup("Import nuScenes");
  ImGui::SetNextWindowSize({std::min(760.f, ImGui::GetMainViewport()->WorkSize.x - 28.f), 0.f}, ImGuiCond_Appearing);
  if (!ImGui::BeginPopupModal("Import nuScenes", nullptr, ImGuiWindowFlags_AlwaysAutoResize)) return std::nullopt;
  std::optional<fs::path> opened;
  try {
    opened = FinishedImport(cache);
    if (opened) ImGui::CloseCurrentPopup();
    if (!opened && !dialog.releases.empty()) {
      ImGui::TextWrapped("%s", dialog.dataset.u8string().c_str());
      ImGui::BeginDisabled(dialog.running);
      if (ImGui::BeginCombo("Release", dialog.releases[dialog.release].name.c_str())) {
        for (std::size_t i = 0; i < dialog.releases.size(); ++i) {
          if (ImGui::Selectable(dialog.releases[i].name.c_str(), i == dialog.release)) dialog.release = i;
        }
        ImGui::EndCombo();
      }
      auto& release = dialog.releases[dialog.release];
      DrawSceneSelection(release);
      if (release.name == "v1.0-test") ImGui::TextDisabled("Official annotations are unavailable for the test release.");
      const bool selection = std::any_of(release.scenes.begin(), release.scenes.end(), [](const auto& scene){return scene.selected;});
      ImGui::BeginDisabled(busy || !selection);
      const bool requested = ImGui::Button("Import selected scenes");
      ImGui::EndDisabled();
      ImGui::EndDisabled();
      if (requested || (dialog.start && !busy)) {
        dialog.start = false;
        StartImport(cache);
      }
      ImGui::SameLine();
    }
  } catch (const std::exception& error) {
    dialog.error = error.what();
  }
  if (!opened) {
    if (dialog.running) {
      ImGui::BeginDisabled(dialog.cancelled);
      if (ImGui::Button("Cancel import")) {
        dialog.cancelled = true;
        worker.Cancel();
      }
      ImGui::EndDisabled();
      if (dialog.next_log_poll <= ImGui::GetTime()) {
        dialog.progress = LastLine(worker.LogTail(1200));
        dialog.next_log_poll = ImGui::GetTime() + .2;
      }
      ImGui::TextDisabled("%s", dialog.cancelled ? "Cancelling…" : dialog.progress.empty() ?
                          "Preparing sensors and annotations…" : dialog.progress.c_str());
    } else if (ImGui::Button("Close")) {
      ImGui::CloseCurrentPopup();
    }
    if (!dialog.error.empty()) ImGui::TextWrapped("%s", dialog.error.c_str());
  }
  ImGui::EndPopup();
  return opened;
}

std::optional<fs::path> DrawImportedNuScenes(const fs::path& cache)
{
  std::vector<fs::path> recordings;
  std::error_code status;
  for (fs::directory_iterator it(cache, status), end; !status && it != end; it.increment(status)) {
    const auto& directory = it->path();
    std::error_code entry_status;
    if (fs::is_regular_file(directory / "import.json", entry_status) &&
        fs::is_regular_file(directory / "frames.jsonl", entry_status)) recordings.push_back(directory);
  }
  if (recordings.empty() || !ImGui::BeginMenu("Imported nuScenes")) return std::nullopt;
  std::sort(recordings.begin(), recordings.end());
  std::optional<fs::path> selected;
  for (const auto& directory : recordings) {
    try {
      const auto manifest = ReadCatalog(directory / "import.json");
      if (manifest.at("type") != "NuScenesImport") continue;
      const auto& source = manifest.at("source");
      const auto& scenes = source.at("scenes");
      const auto group = scenes.empty() ? std::string("All scenes") : scenes.size() == 1 ?
                         scenes.at(0).get<std::string>() : std::to_string(scenes.size()) + " scenes";
      const auto name = source.at("release").get<std::string>() + " · " + group + " · " +
                        std::to_string(manifest.at("frames").get<std::size_t>()) + " frames";
      const auto folder = source.at("dataset").get<std::string>();
      ImGui::PushID(directory.u8string().c_str());
      if (ImGui::MenuItem(name.c_str())) selected = directory;
      if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", folder.c_str());
      ImGui::PopID();
    } catch (const std::exception&) {
      // An incomplete import can be retried from its original dataset folder.
    }
  }
  ImGui::EndMenu();
  return selected;
}
}
