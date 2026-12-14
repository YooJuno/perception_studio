#include "session_detection_ui.hpp"
#include "session_labels.hpp"
#include "nuscenes_track_review_ui.hpp"
#include "session_review_bundle_ui.hpp"
#include "perception/workspace.hpp"

#include <imgui.h>
#include <lidar_viewer/config.hpp>
#include <lidar_viewer/learned_detector.hpp>
#include <lidar_viewer/platform.hpp>
#include <lidar_viewer/training_job.hpp>
#include <openssl/sha.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <iomanip>
#include <set>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace perception {
namespace {
namespace fs = std::filesystem;
using nlohmann::json;
using lidar_viewer::DetectorModelInstallation;

struct Model { const char* id; const char* name; };
constexpr Model models[]{{"tiny", "CenterPoint tiny (fast)"}, {"short_range", "AWML ShortRange"},
  {"base", "CenterPoint base"}, {"transfusion", "TransFusion LiDAR"}, {"sigma", "CenterPoint Sigma"},
  {"short_range_v4", "Autoware ShortRange v4.1"}};

struct ReviewCase {
  std::size_t frame, missed, false_positives;
};

struct DetectionRun {
  fs::path directory;
  std::string model;
  double score;
  std::size_t scans, keyframes;
  bool sweeps;
  std::optional<double> precision, recall, idf1;
  bool scored;
  std::vector<ReviewCase> cases;
};

struct DetectionDialog {
  std::shared_ptr<const PreparedSession> session;
  std::size_t frame{}, model{};
  float score = .35f;
  bool show{}, sweeps{}, running{}, cancelled{}, all_scenes{};
  double next_log_poll{};
  fs::path job, python_root;
  std::map<std::string_view, DetectorModelInstallation> installations;
  std::optional<DetectionRun> result;
  std::string error, progress;
  json queue;
  ImVec2 viewport_size{};
};

DetectionDialog dialog;
lidar_viewer::TrainingJob worker;

const std::string& Scene() { return dialog.session->frames.at(dialog.frame).scene; }

bool Installed(std::size_t model)
{
  const auto found = dialog.installations.find(models[model].id);
  return found != dialog.installations.end() && found->second != DetectorModelInstallation::Missing;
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

std::optional<double> Metric(const json& row, const char* name)
{
  if (!row.contains(name) || row.at(name).is_null()) return std::nullopt;
  return row.at(name).get<double>();
}

std::optional<DetectionRun> ReadRun(const fs::path& directory)
{
  const auto path = directory / "summary.json";
  if (!fs::is_regular_file(path)) return std::nullopt;
  if (fs::file_size(path) > 1024 * 1024) throw std::runtime_error("Detection report is too large.");
  std::ifstream stream(path);
  const auto report = json::parse(stream);
  std::error_code error;
  if (report.at("type") != "NuScenesSceneDetection" || report.at("version") != 1 ||
      report.at("scene") != Scene() ||
      !fs::equivalent(fs::u8path(report.at("manifest").get<std::string>()), dialog.session->manifest, error)) {
    return std::nullopt;
  }
  const auto& metrics = report.at("metrics");
  DetectionRun run{directory, report.at("model").get<std::string>(), report.at("score").get<double>(),
    report.at("scans").get<std::size_t>(), report.at("labels").at("frames").get<std::size_t>(),
    report.at("sweeps").get<bool>(), {}, {}, {}, !metrics.is_null(), {}};
  if (run.scored) {
    const auto& overall = metrics.at("detection").at("overall");
    run.precision = Metric(overall, "precision");
    run.recall = Metric(overall, "recall");
    if (run.sweeps && metrics.at("tracking").contains("studio")) {
      run.idf1 = Metric(metrics.at("tracking").at("studio"), "idf1");
    }
  }
  std::unordered_map<std::string_view, std::size_t> frames;
  for (std::size_t index = 0; index < dialog.session->frames.size(); ++index) {
    const auto& frame = dialog.session->frames[index];
    if (frame.scene == Scene()) frames.emplace(frame.token, index);
  }
  if (run.keyframes != frames.size() || run.scans < run.keyframes ||
      !fs::is_regular_file(SessionLabelDirectory(dialog.session->frames.at(dialog.frame), directory / "labels") / "scene.json")) {
    throw std::runtime_error("Detection labels are incomplete for the selected scene.");
  }
  for (const auto& row : report.at("cases")) {
    const auto token = row.at("frame").get<std::string>();
    const auto found = frames.find(token);
    if (found == frames.end()) throw std::runtime_error("The detection report references a different frame.");
    run.cases.push_back({found->second, row.at("missed").get<std::size_t>(), row.at("false_positives").get<std::size_t>()});
  }
  return run;
}

void OpenSavedRun(const fs::path& directory)
{
  if (!fs::is_directory(directory)) return;
  std::vector<fs::path> runs;
  for (const auto& entry : fs::directory_iterator(directory)) {
    if (entry.is_directory()) runs.push_back(entry.path() / "result");
  }
  std::sort(runs.rbegin(), runs.rend());
  for (const auto& run : runs) {
    try {
      dialog.result = ReadRun(run);
      if (dialog.result) {
        dialog.error.clear();
        return;
      }
    } catch (const std::exception& error) {
      dialog.error = error.what();
    }
  }
}

fs::path QueueDirectory(const fs::path& cache)
{
  const auto name = fs::weakly_canonical(dialog.session->manifest).u8string();
  unsigned char digest[SHA256_DIGEST_LENGTH];
  SHA256(reinterpret_cast<const unsigned char*>(name.data()), name.size(), digest);
  std::ostringstream key;
  for (int i = 0; i < 12; ++i) key << std::hex << std::setw(2) << std::setfill('0') << static_cast<int>(digest[i]);
  return cache / "queues" / key.str();
}

void ReadQueue()
{
  const auto path = dialog.job / "queue.json";
  if (!fs::is_regular_file(path)) return;
  if (fs::file_size(path) > 8 * 1024 * 1024) throw std::runtime_error("The scene queue report is too large.");
  std::ifstream stream(path);
  auto report = json::parse(stream);
  if (report.at("type") != "SceneProcessingQueue" || report.at("schema_version") != 1 ||
      fs::weakly_canonical(fs::u8path(report.at("request").at("recording").get<std::string>())) !=
          fs::weakly_canonical(dialog.session->manifest.parent_path())) {
    throw std::runtime_error("The processing queue belongs to another recording.");
  }
  for (const auto& job : report.at("jobs")) {
    const auto status = job.at("status").get<std::string>();
    if (job.at("scene") == Scene() && job.at("stage") == "camera_labels" &&
        (status == "complete" || status == "cached") && job.contains("output")) {
      dialog.result = ReadRun(fs::u8path(job.at("output").get<std::string>()) / "result");
    }
  }
  dialog.queue = std::move(report);
}

void StartDetection(const fs::path& directory)
{
  dialog.job = QueueDirectory(directory);
  fs::create_directories(dialog.job);
  const auto script = fs::u8path(PERCEPTION_TOOLS) / "session_queue.py";
  const auto runner = lidar_viewer::ExecutablePath();
  if (!fs::is_regular_file(script) || runner.empty()) throw std::runtime_error("The detection helper is missing from this build.");
  std::vector<std::string> command{Python().u8string(), "-u", script.u8string(),
    dialog.session->manifest.parent_path().u8string(), "--model", models[dialog.model].id,
    "--score", std::to_string(dialog.score), "--queue", dialog.job.u8string(),
    "--runner", runner.u8string(), "--python-root", dialog.python_root.u8string(),
    "--detector-config", (lidar_viewer::UserConfigurationDirectory() / "detector.cfg").u8string()};
  std::set<std::string> scenes;
  if (dialog.all_scenes) {
    for (const auto& frame : dialog.session->frames) scenes.insert(frame.scene);
  } else scenes.insert(Scene());
  for (const auto& scene : scenes) command.insert(command.end(), {"--scene", scene});
  if (dialog.sweeps) command.emplace_back("--sweeps");
  worker.StartCommand(command, dialog.job / "run.log");
  dialog.result.reset();
  dialog.queue = {};
  dialog.running = true;
  dialog.cancelled = false;
  dialog.next_log_poll = 0.;
  dialog.error.clear();
  dialog.progress.clear();
}

void PollDetection()
{
  if (!dialog.running) {
    if (!dialog.job.empty() && dialog.next_log_poll <= ImGui::GetTime()) {
      ReadQueue();
      dialog.next_log_poll = ImGui::GetTime() + .5;
    }
    return;
  }
  worker.Poll();
  if (worker.Running()) {
    if (dialog.next_log_poll <= ImGui::GetTime()) {
      const auto log = worker.LogTail(1800);
      const auto end = log.find_last_not_of("\r\n");
      if (end != std::string::npos) {
        const auto newline = log.rfind('\n', end);
        const auto start = newline == std::string::npos ? 0 : newline + 1;
        dialog.progress = log.substr(start, end + 1 - start);
        if (dialog.progress.rfind("Running objects / ", 0) == 0) dialog.progress = "Loading the detector…";
      }
      dialog.next_log_poll = ImGui::GetTime() + .25;
      ReadQueue();
    }
    return;
  }
  dialog.running = false;
  ReadQueue();
  if (dialog.cancelled) {
    dialog.progress = "Stopped. Completed steps are saved; run again to resume.";
    return;
  }
  if (worker.ExitCode().value_or(1) != 0) {
    dialog.error = worker.LogTail(2200);
    if (dialog.error.empty()) dialog.error = "The detector exited before producing results.";
    return;
  }
  if (dialog.queue.is_null() || dialog.queue.value("status", "") != "complete")
    throw std::runtime_error("The scene queue did not finish every selected step.");
}

void DrawQueue()
{
  if (dialog.queue.is_null() || !dialog.queue.contains("jobs")) return;
  const auto& jobs = dialog.queue.at("jobs");
  std::size_t completed{}, reused{};
  for (const auto& job : jobs) {
    const auto status = job.at("status").get<std::string>();
    completed += status == "complete" || status == "cached";
    reused += status == "cached";
  }
  ImGui::Text("%zu / %zu steps complete  ·  %zu reused", completed, jobs.size(), reused);
  if (!ImGui::BeginTable("Scene processing steps", 3, ImGuiTableFlags_RowBg | ImGuiTableFlags_ScrollY |
      ImGuiTableFlags_SizingStretchProp, {0.f, std::min(170.f, ImGui::GetFrameHeightWithSpacing() * (jobs.size() + 1))})) return;
  ImGui::TableSetupColumn("Scene", ImGuiTableColumnFlags_WidthFixed, 95.f);
  ImGui::TableSetupColumn("Step", ImGuiTableColumnFlags_WidthStretch);
  ImGui::TableSetupColumn("State", ImGuiTableColumnFlags_WidthFixed, 85.f);
  ImGui::TableSetupScrollFreeze(0, 1);
  ImGui::TableHeadersRow();
  for (const auto& job : jobs) {
    ImGui::TableNextColumn();
    ImGui::TextUnformatted(job.at("scene").get_ref<const std::string&>().c_str());
    ImGui::TableNextColumn();
    ImGui::TextWrapped("%s", job.at("name").get_ref<const std::string&>().c_str());
    ImGui::TableNextColumn();
    const auto state = job.at("status").get<std::string>();
    ImGui::TextUnformatted(state == "cached" ? "Reused" : state == "complete" ? "Done" :
        state == "pending" ? "Waiting" : state == "running" ? (dialog.running ? "Running" : "Unfinished") :
        state == "cancelled" ? "Stopped" : state == "outdated" ? "Changed" : "Failed");
  }
  ImGui::EndTable();
}

void ReviewFrame(std::size_t frame, const DetectionRun& run)
{
  OpenLabelReview(dialog.session, frame, run.directory / "labels",
                  run.scored ? LocalSessionLabels(*dialog.session) : fs::path{});
  ImGui::CloseCurrentPopup();
}

void DrawRun(const DetectionRun& run)
{
  ImGui::SeparatorText("Saved scene result");
  const auto model = std::find_if(std::begin(models), std::end(models), [&](const auto& item) {
    return run.model == item.id;
  });
  ImGui::TextWrapped("%s · Score %.2f", model == std::end(models) ? run.model.c_str() : model->name, run.score);
  ImGui::TextWrapped("%zu %s processed · %zu camera keyframes", run.scans,
                     run.sweeps ? "LiDAR scans" : "LiDAR keyframes", run.keyframes);
  if (run.scored) {
    ImGui::TextDisabled("Local comparison with official annotations");
    if (run.precision) ImGui::Text("Precision %.1f%%", *run.precision * 100.);
    if (run.recall) {
      if (run.precision) SameLineIfFits("Recall 100.0%");
      ImGui::Text("Recall %.1f%%", *run.recall * 100.);
    }
    if (run.idf1) {
      if (run.precision || run.recall) SameLineIfFits("IDF1 100.0%");
      ImGui::Text("IDF1 %.1f%%", *run.idf1 * 100.);
    }
  } else ImGui::TextDisabled("Official annotations are unavailable for this release.");
  ImGui::Spacing();
  if (PrimaryAction("Review current frame")) ReviewFrame(dialog.frame, run);
  if (run.sweeps) {
    SameLineIfFits("Review tracks…");
    if (ImGui::Button("Review tracks…")) {
      OpenNuScenesTrackReview(dialog.session, dialog.frame, run.directory);
      ImGui::CloseCurrentPopup();
    }
  }
  if (ImGui::Button("Export reviewed frames…")) {
    OpenReviewedSceneExport(dialog.session, run.directory / "labels", Scene());
    ImGui::CloseCurrentPopup();
  }
  SameLineIfFits("Copy result folder");
  if (ImGui::Button("Copy result folder")) ImGui::SetClipboardText(run.directory.u8string().c_str());
  if (run.cases.empty()) return;
  ImGui::Spacing();
  if (ImGui::BeginTable("Frames with detection errors", 3,
                        ImGuiTableFlags_ScrollY | ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingStretchProp,
                        ImVec2(0.f, ImGui::GetFrameHeightWithSpacing() * 6.f))) {
    ImGui::TableSetupColumn("Review frame");
    ImGui::TableSetupColumn("Missed");
    ImGui::TableSetupColumn("False positives");
    ImGui::TableSetupScrollFreeze(0, 1);
    ImGui::TableHeadersRow();
    for (const auto& item : run.cases) {
      ImGui::TableNextRow();
      ImGui::TableSetColumnIndex(0);
      const auto label = "Frame " + std::to_string(item.frame + 1);
      if (ImGui::Selectable(label.c_str(), false, ImGuiSelectableFlags_SpanAllColumns)) ReviewFrame(item.frame, run);
      ImGui::TableSetColumnIndex(1);
      ImGui::Text("%zu", item.missed);
      ImGui::TableSetColumnIndex(2);
      ImGui::Text("%zu", item.false_positives);
    }
    ImGui::EndTable();
  }
}
}

bool CanDetectScene(const PreparedSession& session, std::size_t frame)
{
  const auto& selected = session.frames.at(frame);
  std::error_code error;
  return selected.dataset == "nuscenes" && selected.scene.size() == 10 && selected.scene.compare(0, 6, "scene-") == 0 &&
         selected.scene.find_first_not_of("0123456789", 6) == std::string::npos &&
         fs::is_regular_file(session.manifest.parent_path() / "import.json", error);
}

void OpenSceneDetection(std::shared_ptr<const PreparedSession> session, std::size_t frame)
{
  if (dialog.running) return;
  if (!CanDetectScene(*session, frame)) throw std::runtime_error("Open an imported nuScenes scene first.");
  dialog = {};
  dialog.session = std::move(session);
  dialog.frame = frame;
  dialog.show = true;
}

void DrawSceneDetection(const fs::path& cache)
{
  if (!dialog.session) return;
  const auto directory = cache / Scene();
  if (std::exchange(dialog.show, false)) {
    ImGui::OpenPopup("Scene processing");
    try {
      if (!cache.empty()) {
        dialog.job = QueueDirectory(cache);
        ReadQueue();
        if (!dialog.result) OpenSavedRun(directory);
      }
      dialog.python_root = lidar_viewer::ProjectResourcePath("python");
      dialog.installations = lidar_viewer::LearnedDetector::ModelInstallations(dialog.python_root);
      for (std::size_t index = 0; index < std::size(models); ++index) {
        if (Installed(index)) { dialog.model = index; break; }
      }
      if (!dialog.queue.is_null() && dialog.queue.contains("request")) {
        const auto& request = dialog.queue.at("request");
        const auto& settings = request.at("settings");
        for (std::size_t index = 0; index < std::size(models); ++index)
          if (settings.at("model") == models[index].id && Installed(index)) dialog.model = index;
        dialog.score = settings.at("score").get<float>();
        dialog.sweeps = settings.at("sweeps").get<bool>();
        dialog.all_scenes = request.at("scenes").size() > 1;
      } else dialog.sweeps = true;
    } catch (const std::exception& error) {
      dialog.error = error.what();
    }
  }
  const auto* viewport = ImGui::GetMainViewport();
  const float available_width = std::max(1.f, viewport->WorkSize.x - 24.f);
  const float available_height = std::max(1.f, viewport->WorkSize.y - 24.f);
  const bool resized = dialog.viewport_size.x != viewport->WorkSize.x || dialog.viewport_size.y != viewport->WorkSize.y;
  dialog.viewport_size = viewport->WorkSize;
  ImGui::SetNextWindowPos(viewport->GetCenter(), resized ? ImGuiCond_Always : ImGuiCond_Appearing, {.5f, .5f});
  ImGui::SetNextWindowSizeConstraints({std::min(495.f, available_width), 0.f},
                                      {std::min(570.f, available_width), available_height});
  if (!ImGui::BeginPopupModal("Scene processing", nullptr, ImGuiWindowFlags_AlwaysAutoResize)) return;
  const auto position = ImGui::GetWindowPos(), size = ImGui::GetWindowSize();
  const auto left = viewport->WorkPos.x + 12.f, top = viewport->WorkPos.y + 12.f;
  ImGui::SetWindowPos({std::clamp(position.x, left, std::max(left, left + available_width - size.x)),
                       std::clamp(position.y, top, std::max(top, top + available_height - size.y))});
  try {
    PollDetection();
    std::set<std::string> input_scenes;
    for (const auto& frame : dialog.session->frames) input_scenes.insert(frame.scene);
    ImGui::Text("nuScenes · %zu scenes · %zu keyframes", input_scenes.size(), dialog.session->frames.size());
    ImGui::TextDisabled("Current scene: %s", Scene().c_str());
    ImGui::BeginDisabled(dialog.running);
    const float label_width = ImGui::CalcTextSize("Minimum score").x + ImGui::GetStyle().ItemInnerSpacing.x;
    const float input_width = std::clamp(ImGui::GetContentRegionAvail().x - label_width, 1.f, 245.f);
    ImGui::SetNextItemWidth(input_width);
    if (ImGui::BeginCombo("Model", models[dialog.model].name)) {
      for (std::size_t index = 0; index < std::size(models); ++index) {
        const bool installed = Installed(index);
        const auto label = std::string(models[index].name) + (installed ? "" : " (not installed)");
        if (ImGui::Selectable(label.c_str(), index == dialog.model, installed ? 0 : ImGuiSelectableFlags_Disabled)) dialog.model = index;
      }
      ImGui::EndCombo();
    }
    if (!Installed(dialog.model)) ImGui::TextWrapped("Install a model from LiDAR's Objects panel to start detection.");
    ImGui::SetNextItemWidth(input_width);
    ImGui::SliderFloat("Minimum score", &dialog.score, .10f, 1.f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
    ImGui::Checkbox("Track at full LiDAR rate", &dialog.sweeps);
    ImGui::Checkbox("Process all scenes in this recording", &dialog.all_scenes);
    ImGui::EndDisabled();
    if (dialog.running) {
      ImGui::BeginDisabled(dialog.cancelled);
      if (ImGui::Button("Stop processing")) { dialog.cancelled = true; worker.Cancel(); }
      ImGui::EndDisabled();
      ImGui::TextWrapped("%s", dialog.cancelled ? "Cancelling…" : dialog.progress.empty() ?
                         "Checking scene inputs…" : dialog.progress.c_str());
    } else {
      ImGui::BeginDisabled(!Installed(dialog.model) || cache.empty());
      if (PrimaryAction("Update results")) {
        try { StartDetection(cache); }
        catch (const std::exception& error) { dialog.error = error.what(); }
      }
      ImGui::EndDisabled();
      SameLineIfFits("Close");
      if (ImGui::Button("Close")) ImGui::CloseCurrentPopup();
      if (dialog.cancelled) ImGui::TextDisabled("%s", dialog.progress.c_str());
    }
    DrawQueue();
    if (!dialog.running && dialog.result) DrawRun(*dialog.result);
  } catch (const std::exception& error) {
    dialog.error = error.what();
  }
  if (!dialog.error.empty()) ImGui::TextWrapped("%s", dialog.error.c_str());
  ImGui::EndPopup();
}
}
