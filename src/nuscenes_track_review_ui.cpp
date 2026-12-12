#include "nuscenes_track_review_ui.hpp"
#include "session_review_bundle_ui.hpp"
#include "track_review.hpp"

#include <imgui.h>
#include <lidar_viewer/training_job.hpp>

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace perception {
namespace {
namespace fs = std::filesystem;
using Json = nlohmann::json;
constexpr const char* Title = "nuScenes tracking review";
enum class Job { None, Prepare, Compare };

struct TrackCase {
  TrackSwitchFocus focus;
  std::string label;
  bool id_changed{}, reacquired{};
};

struct Dialog {
  std::shared_ptr<const PreparedSession> session;
  std::size_t frame{}, tracks{};
  fs::path run, revision;
  std::vector<TrackCase> cases;
  Json baseline, comparison;
  Job task = Job::None;
  std::string error;
  bool show{}, ready{};
};

Dialog dialog;
lidar_viewer::TrainingJob worker;

fs::path Directory() { return dialog.run / "track-review"; }
fs::path Tracklets() { return Directory() / "tracklets.jsonl"; }
fs::path Revisions() { return Directory() / "reviews"; }
const std::string& Scene() { return dialog.session->frames.at(dialog.frame).scene; }

Json ReadJson(const fs::path& path)
{
  std::ifstream input(path);
  if (!input) throw std::runtime_error("Track review report is missing: " + path.filename().u8string());
  return Json::parse(input);
}

void ReturnToReport() { dialog.show = true; }

void LoadComparison()
{
  dialog.revision = LatestTrackReviewFile(Revisions());
  dialog.comparison = {};
  if (dialog.revision.empty()) return;
  const auto path = dialog.revision.parent_path() / "comparison.json";
  if (!fs::is_regular_file(path)) return;
  auto comparison = ReadJson(path);
  if (comparison.at("type") != "NuScenesTrackReviewComparison" || comparison.at("scene") != Scene() ||
      !fs::equivalent(dialog.revision, fs::u8path(comparison.at("revision").get<std::string>())) ||
      comparison.at("baseline") != dialog.baseline) {
    throw std::runtime_error("The comparison belongs to another run or revision.");
  }
  dialog.comparison = std::move(comparison);
}

void LoadReview()
{
  auto report = ReadJson(Directory() / "review.json");
  if (report.at("type") != "NuScenesTrackReview" || report.at("scene") != Scene() ||
      !fs::equivalent(dialog.session->manifest, fs::u8path(report.at("manifest").get<std::string>()))) {
    throw std::runtime_error("The tracks belong to another recording.");
  }
  std::unordered_map<std::string, std::size_t> frames;
  for (std::size_t index = 0; index < dialog.session->frames.size(); ++index) {
    const auto& frame = dialog.session->frames[index];
    if (frame.scene == Scene()) frames.emplace(frame.token, index);
  }
  std::vector<TrackCase> cases;
  const auto profile = report.at("profile").get<std::string>();
  for (const auto& row : report.at("cases")) {
    const auto previous = frames.at(row.at("previous_frame").get<std::string>());
    const auto current = frames.at(row.at("frame").get<std::string>());
    cases.push_back({{Scene(), profile, row.at("previous_id").get<std::string>(), row.at("id").get<std::string>(),
                      previous, current}, row.at("class").get<std::string>(), row.at("switch").get<bool>(),
                      row.at("reacquired").get<bool>()});
  }
  dialog.tracks = report.at("tracks").get<std::size_t>();
  dialog.baseline = std::move(report["baseline"]);
  dialog.cases = std::move(cases);
  dialog.ready = true;
  LoadComparison();
}

void Start(Job task)
{
#ifdef _WIN32
  const auto* configured = _wgetenv(L"VISION_STUDIO_PYTHON");
#else
  const auto* configured = std::getenv("VISION_STUDIO_PYTHON");
#endif
  const auto python = configured && *configured ? fs::path(configured) : fs::u8path(PERCEPTION_PYTHON);
  const auto script = fs::u8path(PERCEPTION_TOOLS) / "nuscenes_track_review.py";
  std::vector<std::string> command{python.u8string(), "-u", script.u8string(),
      dialog.session->manifest.parent_path().u8string(), "--run", dialog.run.u8string()};
  if (task == Job::Compare) command.insert(command.end(), {"--revision", dialog.revision.u8string()});
  worker.StartCommand(command, dialog.run / (task == Job::Prepare ? "track-review.log" : "track-comparison.log"));
  dialog.error.clear();
  dialog.task = task;
}

void Poll()
{
  if (dialog.task == Job::None) return;
  worker.Poll();
  if (worker.Running()) return;
  const auto completed = std::exchange(dialog.task, Job::None);
  if (worker.ExitCode().value_or(1) != 0) {
    dialog.error = worker.LogTail(1600);
    if (dialog.error.empty()) dialog.error = "The track review helper exited before publishing results.";
    return;
  }
  if (completed == Job::Prepare) LoadReview();
  else LoadComparison();
}

void MetricRow(const char* label, const char* key, bool percentage)
{
  ImGui::TableNextColumn();
  ImGui::TextUnformatted(label);
  for (const auto* result : {&dialog.baseline, dialog.comparison.is_null() ? nullptr : &dialog.comparison.at("revised")}) {
    ImGui::TableNextColumn();
    if (!result || result->at(key).is_null()) ImGui::TextUnformatted("–");
    else if (percentage) ImGui::Text("%.2f%%", result->at(key).get<double>() * 100.);
    else ImGui::Text("%zu", result->at(key).get<std::size_t>());
  }
}

void DrawMetrics()
{
  if (dialog.baseline.is_null()) return;
  if (ImGui::BeginTable("Track comparison", 3, ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingStretchProp)) {
    for (const auto* title : {"Metric", "Original", "Reviewed"}) ImGui::TableSetupColumn(title);
    ImGui::TableHeadersRow();
    MetricRow("IDF1", "idf1", true);
    MetricRow("ID switches", "id_switches", false);
    MetricRow("Misses", "fn", false);
    MetricRow("False positives", "fp", false);
    ImGui::EndTable();
  }
  if (!dialog.comparison.is_null()) {
    ImGui::TextDisabled("%zu changed frames  ·  %zu frames with decisions",
        dialog.comparison.at("edited_frames").get<std::size_t>(), dialog.comparison.at("reviewed_frames").get<std::size_t>());
  }
}

std::optional<TrackSwitchFocus> DrawCases()
{
  if (dialog.cases.empty()) return std::nullopt;
  ImGui::SeparatorText("ID changes and gaps");
  if (!ImGui::BeginTable("Tracking events", 4, ImGuiTableFlags_RowBg | ImGuiTableFlags_ScrollY |
      ImGuiTableFlags_SizingStretchProp, {0.f, 175.f})) return std::nullopt;
  for (const auto* title : {"Frames", "Class", "Track IDs", "Event"}) ImGui::TableSetupColumn(title);
  ImGui::TableSetupScrollFreeze(0, 1);
  ImGui::TableHeadersRow();
  std::optional<TrackSwitchFocus> selected;
  int index{};
  for (const auto& item : dialog.cases) {
    ImGui::PushID(index++);
    ImGui::TableNextColumn();
    const auto& focus = item.focus;
    const auto label = std::to_string(focus.previous_frame + 1) + " → " + std::to_string(focus.current_frame + 1);
    if (ImGui::Selectable(label.c_str(), false, ImGuiSelectableFlags_SpanAllColumns)) {
      selected = focus;
    }
    ImGui::TableNextColumn();
    ImGui::TextUnformatted(item.label.c_str());
    ImGui::TableNextColumn();
    ImGui::Text("%s → %s", focus.previous_id.c_str(), focus.current_id.c_str());
    ImGui::TableNextColumn();
    ImGui::TextUnformatted(item.id_changed && item.reacquired ? "ID switch after gap" : item.id_changed ? "ID switch" : "Reacquired");
    ImGui::PopID();
  }
  ImGui::EndTable();
  return selected;
}
}

void OpenNuScenesTrackReview(std::shared_ptr<const PreparedSession> session, std::size_t frame, const fs::path& run)
{
  if (dialog.task != Job::None) return;
  dialog = {};
  dialog.session = std::move(session);
  dialog.frame = frame;
  dialog.run = run;
  dialog.show = true;
}

void DrawNuScenesTrackReview()
{
  if (!dialog.session) return;
  try {
    if (std::exchange(dialog.show, false)) {
      ImGui::OpenPopup(Title);
      if (!dialog.ready && dialog.task == Job::None) Start(Job::Prepare);
      else if (dialog.ready) LoadComparison();
    }
    Poll();
  } catch (const std::exception& error) {
    dialog.error = error.what();
  }
  const auto* viewport = ImGui::GetMainViewport();
  ImGui::SetNextWindowSize({std::min(690.f, viewport->Size.x - 24.f), 0.f}, ImGuiCond_Appearing);
  if (!ImGui::BeginPopupModal(Title, nullptr, ImGuiWindowFlags_AlwaysAutoResize)) return;
  ImGui::TextUnformatted(Scene().c_str());
  const bool busy = dialog.task != Job::None || TrackReviewBusy();
  try {
    if (dialog.task != Job::None) ImGui::TextDisabled("%s", dialog.task == Job::Prepare ?
        "Opening full-rate tracking results…" : "Scoring the saved track revision…");
    if (dialog.ready) {
      ImGui::TextDisabled("%zu tracks on camera keyframes", dialog.tracks);
      ImGui::BeginDisabled(busy);
      const bool open = ImGui::Button("Open tracks");
      bool compare = false;
      bool export_tracks = false;
      if (!dialog.revision.empty()) {
        if (!dialog.baseline.is_null()) {
          ImGui::SameLine();
          compare = ImGui::Button("Compare saved revision");
        }
        ImGui::SameLine();
        export_tracks = ImGui::Button("Export approved track boxes…");
      }
      ImGui::EndDisabled();
      DrawMetrics();
      ImGui::BeginDisabled(busy);
      const auto focus = DrawCases();
      ImGui::EndDisabled();
      if (open || focus || export_tracks) {
        if (open) OpenRunTrackReview(dialog.session, Tracklets(), Revisions(), dialog.frame, ReturnToReport);
        else if (focus) OpenTrackSwitchReview(dialog.session, Tracklets(), Revisions(), *focus, ReturnToReport);
        else OpenReviewedSceneExport(dialog.session, dialog.run / "labels", Scene(), dialog.revision);
        ImGui::CloseCurrentPopup();
      } else if (compare) {
        Start(Job::Compare);
      }
    }
  } catch (const std::exception& error) {
    dialog.error = error.what();
  }
  if (!dialog.error.empty()) ImGui::TextWrapped("%s", dialog.error.c_str());
  ImGui::BeginDisabled(busy);
  if (ImGui::Button("Close")) {
    dialog = {};
    ImGui::CloseCurrentPopup();
  }
  ImGui::EndDisabled();
  ImGui::EndPopup();
}
}
