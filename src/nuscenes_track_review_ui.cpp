#include "nuscenes_track_review_ui.hpp"
#include "session_labels.hpp"
#include "session_review_bundle_ui.hpp"
#include "static_map_ui.hpp"
#include "track_review.hpp"
#include "perception/workspace.hpp"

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
enum class Job { None, Prepare, Compare, Coverage };

struct TrackCase {
  TrackSwitchFocus focus;
  std::string label;
  bool id_changed{}, reacquired{};
};

struct CoverageCounts {
  std::string label;
  std::size_t observed, predicted, missed;
};

struct CoverageCase {
  std::size_t frame, points;
  std::string category, image_visibility, tracker_id;
};

struct TrackCoverage {
  std::vector<CoverageCounts> lidar, images;
  std::vector<CoverageCase> misses, predictions;
  std::size_t zero_returns{};
};

struct Dialog {
  std::shared_ptr<const PreparedSession> session;
  std::size_t frame{}, tracks{};
  fs::path run, revision;
  std::vector<TrackCase> cases;
  Json baseline, comparison;
  std::optional<TrackCoverage> coverage;
  Job task = Job::None;
  std::string error;
  ImVec2 viewport_size{};
  bool show{}, ready{}, center_after_layout{}, open_coverage{}, coverage_view{}, images{}, predicted{};
};

Dialog dialog;
lidar_viewer::TrainingJob worker;

fs::path Directory() { return dialog.run / "track-review"; }
fs::path Tracklets() { return Directory() / "tracklets.jsonl"; }
fs::path Revisions() { return Directory() / "reviews"; }
fs::path CoveragePath() { return Revisions() / "coverage.json"; }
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

std::string VisibilityLabel(const std::string& evidence)
{
  if (evidence == "v0-40") return "0–40%";
  if (evidence == "v40-60") return "40–60%";
  if (evidence == "v60-80") return "60–80%";
  if (evidence == "v80-100") return "80–100%";
  return evidence;
}

void LoadCoverage()
{
  const auto report = ReadJson(CoveragePath());
  if (report.at("type") != "NuScenesTrackCoverage" || report.at("schema_version") != 1 ||
      report.at("scene") != Scene() ||
      !fs::equivalent(dialog.session->manifest, fs::u8path(report.at("manifest").get<std::string>()))) {
    throw std::runtime_error("The tracking coverage report belongs to another recording.");
  }
  TrackCoverage result;
  result.zero_returns = report.at("zero_return_unscored").get<std::size_t>();
  const auto read_counts = [&](const char* field, std::vector<CoverageCounts>& rows) {
    for (const auto& row : report.at(field))
      rows.push_back({VisibilityLabel(row.at("label").get<std::string>()), row.at("observed").get<std::size_t>(),
                      row.at("predicted_only").get<std::size_t>(), row.at("missed").get<std::size_t>()});
  };
  read_counts("lidar", result.lidar);
  read_counts("images", result.images);
  std::unordered_map<std::string, std::size_t> frames;
  for (std::size_t index = 0; index < dialog.session->frames.size(); ++index) {
    const auto& frame = dialog.session->frames[index];
    if (frame.scene == Scene()) frames.emplace(frame.token, index);
  }
  for (const auto& row : report.at("cases")) {
    const bool predicted = row.at("result") == "predicted_only";
    if (!predicted && row.at("result") != "missed") throw std::runtime_error("Unknown track coverage result.");
    auto& cases = predicted ? result.predictions : result.misses;
    cases.push_back({frames.at(row.at("frame").get<std::string>()), row.at("lidar_points").get<std::size_t>(),
                     row.at("class").get<std::string>(), VisibilityLabel(row.at("image_visibility").get<std::string>()),
                     predicted ? row.at("tracker_id").get<std::string>() : std::string{}});
  }
  dialog.coverage = std::move(result);
  dialog.coverage_view = true;
  dialog.center_after_layout = true;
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
  if (task == Job::Coverage) command.insert(command.end(), {"--coverage", CoveragePath().u8string()});
  const auto* log = task == Job::Prepare ? "track-review.log" : task == Job::Compare ? "track-comparison.log" : "track-coverage.log";
  worker.StartCommand(command, dialog.run / log);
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
  if (completed == Job::Prepare) {
    LoadReview();
    if (std::exchange(dialog.open_coverage, false) && !dialog.baseline.is_null()) Start(Job::Coverage);
  } else if (completed == Job::Coverage) LoadCoverage();
  else LoadComparison();
}

void MetricRow(const char* label, const char* key, bool percentage)
{
  ImGui::TableNextColumn();
  ImGui::TextUnformatted(label);
  for (const auto* result : {&dialog.baseline, dialog.comparison.is_null() ? nullptr : &dialog.comparison.at("revised")}) {
    ImGui::TableNextColumn();
    if (!result || result->at(key).is_null()) ImGui::TextUnformatted("-");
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
    const auto label = std::to_string(focus.previous_frame + 1) + " -> " + std::to_string(focus.current_frame + 1);
    if (ImGui::Selectable(label.c_str(), false, ImGuiSelectableFlags_SpanAllColumns)) {
      selected = focus;
    }
    ImGui::TableNextColumn();
    ImGui::TextUnformatted(item.label.c_str());
    ImGui::TableNextColumn();
    ImGui::Text("%s -> %s", focus.previous_id.c_str(), focus.current_id.c_str());
    ImGui::TableNextColumn();
    ImGui::TextUnformatted(item.id_changed && item.reacquired ? "ID switch after gap" : item.id_changed ? "ID switch" : "Reacquired");
    ImGui::PopID();
  }
  ImGui::EndTable();
  return selected;
}

std::optional<std::size_t> DrawCoverage()
{
  if (!dialog.coverage) return std::nullopt;
  auto& coverage = *dialog.coverage;
  if (ImGui::RadioButton("LiDAR returns", !dialog.images)) dialog.images = false;
  SameLineIfFits("Six-camera visibility");
  if (ImGui::RadioButton("Six-camera visibility", dialog.images)) dialog.images = true;
  if (ImGui::BeginTable("Coverage counts", 4, ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingStretchProp)) {
    for (const auto* title : {dialog.images ? "Visible" : "Returns", "Observed", "Predicted only", "Missed"})
      ImGui::TableSetupColumn(title);
    ImGui::TableHeadersRow();
    for (const auto& row : dialog.images ? coverage.images : coverage.lidar) {
      ImGui::TableNextColumn();
      ImGui::TextUnformatted(row.label.c_str());
      for (const auto count : {row.observed, row.predicted, row.missed}) {
        ImGui::TableNextColumn();
        ImGui::Text("%zu", count);
      }
    }
    ImGui::EndTable();
  }
  ImGui::TextDisabled("%zu annotated boxes with zero LiDAR returns excluded from scoring", coverage.zero_returns);
  const auto misses = "Missed (" + std::to_string(coverage.misses.size()) + ")";
  const auto predictions = "Predicted only (" + std::to_string(coverage.predictions.size()) + ")";
  if (ImGui::RadioButton(misses.c_str(), !dialog.predicted)) dialog.predicted = false;
  SameLineIfFits(predictions.c_str());
  if (ImGui::RadioButton(predictions.c_str(), dialog.predicted)) dialog.predicted = true;
  const auto& cases = dialog.predicted ? coverage.predictions : coverage.misses;
  if (cases.empty()) return std::nullopt;
  std::optional<std::size_t> selected;
  if (ImGui::BeginTable("Coverage cases", dialog.predicted ? 5 : 4,
      ImGuiTableFlags_RowBg | ImGuiTableFlags_ScrollY | ImGuiTableFlags_SizingStretchProp, {0.f, 160.f})) {
    for (const auto* title : {"Frame", "Class", "Returns", "Visible"}) ImGui::TableSetupColumn(title);
    if (dialog.predicted) ImGui::TableSetupColumn("Track");
    ImGui::TableSetupScrollFreeze(0, 1);
    ImGui::TableHeadersRow();
    ImGuiListClipper clipper;
    clipper.Begin(static_cast<int>(cases.size()));
    while (clipper.Step()) {
      for (int index = clipper.DisplayStart; index < clipper.DisplayEnd; ++index) {
        const auto& item = cases[static_cast<std::size_t>(index)];
        ImGui::PushID(index);
        ImGui::TableNextColumn();
        if (ImGui::Selectable(std::to_string(item.frame + 1).c_str(), false, ImGuiSelectableFlags_SpanAllColumns))
          selected = item.frame;
        ImGui::TableNextColumn();
        ImGui::TextUnformatted(item.category.c_str());
        ImGui::TableNextColumn();
        ImGui::Text("%zu", item.points);
        ImGui::TableNextColumn();
        ImGui::TextUnformatted(item.image_visibility.c_str());
        if (dialog.predicted) {
          ImGui::TableNextColumn();
          ImGui::TextUnformatted(item.tracker_id.c_str());
        }
        ImGui::PopID();
      }
    }
    ImGui::EndTable();
  }
  return selected;
}
}

void OpenNuScenesTrackReview(std::shared_ptr<const PreparedSession> session, std::size_t frame, const fs::path& run,
                             bool coverage)
{
  if (dialog.task != Job::None) return;
  dialog = {};
  dialog.session = std::move(session);
  dialog.frame = frame;
  dialog.run = run;
  dialog.show = true;
  dialog.open_coverage = coverage;
}

void DrawNuScenesTrackReview(const fs::path& static_runs)
{
  if (!dialog.session) return;
  const bool opening = std::exchange(dialog.show, false);
  const bool was_ready = dialog.ready;
  try {
    if (opening) {
      ImGui::OpenPopup(Title);
      if (!dialog.ready && dialog.task == Job::None) Start(Job::Prepare);
      else if (dialog.ready) LoadComparison();
    }
    Poll();
  } catch (const std::exception& error) {
    dialog.error = error.what();
  }
  if (!ImGui::IsPopupOpen(Title)) return;
  const auto* viewport = ImGui::GetMainViewport();
  const float available_width = std::max(1.f, viewport->WorkSize.x - 24.f);
  const float available_height = std::max(1.f, viewport->WorkSize.y - 24.f);
  const bool viewport_changed = dialog.viewport_size.x != viewport->WorkSize.x ||
                                dialog.viewport_size.y != viewport->WorkSize.y;
  dialog.viewport_size = viewport->WorkSize;
  // Auto-size uses the previous frame's content size, so center again after drawing the loaded results.
  const bool center = std::exchange(dialog.center_after_layout, false) || opening || viewport_changed;
  if (!was_ready && dialog.ready) dialog.center_after_layout = true;
  if (center) ImGui::SetNextWindowPos(viewport->GetWorkCenter(), ImGuiCond_Always, {.5f, .5f});
  ImGui::SetNextWindowSizeConstraints({std::min(460.f, available_width), 0.f},
                                      {std::min(690.f, available_width), available_height});
  if (!ImGui::BeginPopupModal(Title, nullptr, ImGuiWindowFlags_AlwaysAutoResize)) return;
  ImGui::TextUnformatted(Scene().c_str());
  const bool busy = dialog.task != Job::None || TrackReviewBusy();
  try {
    if (dialog.task != Job::None) ImGui::TextDisabled("%s", dialog.task == Job::Prepare ?
        "Opening full-rate tracking results..." : dialog.task == Job::Coverage ?
        "Checking coverage against nuScenes annotations…" : "Scoring the saved track revision...");
    if (dialog.ready) {
      ImGui::TextDisabled("%zu tracks on camera keyframes", dialog.tracks);
      if (!dialog.baseline.is_null()) {
        const bool old_view = dialog.coverage_view;
        if (ImGui::RadioButton("Tracking", !dialog.coverage_view)) dialog.coverage_view = false;
        ImGui::SameLine();
        if (ImGui::RadioButton("Coverage", dialog.coverage_view)) dialog.coverage_view = true;
        if (old_view != dialog.coverage_view) dialog.center_after_layout = true;
        ImGui::Spacing();
      }
    }
    if (dialog.ready && dialog.coverage_view) {
      ImGui::BeginDisabled(busy);
      const bool audit = !dialog.coverage && PrimaryAction("Evaluate tracking coverage");
      const auto frame = DrawCoverage();
      ImGui::EndDisabled();
      if (audit) Start(Job::Coverage);
      if (frame) {
        OpenLabelReview(dialog.session, *frame, dialog.run / "labels", LocalSessionLabels(*dialog.session));
        ImGui::CloseCurrentPopup();
      }
    } else if (dialog.ready) {
      ImGui::BeginDisabled(busy);
      const bool open = PrimaryAction("Open tracks");
      SameLineIfFits("Static map and objects…");
      ImGui::BeginDisabled(static_runs.empty());
      const bool static_background = ImGui::Button("Static map and objects…");
      ImGui::EndDisabled();
      bool compare = false;
      bool export_tracks = false;
      if (!dialog.revision.empty()) {
        if (!dialog.baseline.is_null()) {
          compare = ImGui::Button("Compare saved revision");
          SameLineIfFits("Export approved track boxes...");
        }
        export_tracks = ImGui::Button("Export approved track boxes...");
      }
      ImGui::EndDisabled();
      DrawMetrics();
      ImGui::BeginDisabled(busy);
      const auto focus = DrawCases();
      ImGui::EndDisabled();
      if (open || focus || export_tracks || static_background) {
        if (open) OpenRunTrackReview(dialog.session, Tracklets(), Revisions(), dialog.frame, ReturnToReport);
        else if (focus) OpenTrackSwitchReview(dialog.session, Tracklets(), Revisions(), *focus, ReturnToReport);
        else if (export_tracks) OpenReviewedSceneExport(dialog.session, dialog.run / "labels", Scene(), dialog.revision);
        else OpenStaticMap(Scene(), dialog.revision.empty() ? Tracklets() : dialog.revision, "studio", static_runs);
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
