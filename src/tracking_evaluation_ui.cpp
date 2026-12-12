#include "tracking_evaluation.hpp"
#include "track_review.hpp"
#include "static_map_ui.hpp"
#include "perception/workspace.hpp"

#include <imgui.h>
#include <lidar_viewer/file_dialog.hpp>
#include <lidar_viewer/platform.hpp>
#include <lidar_viewer/training_job.hpp>

#include <algorithm>
#include <utility>

namespace perception {
namespace {
namespace fs = std::filesystem;
constexpr auto kTitle = "Tracking evaluation";
lidar_viewer::TrainingJob job;
lidar_viewer::FileDialog picker;
std::optional<TrackingEvaluation> report;
std::optional<TrackingEvaluation> comparison;
std::optional<TrackingSwitch> pending_review;
std::size_t selected{};
std::string scene, error;
fs::path report_path, job_output, data;
enum class Job { Evaluate, ExportTracklets, ScoreRevision } task{};
bool show{}, show_comparison{};

const char* ProfileName(const std::string& profile)
{
  if (profile == "studio") return "Studio";
  if (profile == "early") return "Earlier confirmation";
  if (profile == "long-gap") return "Longer prediction";
  return profile.c_str();
}

void LoadComparison(const fs::path& path, const PreparedSession& session)
{
  auto scored = ReadTrackingEvaluation(path, session, scene);
  if (scored.revision.empty() || scored.baseline.empty() || !fs::equivalent(scored.baseline, report_path) ||
      scored.metrics.size() != report->metrics.size()) {
    throw std::runtime_error("The revision metrics belong to a different tracking evaluation");
  }
  for (const auto& row : report->metrics) {
    if (std::none_of(scored.metrics.begin(), scored.metrics.end(), [&](const auto& revised) {
          return row.profile == revised.profile && row.category == revised.category;
        })) {
      throw std::runtime_error("The revision is missing an evaluated profile or class");
    }
  }
  comparison = std::move(scored);
  show_comparison = true;
  error.clear();
}

void Load(const fs::path& path, const PreparedSession& session)
{
  auto opened = ReadTrackingEvaluation(path, session, scene);
  if (!opened.revision.empty()) {
    report = ReadTrackingEvaluation(opened.baseline, session, scene);
    report_path = std::move(opened.baseline);
    selected = 0;
    LoadComparison(path, session);
  } else {
    report = std::move(opened);
    report_path = path;
    comparison.reset();
    show_comparison = false;
    selected = 0;
    error.clear();
  }
}

fs::path ReviewTracklets()
{
  return report_path.parent_path() / "review-tracklets.jsonl";
}

fs::path TrackRevisions()
{
  return report_path.parent_path() / "review-revisions";
}

void ReviewSwitch(const std::shared_ptr<const PreparedSession>& session, const TrackingSwitch& row)
{
  const auto tracklets = ReviewTracklets();
  if (!fs::is_regular_file(tracklets)) {
    StartTrackingReviewExport(job, *session, scene, report_path, tracklets);
    task = Job::ExportTracklets;
    pending_review = row;
    return;
  }
  OpenTrackSwitchReview(session, tracklets, TrackRevisions(),
    {scene, row.profile, row.previous_id, row.current_id, row.previous, row.current},
    [] { show = true; });
  ImGui::CloseCurrentPopup();
}

void Poll(const std::shared_ptr<const PreparedSession>& session)
{
  if (auto picked = picker.Poll()) {
    if (!picked->error.empty()) throw std::runtime_error(picked->error);
    if (!picked->path.empty()) Load(picked->path, *session);
  }
  if (!job.Running()) return;
  const bool stopped = job.Stopping();
  job.Poll();
  if (job.Running()) return;
  const auto review_event = std::exchange(pending_review, std::nullopt);
  if (stopped) return;
  if (job.ExitCode().value_or(1) != 0) {
    const auto log = job.LogTail(1600);
    throw std::runtime_error(log.empty() ? "Tracking evaluation failed" : log);
  }
  if (task == Job::ExportTracklets && review_event) {
    if (!fs::is_regular_file(ReviewTracklets())) throw std::runtime_error("Review tracklets were not generated");
    ReviewSwitch(session, *review_event);
  } else if (task == Job::ScoreRevision) {
    LoadComparison(job_output, *session);
  } else {
    Load(job_output, *session);
  }
}

void DrawMetrics(const TrackingEvaluation& result)
{
  ImGui::Text("%zu replayed scans · %zu annotated scans", result.replay_scans, result.labeled_scans);
  if (!ImGui::BeginTable("Tracking metrics", 7,
      ImGuiTableFlags_RowBg | ImGuiTableFlags_BordersInnerH | ImGuiTableFlags_SizingStretchProp)) return;
  ImGui::TableSetupColumn("Profile");
  ImGui::TableSetupColumn("Class");
  ImGui::TableSetupColumn("HOTA");
  ImGui::TableSetupColumn("IDF1");
  ImGui::TableSetupColumn("ID changes");
  ImGui::TableSetupColumn("Missed");
  ImGui::TableSetupColumn("False positives");
  ImGui::TableHeadersRow();
  for (std::size_t i = 0; i < result.metrics.size(); ++i) {
    const auto& row = result.metrics[i];
    ImGui::PushID(static_cast<int>(i));
    ImGui::TableNextRow();
    ImGui::TableNextColumn();
    if (ImGui::Selectable(ProfileName(row.profile), selected == i, ImGuiSelectableFlags_SpanAllColumns)) selected = i;
    ImGui::TableNextColumn();
    ImGui::TextUnformatted(row.category.c_str());
    ImGui::TableNextColumn();
    ImGui::Text("%.1f%%", row.hota * 100);
    ImGui::TableNextColumn();
    ImGui::Text("%.1f%%", row.idf1 * 100);
    ImGui::TableNextColumn();
    ImGui::Text("%zu", row.switches);
    ImGui::TableNextColumn();
    ImGui::Text("%zu", row.missed);
    ImGui::TableNextColumn();
    ImGui::Text("%zu", row.false_positives);
    ImGui::PopID();
  }
  ImGui::EndTable();
}

void DrawComparison(const TrackingEvaluation& original, const TrackingEvaluation& revised)
{
  ImGui::TextUnformatted(("Revision " + revised.revision.parent_path().filename().u8string()).c_str());
  if (!ImGui::BeginTable("Revision metrics", 7,
      ImGuiTableFlags_RowBg | ImGuiTableFlags_BordersInnerH | ImGuiTableFlags_SizingStretchProp)) return;
  for (const auto* title : {"Profile", "Class", "HOTA", "IDF1", "ID changes", "Missed", "False positives"}) {
    ImGui::TableSetupColumn(title);
  }
  ImGui::TableHeadersRow();
  for (const auto& row : original.metrics) {
    const auto next = std::find_if(revised.metrics.begin(), revised.metrics.end(), [&](const auto& result) {
      return row.profile == result.profile && row.category == result.category;
    });
    ImGui::TableNextRow();
    ImGui::TableNextColumn();
    ImGui::TextUnformatted(ProfileName(row.profile));
    ImGui::TableNextColumn();
    ImGui::TextUnformatted(row.category.c_str());
    ImGui::TableNextColumn();
    ImGui::Text("%.2f → %.2f%%", row.hota * 100, next->hota * 100);
    ImGui::TableNextColumn();
    ImGui::Text("%.2f → %.2f%%", row.idf1 * 100, next->idf1 * 100);
    ImGui::TableNextColumn();
    ImGui::Text("%zu → %zu", row.switches, next->switches);
    ImGui::TableNextColumn();
    ImGui::Text("%zu → %zu", row.missed, next->missed);
    ImGui::TableNextColumn();
    ImGui::Text("%zu → %zu", row.false_positives, next->false_positives);
  }
  ImGui::EndTable();
}

bool DrawSwitches(const TrackingEvaluation& result, const std::shared_ptr<const PreparedSession>& session,
                  bool busy, void (*open_frame)(std::size_t, Workspace))
{
  const auto& filter = result.metrics.at(selected);
  if (!filter.switches) {
    ImGui::TextDisabled("No ID changes for %s · %s", ProfileName(filter.profile), filter.category.c_str());
    return false;
  }
  ImGui::Text("%s · %s ID changes", ProfileName(filter.profile), filter.category.c_str());
  const float review_width = ImGui::CalcTextSize("Review IDs").x + ImGui::GetStyle().FramePadding.x * 2.f;
  const float table_width = std::max(ImGui::GetContentRegionAvail().x, ImGui::GetFontSize() * 33.f);
  if (!ImGui::BeginTable("Tracking ID events", 5,
      ImGuiTableFlags_RowBg | ImGuiTableFlags_BordersInnerH | ImGuiTableFlags_ScrollY | ImGuiTableFlags_ScrollX |
      ImGuiTableFlags_SizingStretchProp, {0, 220}, table_width)) return false;
  ImGui::TableSetupColumn("Review", ImGuiTableColumnFlags_WidthFixed, review_width);
  ImGui::TableSetupColumn("Previous scan");
  ImGui::TableSetupColumn("Changed at scan");
  ImGui::TableSetupColumn("Track ID");
  ImGui::TableSetupColumn("3D IoU");
  ImGui::TableSetupScrollFreeze(1, 1);
  ImGui::TableHeadersRow();
  bool opened{};
  for (std::size_t i = 0; i < result.switches.size(); ++i) {
    const auto& row = result.switches[i];
    if (row.profile != filter.profile || row.category != filter.category) continue;
    ImGui::PushID(static_cast<int>(i));
    ImGui::TableNextRow();
    ImGui::TableNextColumn();
    ImGui::BeginDisabled(busy || TrackReviewBusy() || job.Running());
    const bool review_ids = ImGui::Button("Review IDs");
    ImGui::EndDisabled();
    ImGui::BeginDisabled(busy);
    ImGui::TableNextColumn();
    const bool before = ImGui::Button((std::to_string(row.previous + 1) + "##previous").c_str());
    ImGui::TableNextColumn();
    const bool after = ImGui::Button((std::to_string(row.current + 1) + "##current").c_str());
    ImGui::EndDisabled();
    ImGui::TableNextColumn();
    ImGui::Text("%s → %s", row.previous_id.c_str(), row.current_id.c_str());
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Boreas object %s", row.reference_id.c_str());
    ImGui::TableNextColumn();
    ImGui::Text("%.2f", row.overlap);
    if (before || after || review_ids) {
      try {
        if (review_ids) {
          error.clear();
          ReviewSwitch(session, row);
        } else {
          open_frame(before ? row.previous : row.current, Workspace::Lidar);
          ImGui::CloseCurrentPopup();
          opened = true;
        }
      } catch (const std::exception& problem) {
        error = problem.what();
      }
    }
    ImGui::PopID();
  }
  ImGui::EndTable();
  return opened;
}

std::string ProgressText()
{
  if (task == Job::ExportTracklets) return "Preparing editable tracklets…";
  if (task == Job::ScoreRevision) return "Scoring the saved revision…";
  const auto log = job.LogTail(1024);
  const auto at = log.rfind("Processed ");
  if (at == std::string::npos) return "Preparing Boreas tracking evaluation…";
  return log.substr(at, log.find('\n', at) - at);
}
}

void OpenTrackingEvaluation(const SessionFrame& frame, fs::path location)
{
  scene = frame.scene;
  data = std::move(location);
  report.reset();
  comparison.reset();
  show_comparison = false;
  error.clear();
  show = true;
}

std::optional<Workspace> DrawTrackingEvaluation(const std::shared_ptr<const PreparedSession>& session, bool busy,
                                                 void (*open_frame)(std::size_t, Workspace))
{
  if (std::exchange(show, false)) ImGui::OpenPopup(kTitle);
  const auto viewport = ImGui::GetMainViewport()->WorkSize;
  const ImVec2 available(std::max(1.f, viewport.x - 24.f), std::max(1.f, viewport.y - 24.f));
  ImGui::SetNextWindowSize({std::min(850.f, available.x), std::min(550.f, available.y)},
                           ImGuiCond_Appearing);
  ImGui::SetNextWindowSizeConstraints({0.f, 0.f}, available);
  if (!ImGui::BeginPopupModal(kTitle)) return std::nullopt;
  bool opened{};
  try {
    if (session) Poll(session);
    if (report && session) {
      const auto latest = LatestTrackReviewFile(TrackRevisions());
      if (!latest.empty()) {
        ImGui::BeginDisabled(busy || job.Running());
        const bool score = PrimaryAction("Compare saved revision");
        SameLineIfFits("Static map…");
        const bool static_map = ImGui::Button("Static map…");
        ImGui::EndDisabled();
        if (score) {
          error.clear();
          const auto saved = latest.parent_path() / "evaluation" / "summary.json";
          if (fs::is_regular_file(saved)) LoadComparison(saved, *session);
          else {
            job_output = StartTrackingRevisionEvaluation(job, *session, scene, report_path, latest, data);
            task = Job::ScoreRevision;
          }
        }
        if (static_map) {
          OpenStaticMap(scene, latest, report->metrics.at(selected).profile, data.parent_path() / "static-scenes");
          ImGui::CloseCurrentPopup();
        }
        SameLineIfFits("Copy report path");
      }
      if (ImGui::Button("Copy report path")) ImGui::SetClipboardText(report_path.u8string().c_str());
      if (comparison) {
        const auto* toggle = show_comparison ? "Original results" : "Revision comparison";
        SameLineIfFits(toggle);
        if (ImGui::Button(toggle)) show_comparison = !show_comparison;
      }
      ImGui::Spacing();
      if (comparison && show_comparison) DrawComparison(*report, *comparison);
      else {
        DrawMetrics(*report);
        opened = DrawSwitches(*report, session, busy || job.Running(), open_frame);
      }
    } else if (session) {
      ImGui::TextUnformatted(scene.c_str());
      ImGui::BeginDisabled(busy || picker.Active() || job.Running());
      const bool run = PrimaryAction("Evaluate CenterPoint tiny");
      SameLineIfFits("Open report…");
      const bool open = ImGui::Button("Open report…");
      ImGui::EndDisabled();
      if (run) {
        error.clear();
        job_output = StartTrackingEvaluation(job, *session, scene, data, lidar_viewer::ExecutablePath());
        task = Job::Evaluate;
      }
      if (open) picker.OpenFile(fs::is_directory(data) ? data : session->manifest.parent_path());
    }
  } catch (const std::exception& problem) {
    error = problem.what();
  }
  if (job.Running()) {
    ImGui::TextDisabled("%s", job.Stopping() ? "Cancelling…" : ProgressText().c_str());
    ImGui::BeginDisabled(job.Stopping());
    if (ImGui::Button("Cancel")) job.Cancel();
    ImGui::EndDisabled();
  }
  if (!error.empty()) ImGui::TextWrapped("%s", error.c_str());
  ImGui::BeginDisabled(job.Running());
  if (ImGui::Button("Close")) {
    picker.Cancel();
    ImGui::CloseCurrentPopup();
  }
  ImGui::EndDisabled();
  ImGui::EndPopup();
  return opened ? std::optional<Workspace>(Workspace::Lidar) : std::nullopt;
}
}
