#include "mapping_review_ui.hpp"
#include "av2_import_ui.hpp"
#include "occtrack360_odometry_map_ui.hpp"
#include "perception/workspace.hpp"

#include <imgui.h>
#include <lidar_viewer/file_dialog.hpp>
#include <lidar_viewer/training_job.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <iterator>
#include <stdexcept>
#include <utility>

namespace perception {
namespace {
namespace fs = std::filesystem;

lidar_viewer::TrainingJob job;
lidar_viewer::FileDialog picker;
std::optional<MappingReview> review;
std::vector<fs::path> trajectories;
fs::path report_path, runs;
std::string scene, error;
double distance_m = 5.;
std::size_t selected_method{},map_method{};
bool evaluator{}, pending_popup{},run_methods{true},show_map{};
constexpr std::array<const char*,4> methods{"ICP","GICP","NDT","KISS-ICP"};
std::array<bool,methods.size()> use_method{false,true,false,true};

void LoadReport(const fs::path& path, const PreparedSession& session)
{
  review = ReadMappingReview(path, session);
  report_path = path;
  selected_method = 0;
  const auto best = std::min_element(review->methods.begin(),review->methods.end(),[](const auto& a, const auto& b) {
    if (a.map.empty() != b.map.empty()) return !a.map.empty();
    return a.rmse_m < b.rmse_m;
  });
  map_method = static_cast<std::size_t>(std::distance(review->methods.begin(),best));
  show_map = false;
}

void Poll(const PreparedSession& session)
{
  if (auto selected = picker.Poll()) {
    if (!selected->error.empty()) throw std::runtime_error(selected->error);
    if (!selected->path.empty()) {
      const auto path = fs::canonical(selected->path);
      if (path.extension() != ".csv" || !fs::is_regular_file(path)) {
        throw std::runtime_error("Choose a trajectory CSV exported from Mapping");
      }
      if (std::find(trajectories.begin(), trajectories.end(), path) == trajectories.end()) {
        trajectories.push_back(path);
      }
      error.clear();
    }
  }
  if (!job.Running()) return;
  const bool stopping = job.Stopping();
  job.Poll();
  if (job.Running() || stopping) return;
  if (job.ExitCode().value_or(1) != 0) {
    const auto log = job.LogTail(1600);
    throw std::runtime_error(log.empty() ? "Odometry evaluation failed" : log);
  }
  LoadReport(report_path, session);
}

bool CanRunComparison(const PreparedSession& session)
{
  int poses = 0;
  for (const auto& frame : session.frames)
    if (frame.scene == scene && frame.timestamp_ns && frame.world_from_lidar && ++poses == 3) return true;
  return false;
}

void DrawSavedTrajectories(const PreparedSession& session)
{
  std::optional<std::size_t> remove;
  const auto file_height = std::min(6.f, static_cast<float>(trajectories.size())) * ImGui::GetFrameHeightWithSpacing();
  if (!trajectories.empty() &&
      ImGui::BeginTable("Trajectories", 2, ImGuiTableFlags_RowBg | ImGuiTableFlags_ScrollY, {525.f, file_height + 6.f})) {
    ImGui::TableSetupColumn("Trajectory");
    ImGui::TableSetupColumn("Remove", ImGuiTableColumnFlags_WidthFixed);
    for (std::size_t i = 0; i < trajectories.size(); ++i) {
      ImGui::PushID(static_cast<int>(i));
      ImGui::TableNextRow();
      ImGui::TableNextColumn();
      ImGui::AlignTextToFramePadding();
      ImGui::TextUnformatted(MappingTrajectoryName(trajectories[i]).c_str());
      if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", trajectories[i].u8string().c_str());
      ImGui::TableNextColumn();
      if (ImGui::SmallButton("Remove")) remove = i;
      ImGui::PopID();
    }
    ImGui::EndTable();
  }
  if (remove) trajectories.erase(trajectories.begin() + static_cast<std::ptrdiff_t>(*remove));
  if (ImGui::Button("Add trajectory…")) {
    const auto directory = trajectories.empty() ? session.manifest.parent_path() : trajectories.back().parent_path();
    picker.OpenFile(directory);
  }
}

void DrawInputs(const PreparedSession& session, bool busy)
{
  const auto* display = Argoverse2RecordingName(scene);
  ImGui::TextUnformatted(display ? display : scene.c_str());
  const bool can_run = CanRunComparison(session);
  if (!can_run) run_methods = false;
  ImGui::BeginDisabled(job.Running() || busy || picker.Active());
  if (can_run) {
    if (ImGui::RadioButton("Run odometry",run_methods)) run_methods = true;
    ImGui::SameLine();
    if (ImGui::RadioButton("Saved trajectories",!run_methods)) run_methods = false;
  }
  std::vector<std::string> chosen;
  if (run_methods) {
    for (std::size_t i = 0; i < methods.size(); ++i) {
      if (i) SameLineIfFits(methods[i]);
      ImGui::Checkbox(methods[i],&use_method[i]);
      if (use_method[i]) chosen.emplace_back(methods[i]);
    }
  } else DrawSavedTrajectories(session);
  ImGui::SetNextItemWidth(105.f);
  ImGui::InputDouble("RPE distance (m)", &distance_m, 0., 0., "%.2f");
  ImGui::BeginDisabled((run_methods ? chosen.empty() : trajectories.empty()) || !std::isfinite(distance_m) || distance_m <= 0.);
  const bool start = ImGui::Button(run_methods ? "Run comparison" : "Evaluate");
  ImGui::EndDisabled();
  ImGui::EndDisabled();
  if (start) {
    error.clear();
    report_path = run_methods ? StartMappingComparison(job,session,scene,distance_m,chosen,runs)
                              : StartMappingEvaluation(job, session, scene, distance_m, trajectories, runs);
  }
  if (job.Running()) {
    ImGui::SameLine();
    ImGui::BeginDisabled(job.Stopping());
    if (ImGui::Button("Cancel")) job.Cancel();
    ImGui::EndDisabled();
    auto progress = run_methods ? job.LogTail(300) : std::string{};
    if (const auto end = progress.find_last_not_of("\r\n"); end != std::string::npos) {
      progress.resize(end+1);
      const auto previous = progress.find_last_of("\r\n");
      if (previous != std::string::npos) progress.erase(0,previous+1);
    }
    ImGui::TextDisabled("%s",job.Stopping() ? "Cancelling…" :
                        progress.empty() ? "Comparing with recorded poses…" : progress.c_str());
  }
}

}

void DrawMappingMetrics(const MappingReview& report, const char* name,
                        const std::map<std::string, double>* mapping_seconds)
{
  ImGui::Text("%s  |  RMSE on %zu matched scans", name ? name : report.scene.c_str(), report.common_frames);
  if (report.rpe_pairs && report.rpe_distance_m) {
    if (*report.rpe_pairs) ImGui::TextDisabled("%zu reference pairs at %.2f m", *report.rpe_pairs, *report.rpe_distance_m);
    else ImGui::TextDisabled("No reference scan pair at %.2f m", *report.rpe_distance_m);
  }
  if (!ImGui::BeginTable("Odometry metrics", mapping_seconds ? 6 : 5,
      ImGuiTableFlags_RowBg | ImGuiTableFlags_BordersInnerH | ImGuiTableFlags_SizingStretchProp,
      {mapping_seconds ? 715.f : 625.f, 0})) return;
  ImGui::TableSetupColumn("Method");
  ImGui::TableSetupColumn("Accepted scans");
  ImGui::TableSetupColumn("Aligned APE (m)");
  ImGui::TableSetupColumn("Translation RPE (m)");
  ImGui::TableSetupColumn("Rotation RPE (°)");
  if (mapping_seconds) ImGui::TableSetupColumn("Map + export (s)");
  ImGui::TableHeadersRow();
  for (const auto& method : report.methods) {
    ImGui::TableNextRow();
    ImGui::TableNextColumn();
    ImGui::TextUnformatted(method.name.c_str());
    ImGui::TableNextColumn();
    if (method.accepted) ImGui::Text("%zu", *method.accepted);
    else ImGui::TextDisabled("—");
    ImGui::TableNextColumn();
    ImGui::Text("%.3f", method.rmse_m);
    ImGui::TableNextColumn();
    if (method.movement_rmse_m) ImGui::Text("%.3f", *method.movement_rmse_m);
    else ImGui::TextDisabled("—");
    ImGui::TableNextColumn();
    if (method.rotation_rmse_deg) ImGui::Text("%.3f", *method.rotation_rmse_deg);
    else ImGui::TextDisabled("—");
    if (mapping_seconds) {
      ImGui::TableNextColumn();
      const auto time = mapping_seconds->find(method.name);
      if (time == mapping_seconds->end()) ImGui::TextDisabled("—");
      else ImGui::Text("%.1f", time->second);
    }
  }
  ImGui::EndTable();
}

namespace {
std::optional<Workspace> DrawWorstFrames(const MappingReview& report, const PreparedSession& session, bool busy,
                                         void (*open_frame)(std::size_t, Workspace))
{
  ImGui::SetNextItemWidth(195.f);
  if (ImGui::BeginCombo("Largest position errors", report.methods.at(selected_method).name.c_str())) {
    for (std::size_t i = 0; i < report.methods.size(); ++i) {
      if (ImGui::Selectable(report.methods[i].name.c_str(), i == selected_method)) selected_method = i;
    }
    ImGui::EndCombo();
  }
  std::optional<Workspace> target;
  if (ImGui::BeginTable("Frames", 4, ImGuiTableFlags_RowBg | ImGuiTableFlags_BordersInnerH, {625, 0})) {
    ImGui::TableSetupColumn("Session frame");
    ImGui::TableSetupColumn("Position error");
    ImGui::TableSetupColumn("Overlap");
    ImGui::TableSetupColumn("Open");
    ImGui::TableHeadersRow();
    for (const auto& row : report.methods[selected_method].frames) {
      ImGui::PushID(static_cast<int>(row.index));
      ImGui::TableNextRow();
      ImGui::TableNextColumn();
      ImGui::Text("%zu", row.index + 1);
      ImGui::TableNextColumn();
      ImGui::Text("%.3f m", row.position_error_m);
      ImGui::TableNextColumn();
      if (row.overlap) ImGui::Text("%.1f%%", 100 * *row.overlap);
      else ImGui::TextDisabled("—");
      ImGui::TableNextColumn();
      ImGui::BeginDisabled(busy);
      const bool scan = ImGui::SmallButton("LiDAR");
      bool camera = false;
      if (!session.frames.at(row.index).cameras.empty()) {
        ImGui::SameLine();
        camera = ImGui::SmallButton("Camera");
      }
      ImGui::EndDisabled();
      if (scan || camera) {
        const auto workspace = scan ? Workspace::Lidar : Workspace::Vision;
        try {
          open_frame(row.index, workspace);
          target = workspace;
          ImGui::CloseCurrentPopup();
        } catch (const std::exception& problem) {
          error = problem.what();
        }
      }
      ImGui::PopID();
    }
    ImGui::EndTable();
  }
  return target;
}
}

void OpenMappingEvaluator(std::string selected_scene, fs::path directory)
{
  evaluator = true;
  pending_popup = true;
  scene = std::move(selected_scene);
  runs = std::move(directory);
  trajectories.clear();
  review.reset();
  error.clear();
  distance_m = 5.;
  run_methods = true;
  use_method = {false,true,false,true};
}

void OpenMappingReport(const fs::path& path, const PreparedSession& session)
{
  evaluator = false;
  pending_popup = true;
  review.reset();
  error.clear();
  LoadReport(path, session);
}

void ShowMappingReportError(std::string message)
{
  evaluator = false;
  pending_popup = true;
  review.reset();
  error = std::move(message);
}

std::optional<Workspace> DrawMappingReview(const std::shared_ptr<const PreparedSession>& session, bool busy,
                                           void (*open_frame)(std::size_t, Workspace))
{
  if (std::exchange(pending_popup, false)) ImGui::OpenPopup("Odometry evaluation");
  if (!ImGui::BeginPopupModal("Odometry evaluation", nullptr, ImGuiWindowFlags_AlwaysAutoResize)) return std::nullopt;
  std::optional<Workspace> target;
  try {
    if (session) Poll(*session);
    if (review && session) {
      DrawMappingMetrics(*review,Argoverse2RecordingName(review->scene),
                         review->mapping_seconds.empty() ? nullptr : &review->mapping_seconds);
      const auto& methods = review->methods;
      if (!methods.at(map_method).map.empty()) {
        ImGui::Checkbox("3D map",&show_map);
        if (show_map) {
          ImGui::SameLine();
          ImGui::SetNextItemWidth(130.f);
          if (ImGui::BeginCombo("##Odometry map method",methods.at(map_method).name.c_str())) {
            for (std::size_t i = 0; i < methods.size(); ++i)
              if (!methods[i].map.empty() && ImGui::Selectable(methods[i].name.c_str(),i == map_method)) map_method = i;
            ImGui::EndCombo();
          }
          const auto& method = methods.at(map_method);
          const auto track = report_path.parent_path() / ("estimate-"+method.name+".tum");
          DrawOccTrack360OdometryMap(method.map,track,ImGui::GetMainViewport()->WorkSize.y*.33f);
        }
      }
      if (!show_map) target = DrawWorstFrames(*review, *session, busy, open_frame);
      for (const auto& [method,failure] : review->failures)
        ImGui::TextWrapped("%s  %s",method.c_str(),failure.c_str());
      if (ImGui::SmallButton("Copy report path")) ImGui::SetClipboardText(report_path.u8string().c_str());
      if (evaluator) {
        ImGui::SameLine();
        if (ImGui::SmallButton("Edit inputs")) {
          review.reset();
          error.clear();
        }
      }
    } else if (evaluator && session) {
      DrawInputs(*session, busy);
    }
  } catch (const std::exception& problem) {
    error = problem.what();
  }
  if (!error.empty()) {
    ImGui::PushTextWrapPos(ImGui::GetCursorPosX() + 545.f);
    ImGui::TextUnformatted(error.c_str());
    ImGui::PopTextWrapPos();
  }
  ImGui::BeginDisabled(job.Running());
  if (ImGui::Button("Close")) {
    picker.Cancel();
    ImGui::CloseCurrentPopup();
  }
  ImGui::EndDisabled();
  ImGui::EndPopup();
  return target;
}
}
