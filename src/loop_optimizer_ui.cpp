#include "loop_optimizer_ui.hpp"
#include "loop_gnss_ui.hpp"
#include "loop_maps_ui.hpp"
#include "loop_rpe_ui.hpp"

#include <imgui.h>
#include <lidar_viewer/file_dialog.hpp>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <future>
#include <optional>
#include <stdexcept>
#include <vector>

namespace perception {
namespace {
using Json = nlohmann::json;
enum class Pick { Trajectory, Graph };
Pick picking = Pick::Trajectory;
std::vector<std::filesystem::path> trajectories;
lidar_viewer::FileDialog picker;
std::future<LoopOptimizationResult> running;
std::future<LoopOptimizationResult> reading;
std::filesystem::path reading_revision;
std::optional<LoopOptimizationResult> result;
std::future<LoopOptimizationResult> measuring;
std::optional<LoopOptimizationResult> impact;
std::filesystem::path solved_revision;
std::vector<std::filesystem::path> solved_trajectories;
std::string error;
bool update_after_solve{}, pending_map_update{};
}

LoopOptimizationResult OptimizeLoopTrajectories(const std::filesystem::path& review,
                                                const std::vector<std::filesystem::path>& estimates)
{
  std::vector<std::filesystem::path> args;
  for (const auto& estimate : estimates) args.insert(args.end(), {"--estimate", estimate});
  return RunLoopGraphTool("pose_graph.py", review, review.parent_path() / "optimizations", "graph", args);
}

LoopOptimizationResult AnalyzeLoopImpact(const std::filesystem::path& graph, int candidate)
{
  std::vector<std::filesystem::path> args;
  if (candidate > 0) args.insert(args.end(), {"--candidate", std::to_string(candidate)});
  return RunLoopGraphTool("pose_graph_impact.py", graph, graph / "diagnostics", "analysis", args);
}

namespace {
void Poll(const std::filesystem::path& saved_review, bool awaiting_export, std::size_t approved)
{
  try {
    if (auto selected = picker.Poll()) {
      if (!selected->error.empty()) throw std::runtime_error(selected->error);
      if (!selected->path.empty()) {
        if (picking == Pick::Graph) {
          reading_revision = saved_review;
          reading = std::async(std::launch::async, ReadStoredLoopGraph, selected->path, saved_review, approved);
        } else if (std::find(trajectories.begin(), trajectories.end(), selected->path) == trajectories.end()) {
          trajectories.push_back(std::move(selected->path));
        }
      }
    }
    if (running.valid() && running.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
      result = running.get();
      if (pending_map_update && !awaiting_export && solved_revision == saved_review &&
          result->report.value("solver_success", false)) {
        OpenLoopMapUpdate(result->directory, LoopMapVoxel(), false);
      }
      pending_map_update = false;
    }
    if (measuring.valid() && measuring.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
      impact = measuring.get();
    }
    if (reading.valid() && reading.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
      auto loaded = reading.get();
      std::vector<std::filesystem::path> inputs;
      for (const auto& entry : loaded.report.at("trajectory_inputs")) {
        inputs.push_back(std::filesystem::u8path(entry.at("trajectory").get<std::string>()));
      }
      ResetLoopMaps();
      ResetLoopRpe();
      ResetLoopGnss();
      impact.reset();
      result = std::move(loaded);
      solved_revision = std::move(reading_revision);
      solved_trajectories = inputs;
      trajectories = std::move(inputs);
    }
  } catch (const std::exception& problem) {
    error = problem.what();
  }
}

double MeanTranslation(const Json& edges)
{
  double total{};
  for (const auto& edge : edges) total += edge.at("translation_m").get<double>();
  return edges.empty() ? 0. : total / edges.size();
}

std::optional<int> DrawLoopImpact(const std::filesystem::path& graph, int selected, bool stale)
{
  if (!ImGui::TreeNode("Constraint impact")) return std::nullopt;
  const auto start = [&](int candidate) {
    error.clear();
    try {
      measuring = std::async(std::launch::async, AnalyzeLoopImpact, graph, candidate);
    } catch (const std::exception& problem) {
      error = problem.what();
    }
  };
  ImGui::BeginDisabled(stale || LoopOptimizerBusy());
  ImGui::BeginDisabled(selected <= 0);
  if (ImGui::Button("Check selected loop")) start(selected);
  ImGui::EndDisabled();
  ImGui::SameLine();
  if (ImGui::Button("Check all approved loops")) start(0);
  ImGui::EndDisabled();
  if (measuring.valid()) ImGui::TextDisabled("Re-solving with each selected constraint held out…");

  std::optional<int> inspect;
  if (impact && ImGui::BeginTable("Constraint effects", 4,
                                  ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingStretchProp)) {
    ImGui::TableSetupColumn("Candidate");
    ImGui::TableSetupColumn("Held-out residual");
    ImGui::TableSetupColumn("Max. pose shift");
    ImGui::TableSetupColumn("Reference APE change");
    ImGui::TableHeadersRow();
    for (const auto& row : impact->report.at("candidates")) {
      const auto candidate = row.at("candidate").get<int>();
      ImGui::TableNextRow();
      ImGui::TableNextColumn();
      const auto label = "#" + std::to_string(candidate);
      if (ImGui::Selectable(label.c_str(), candidate == selected)) inspect = candidate;
      if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("%s → %s", row.at("anchor_frame").get_ref<const std::string&>().c_str(),
                         row.at("query_frame").get_ref<const std::string&>().c_str());
      }
      ImGui::TableNextColumn();
      const auto status = row.at("status").get<std::string>();
      if (status == "disconnects_graph") {
        ImGui::TextUnformatted("Disconnects graph");
      } else if (status == "evaluated") {
        const auto& residual = row.at("held_out_residual");
        ImGui::Text("%.3f m / %.2f°", residual.at("translation_m").get<double>(),
                    residual.at("rotation_deg").get<double>());
        ImGui::TableNextColumn();
        ImGui::Text("%.3f m", row.at("max_pose_shift_m").get<double>());
        ImGui::TableNextColumn();
        const auto& checks = row.at("reference_position_checks");
        if (checks.empty()) ImGui::TextDisabled("Unavailable");
        for (const auto& check : checks) {
          const auto baseline = check.at("all_loops_ape_rmse_m").get<double>();
          const auto held_out = check.at("without_candidate_ape_rmse_m").get<double>();
          const bool shared = check.value("scope", "") == "shared_world";
          ImGui::Text(shared ? "%+.3f m combined" : "%+.3f m", held_out - baseline);
          if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("%s · %.3f m → %.3f m (%zu scans)",
                             check.at("scene").get_ref<const std::string&>().c_str(), baseline, held_out,
                             check.at("matched_scans").get<std::size_t>());
          }
        }
      } else {
        ImGui::TextUnformatted("Solver stopped early");
      }
    }
    ImGui::EndTable();
    const auto path = (impact->directory / "impact.json").u8string();
    if (ImGui::SmallButton("Copy impact report path")) ImGui::SetClipboardText(path.c_str());
  }
  ImGui::TreePop();
  return inspect;
}
}

void ResetLoopOptimizer()
{
  ResetLoopMaps();
  ResetLoopRpe();
  ResetLoopGnss();
  trajectories.clear();
  result.reset();
  impact.reset();
  solved_revision.clear();
  reading_revision.clear();
  solved_trajectories.clear();
  pending_map_update = false;
  error.clear();
  if (picker.Active()) picker.Cancel();
}

void UseSearchTrajectory(const std::filesystem::path& trajectory)
{
  std::error_code status;
  if (std::filesystem::is_regular_file(trajectory, status)) trajectories = {trajectory};
}

bool LoopOptimizerBusy()
{
  return picker.Active() || running.valid() || reading.valid() || measuring.valid() || LoopMapsBusy() || LoopRpeBusy() ||
    LoopGnssBusy();
}

std::optional<int> DrawLoopOptimizer(const std::filesystem::path& saved_review, bool awaiting_export,
                                     std::size_t approved, int selected_approved)
{
  Poll(saved_review, awaiting_export, approved);
  PollLoopRpe();
  if (auto fused = PollLoopGnss()) {
    ResetLoopMaps();
    ResetLoopRpe();
    impact.reset();
    result = std::move(fused);
  }
  if (!ImGui::CollapsingHeader("Pose graph")) {
    DrawLoopMapDialog();
    return std::nullopt;
  }
  ImGui::BeginDisabled(LoopOptimizerBusy());
  if (ImGui::Button("Add trajectory…")) {
    try {
      picking = Pick::Trajectory;
      picker.OpenFile(trajectories.empty() ? std::filesystem::current_path() : trajectories.back().parent_path());
    } catch (const std::exception& problem) {
      error = problem.what();
    }
  }
  ImGui::SameLine();
  ImGui::BeginDisabled(saved_review.empty() || awaiting_export || !approved);
  if (ImGui::Button("Open graph result…")) {
    try {
      error.clear();
      picking = Pick::Graph;
      picker.OpenFile(result ? result->directory : saved_review.parent_path());
    } catch (const std::exception& problem) {
      error = problem.what();
    }
  }
  ImGui::EndDisabled();
  std::optional<std::size_t> removed;
  for (std::size_t index = 0; index < trajectories.size(); ++index) {
    ImGui::PushID(static_cast<int>(index));
    ImGui::TextUnformatted(trajectories[index].filename().u8string().c_str());
    ImGui::SetItemTooltip("%s", trajectories[index].u8string().c_str());
    ImGui::SameLine();
    if (ImGui::SmallButton("Remove")) removed = index;
    ImGui::PopID();
  }
  if (removed) trajectories.erase(trajectories.begin() + static_cast<std::ptrdiff_t>(*removed));
  ImGui::BeginDisabled(trajectories.empty() || saved_review.empty() || awaiting_export || !approved);
  ImGui::Checkbox("Update 3D maps after optimization", &update_after_solve);
  if (ImGui::Button("Optimize poses")) {
    ResetLoopMaps();
    ResetLoopRpe();
    ResetLoopGnss();
    error.clear();
    result.reset();
    impact.reset();
    solved_revision = saved_review;
    solved_trajectories = trajectories;
    pending_map_update = update_after_solve;
    try {
      running = std::async(std::launch::async, OptimizeLoopTrajectories, saved_review, trajectories);
    } catch (const std::exception& problem) {
      error = problem.what();
    }
  }
  ImGui::EndDisabled();
  ImGui::EndDisabled();
  if (awaiting_export || saved_review.empty()) ImGui::TextDisabled("Export the loop approvals first.");
  if (running.valid()) ImGui::TextDisabled("Optimizing poses…");
  if (reading.valid()) ImGui::TextDisabled("Opening the saved pose graph…");
  std::optional<int> inspect;
  if (result) {
    const auto& report = result->report;
    const bool stale = awaiting_export || solved_revision != saved_review || solved_trajectories != trajectories;
    if (stale) ImGui::TextDisabled("Previous result · optimize again to use the current inputs.");
    ImGui::Text("%zu poses, %zu approved constraints", report.at("pose_count").get<std::size_t>(),
                report.at("approved_loops").get<std::size_t>());
    ImGui::Text("Mean loop translation residual %.3f m → %.3f m",
                MeanTranslation(report.at("initial_loop_errors")), MeanTranslation(report.at("optimized_loop_errors")));
    if (!report.contains("gnss")) {
      for (const auto& check : report.at("reference_position_checks")) {
        const double before = check.at("initialized_ape_rmse_m").get<double>();
        const double after = check.at("optimized_ape_rmse_m").get<double>();
        const bool shared = check.value("scope", "") == "shared_world";
        ImGui::TextColored(after > before ? ImVec4{1.f, .69f, .34f, 1.f} : ImVec4{.45f, .85f, .63f, 1.f},
                           "%s reference APE %.3f m → %.3f m (%zu scans)",
                           shared ? "Combined" : check.at("scene").get_ref<const std::string&>().c_str(), before, after,
                           check.at("matched_scans").get<std::size_t>());
      }
    }
    if (!report.value("solver_success", false)) {
      ImGui::TextWrapped("%s", report.value("solver_message", "The optimizer stopped early.").c_str());
    }
    ImGui::TextWrapped("%s", (result->directory / "optimized.csv").u8string().c_str());
    if (ImGui::SmallButton("Copy optimized trajectory path")) {
      ImGui::SetClipboardText((result->directory / "optimized.csv").u8string().c_str());
    }
    if (report.contains("gnss")) DrawLoopGnssResult(report.at("gnss"));
    else if (report.value("solver_success", false)) {
      inspect = DrawLoopImpact(result->directory, selected_approved, stale);
      DrawLoopGnss(result->directory, stale || LoopOptimizerBusy());
    }
    DrawLoopRpe(result->directory, stale);
    DrawLoopMapControls(result->directory, stale);
  }
  if (!error.empty()) ImGui::TextWrapped("%s", error.c_str());
  DrawLoopMapDialog();
  return inspect;
}
}
