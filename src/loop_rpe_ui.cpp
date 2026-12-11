#include "loop_rpe_ui.hpp"

#include <imgui.h>

#include <chrono>
#include <future>
#include <optional>

namespace perception {
namespace {
std::future<LoopOptimizationResult> evaluating;
std::optional<LoopOptimizationResult> result;
std::string error;
}

LoopOptimizationResult EvaluateLoopRpe(const std::filesystem::path& graph)
{
  return RunLoopGraphTool("pose_graph_rpe.py", graph, graph / "relative-errors", "evaluation");
}

void ResetLoopRpe()
{
  result.reset();
  error.clear();
}

bool LoopRpeBusy() { return evaluating.valid(); }

void PollLoopRpe()
{
  if (!evaluating.valid() || evaluating.wait_for(std::chrono::seconds(0)) != std::future_status::ready) return;
  try {
    result = evaluating.get();
  } catch (const std::exception& problem) {
    error = problem.what();
  }
}

void DrawLoopRpe(const std::filesystem::path& graph, bool stale)
{
  if (!ImGui::TreeNode("Relative trajectory error")) return;
  ImGui::BeginDisabled(stale || LoopRpeBusy());
  if (ImGui::Button("Evaluate 5 m RPE")) {
    error.clear();
    try {
      evaluating = std::async(std::launch::async, EvaluateLoopRpe, graph);
    } catch (const std::exception& problem) {
      error = problem.what();
    }
  }
  ImGui::EndDisabled();
  if (LoopRpeBusy()) ImGui::TextDisabled("Evaluating reference scan pairs…");
  if (!error.empty()) ImGui::TextWrapped("%s", error.c_str());
  if (result) {
    const auto& rows = result->report.at("recordings");
    if (rows.empty()) ImGui::TextDisabled("No reference scan pairs span 5 m within an odometry segment.");
    else if (ImGui::BeginTable("RPE by recording", 4, ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingStretchProp)) {
      ImGui::TableSetupColumn("Scene");
      ImGui::TableSetupColumn("Translation RMSE");
      ImGui::TableSetupColumn("Rotation RMSE");
      ImGui::TableSetupColumn("Pairs");
      ImGui::TableHeadersRow();
      for (const auto& row : rows) {
        ImGui::TableNextRow();
        ImGui::TableNextColumn();
        ImGui::TextUnformatted(row.at("scene").get_ref<const std::string&>().c_str());
        ImGui::TableNextColumn();
        ImGui::Text("%.3f → %.3f m", row.at("initial_translation_m_rmse").get<double>(),
                    row.at("optimized_translation_m_rmse").get<double>());
        ImGui::TableNextColumn();
        ImGui::Text("%.2f → %.2f°", row.at("initial_rotation_deg_rmse").get<double>(),
                    row.at("optimized_rotation_deg_rmse").get<double>());
        ImGui::TableNextColumn();
        ImGui::Text("%zu", row.at("pair_count").get<std::size_t>());
      }
      ImGui::EndTable();
    }
    const auto path = (result->directory / "relative-errors.json").u8string();
    if (ImGui::SmallButton("Copy RPE report path")) ImGui::SetClipboardText(path.c_str());
  }
  ImGui::TreePop();
}
}
