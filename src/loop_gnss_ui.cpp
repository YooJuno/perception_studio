#include "loop_gnss_ui.hpp"

#include <imgui.h>
#include <lidar_viewer/file_dialog.hpp>

#include <chrono>
#include <cmath>
#include <future>
#include <stdexcept>

namespace perception {
namespace {
lidar_viewer::FileDialog picker;
std::future<LoopOptimizationResult> fusing;
std::filesystem::path selected;
std::string error;
float outage_seconds{};
float minimum_sigma = .75f;

void DrawErrorPair(const nlohmann::json& row, const char* initial, const char* fused)
{
  ImGui::Text("%.3f → %.3f m", row.at(initial).get<double>(), row.at(fused).get<double>());
}
}

LoopOptimizationResult FuseLoopGnss(const std::filesystem::path& graph, const std::filesystem::path& observations,
                                   double outage, double sigma)
{
  return RunLoopGraphTool("pose_graph_gnss.py", graph, graph / "gnss-fusion", "graph",
                          {"--positions", observations, "--outage-seconds", std::to_string(outage),
                           "--minimum-sigma", std::to_string(sigma)});
}

void ResetLoopGnss()
{
  if (picker.Active()) picker.Cancel();
  selected.clear();
  error.clear();
  outage_seconds = 0.f;
  minimum_sigma = .75f;
}

std::optional<LoopOptimizationResult> PollLoopGnss()
{
  try {
    if (auto file = picker.Poll()) {
      if (!file->error.empty()) throw std::runtime_error(file->error);
      if (!file->path.empty()) selected = std::move(file->path);
    }
    if (fusing.valid() && fusing.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
      auto result = fusing.get();
      if (!result.report.value("solver_success", false)) {
        throw std::runtime_error(result.report.at("solver_message").get<std::string>());
      }
      return result;
    }
  } catch (const std::exception& problem) {
    error = problem.what();
  }
  return std::nullopt;
}

bool LoopGnssBusy() { return picker.Active() || fusing.valid(); }

void DrawLoopGnss(const std::filesystem::path& graph, bool disabled)
{
  if (!ImGui::TreeNode("GNSS position fusion")) return;
  std::error_code status;
  auto path = selected;
  if (path.empty()) {
    auto nearby = graph.parent_path() / "gnss-receiver.json";
    if (std::filesystem::is_regular_file(nearby, status)) path = std::move(nearby);
  }
  ImGui::BeginDisabled(disabled || LoopGnssBusy());
  if (ImGui::Button("Choose observations…")) {
    try {
      error.clear();
      picker.OpenFile(path.empty() ? graph.parent_path() : path.parent_path());
    } catch (const std::exception& problem) {
      error = problem.what();
    }
  }
  if (!path.empty()) {
    ImGui::SameLine();
    ImGui::TextUnformatted(path.filename().u8string().c_str());
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", path.u8string().c_str());
  }
  ImGui::SetNextItemWidth(100.f);
  ImGui::InputFloat("Outage (s)", &outage_seconds, 1.f, 5.f, "%.1f");
  if (ImGui::IsItemHovered()) ImGui::SetTooltip("Model a centred gap in each recording. 0 keeps all fixes.");
  ImGui::SameLine();
  ImGui::SetNextItemWidth(100.f);
  ImGui::InputFloat("Min. sigma (m)", &minimum_sigma, .05f, .25f, "%.2f");
  ImGui::BeginDisabled(path.empty() || !std::isfinite(outage_seconds) || outage_seconds < 0.f ||
                       !std::isfinite(minimum_sigma) || minimum_sigma <= 0.f);
  if (ImGui::Button("Fuse GNSS positions")) {
    try {
      error.clear();
      fusing = std::async(std::launch::async, FuseLoopGnss, graph, path, outage_seconds, minimum_sigma);
    } catch (const std::exception& problem) {
      error = problem.what();
    }
  }
  ImGui::EndDisabled();
  ImGui::EndDisabled();
  if (fusing.valid()) ImGui::TextDisabled("Optimizing with GNSS observations…");
  if (!error.empty()) ImGui::TextWrapped("%s", error.c_str());
  ImGui::TreePop();
}

void DrawLoopGnssResult(const nlohmann::json& report)
{
  ImGui::Text("GNSS fixes: %zu used · %zu withheld · %zu unmatched", report.at("used").get<std::size_t>(),
              report.at("withheld").get<std::size_t>(), report.at("unmatched").get<std::size_t>());
  const auto& checks = report.at("fixed_reference_checks");
  if (checks.empty()) {
    ImGui::TextDisabled("No reference trajectory in the GNSS frame.");
    return;
  }
  if (!ImGui::BeginTable("GNSS reference comparison", 4, ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingStretchProp)) return;
  ImGui::TableSetupColumn("Scene");
  ImGui::TableSetupColumn("Absolute RMSE");
  ImGui::TableSetupColumn("Outage RMSE");
  ImGui::TableSetupColumn("Outage drift");
  ImGui::TableHeadersRow();
  for (const auto& row : checks) {
    ImGui::TableNextRow();
    ImGui::TableNextColumn();
    ImGui::TextUnformatted(row.at("scene").get_ref<const std::string&>().c_str());
    ImGui::TableNextColumn();
    DrawErrorPair(row, "initial_rmse_m", "fused_rmse_m");
    if (const auto outage = row.find("outage"); outage != row.end()) {
      ImGui::TableNextColumn();
      DrawErrorPair(*outage, "initial_rmse_m", "fused_rmse_m");
      if (outage->contains("initial_drift_m")) {
        ImGui::TableNextColumn();
        DrawErrorPair(*outage, "initial_drift_m", "fused_drift_m");
      }
    }
  }
  ImGui::EndTable();
}
}
