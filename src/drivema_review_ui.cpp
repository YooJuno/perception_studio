#include "drivema_review_ui.hpp"

#include "fusion_report_job.hpp"

#include <imgui.h>
#include <lidar_viewer/file_dialog.hpp>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace perception {
namespace {
namespace fs = std::filesystem;
using nlohmann::json;
constexpr auto kTitle = "Driving action review · DriveMA";
FusionReportJob worker;
lidar_viewer::FileDialog picker;
json report;
fs::path prediction_file, waymo_root, checkpoint;
std::string error;
std::vector<std::size_t> order;
int selection{}, repeat{}, sort{}, inference_captures = 8;
enum class Pick { Report, Predictions, Waymo, Checkpoint };
Pick choosing = Pick::Report;
bool open{}, inferring{};

const json& Plan(const json& row)
{
  return row.at("prediction").is_null() ? row.at("baseline") : row.at("prediction");
}

void Rank()
{
  const auto& rows = report.at("rows");
  order.clear();
  for (std::size_t i = 0; i < rows.size(); ++i) order.push_back(i);
  std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
    if (sort == 2) return rows[a].at("sample_id") < rows[b].at("sample_id");
    if (sort == 0) return Plan(rows[a]).at("ade_5s_m") > Plan(rows[b]).at("ade_5s_m");
    const auto rank = [](const auto& row) {
      const auto& value = Plan(row).at("rfs");
      return value.is_null() ? std::numeric_limits<double>::infinity() : value.template get<double>();
    };
    return rank(rows[a]) < rank(rows[b]);
  });
  selection = 0;
}

void PrintValue(const json& value)
{
  if (value.is_number()) ImGui::Text("%.2f", value.get<double>());
  else ImGui::TextDisabled("–");
}

void DrawSummary()
{
  const auto& summary = report.at("summary");
  ImGui::TextDisabled("Waymo validation · %zu captures · 5 s horizon", report.at("rows").size());
  if (ImGui::BeginTable("DriveMA metrics", 5, ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingStretchProp)) {
    for (const auto* label : {"Trajectory", "Scored", "5 s ADE (m)", "5 s FDE (m)", "Rater score"}) ImGui::TableSetupColumn(label);
    ImGui::TableHeadersRow();
    for (const char* key : {"baseline", "paired_baseline", "prediction"}) {
      const auto& row = summary.at(key);
      const auto count = row.at("count").get<std::size_t>();
      if (key != std::string_view("baseline") && count == 0) continue;
      ImGui::TableNextColumn();
      ImGui::TextUnformatted(key == std::string_view("baseline") ? "Constant velocity" :
        key == std::string_view("paired_baseline") ? "Constant velocity · paired" :
        report.contains("inference") ? "DriveMA-2B · CUDA" : "Imported model");
      ImGui::TableNextColumn(); ImGui::Text("%zu / %zu", count, row.at("total").get<std::size_t>());
      for (const auto* metric : {"ade_5s_m", "fde_5s_m", "rfs"}) { ImGui::TableNextColumn(); PrintValue(row.at(metric)); }
    }
    ImGui::EndTable();
  }
  ImGui::TextDisabled("Recorded actions match the author's geometry rules in %zu of %zu captures",
    summary.at("recorded_action_matches").get<std::size_t>(), report.at("rows").size());
  if (!report.at("prediction_sha256").is_null()) {
    ImGui::TextDisabled("Imported action vs label %zu / %zu   |   Action vs trajectory %zu / %zu",
      summary.at("model_action_matches").get<std::size_t>(), report.at("rows").size(),
      summary.at("model_action_consistent").get<std::size_t>(), summary.at("model_action_checks").get<std::size_t>());
  }
}

void DrawTracks(const json& row)
{
  const ImVec2 corner = ImGui::GetCursorScreenPos();
  const ImVec2 size{ImGui::GetContentRegionAvail().x, 290.f};
  ImGui::Dummy(size);
  auto* draw = ImGui::GetWindowDrawList();
  draw->AddRectFilled(corner, {corner.x + size.x, corner.y + size.y}, IM_COL32(19, 26, 36, 255), 5.f);
  const auto& prediction = row.at("prediction");
  const json* paths[]{&row.at("recorded_xy_m"), &row.at("baseline").at("xy_m"),
                     prediction.is_null() ? nullptr : &prediction.at("xy_m")};
  const ImU32 colors[]{IM_COL32(226, 232, 240, 255), IM_COL32(234, 165, 87, 255), IM_COL32(85, 202, 227, 255)};
  float min_forward = 0.f, max_forward = 0.f, lateral = 2.f;
  for (const auto* path : paths) if (path) for (const auto& point : *path) {
    min_forward = std::min(min_forward, point.at(0).get<float>());
    max_forward = std::max(max_forward, point.at(0).get<float>());
    lateral = std::max(lateral, std::abs(point.at(1).get<float>()));
  }
  const float scale = std::min(std::max(20.f, size.x - 66.f) / (2.f * lateral),
                              (size.y - 58.f) / std::max(5.f, max_forward - min_forward));
  const float mid = corner.x + size.x * .5f;
  const float bottom = corner.y + size.y - 29.f;
  const ImVec2 origin{mid, bottom + min_forward * scale};
  const float interval = scale < 7.f ? 10.f : 5.f;
  for (float distance = std::ceil(min_forward / interval) * interval; distance <= max_forward + interval; distance += interval) {
    const float y = origin.y - scale * distance;
    if (y < corner.y + 14.f || y > corner.y + size.y - 14.f) continue;
    draw->AddLine({corner.x + 38.f, y}, {corner.x + size.x - 12.f, y}, IM_COL32(56, 69, 85, 230));
    const auto text = std::to_string(static_cast<int>(distance)) + "m";
    draw->AddText({corner.x + 7.f, y - 7.f}, IM_COL32(147, 165, 186, 255), text.c_str());
  }
  draw->AddLine({mid, corner.y + 14.f}, {mid, corner.y + size.y - 14.f}, IM_COL32(56, 69, 85, 230));
  for (int i : {1, 0, 2}) {
    if (!paths[i]) continue;
    auto last = origin;
    for (const auto& point : *paths[i]) {
      const ImVec2 next{mid - point.at(1).get<float>() * scale, origin.y - point.at(0).get<float>() * scale};
      draw->AddLine(last, next, colors[i], 2.f);
      if (i == 0) draw->AddCircle(next, 4.5f, colors[i], 12, 1.5f);
      else draw->AddCircleFilled(next, 3.f, colors[i]);
      last = next;
    }
  }
  draw->AddCircleFilled(origin, 4.f, IM_COL32(136, 154, 176, 255));
  ImGui::TextColored(ImGui::ColorConvertU32ToFloat4(colors[0]), "Recorded");
  ImGui::SameLine(); ImGui::TextColored(ImGui::ColorConvertU32ToFloat4(colors[1]), "Constant velocity");
  if (paths[2]) { ImGui::SameLine(); ImGui::TextColored(ImGui::ColorConvertU32ToFloat4(colors[2]), "Imported trajectory"); }
}

void DrawCase()
{
  if (order.empty()) return;
  ImGui::SetNextItemWidth(220.f);
  if (ImGui::Combo("Sort", &sort, "Largest trajectory error\0Lowest rater score\0Capture ID\0")) Rank();
  const auto& rows = report.at("rows");
  ImGui::SetNextItemWidth(325.f);
  const auto& current = rows.at(order.at(selection));
  if (ImGui::BeginCombo("Capture", current.at("sample_id").get_ref<const std::string&>().c_str())) {
    ImGuiListClipper clipper;
    clipper.Begin(static_cast<int>(order.size()));
    while (clipper.Step()) for (int i = clipper.DisplayStart; i < clipper.DisplayEnd; ++i) {
      const auto& row = rows.at(order.at(i));
      if (ImGui::Selectable(row.at("sample_id").get_ref<const std::string&>().c_str(), selection == i)) selection = i;
    }
    ImGui::EndCombo();
  }
  ImGui::SameLine();
  ImGui::SetNextItemWidth(125.f);
  ImGui::SliderInt("##CaptureIndex", &selection, 0, static_cast<int>(order.size()) - 1, "%d");
  const auto& row = rows.at(order.at(selection));
  const auto& label = row.at("reference");
  const auto& plan = Plan(row);
  ImGui::Text("Annotated action · %s / %s", label.at("longitudinal").get_ref<const std::string&>().c_str(),
    label.at("lateral").get_ref<const std::string&>().c_str());
  ImGui::Text("5 s ADE %.2f m   |   5 s FDE %.2f m", plan.at("ade_5s_m").get<double>(), plan.at("fde_5s_m").get<double>());
  if (row.contains("generated")) {
    if (row.at("prediction").is_null()) ImGui::TextUnformatted("The imported output has invalid waypoints.");
    const auto& generated = row.at("generated");
    const auto& check = generated.at("trajectory_action_check");
    if (!check.is_null()) ImGui::Text("Generated action and trajectory · %s",
      check.at("joint_ok").get<bool>() ? "Consistent" : "Disagree");
    if (ImGui::TreeNode("Two-turn output")) {
      for (const auto* turn : {"turn1", "turn2"}) ImGui::TextWrapped("%s", generated.at(turn).get_ref<const std::string&>().c_str());
      if (generated.value("display_truncated", false)) ImGui::TextDisabled("Full output is in the imported JSONL.");
      ImGui::TreePop();
    }
  }
  DrawTracks(row);
}

void CheckPath(const json& path)
{
  if (!path.is_array() || path.size() != 5) throw std::runtime_error("Expected five DriveMA waypoints");
  for (const auto& point : path) {
    if (!point.is_array() || point.size() != 2) throw std::runtime_error("Expected DriveMA XY waypoints");
    for (const auto& coordinate : point) {
      if (!coordinate.is_number() || !std::isfinite(coordinate.get<double>()) || std::abs(coordinate.get<double>()) > 1000.)
        throw std::runtime_error("Invalid DriveMA waypoint coordinate");
    }
  }
}
}

void OpenDriveMaReview(const fs::path& file)
{
  if (fs::file_size(file) > 32'000'000) throw std::runtime_error("Choose a DriveMA report under 32 MB");
  std::ifstream stream(file);
  auto candidate = json::parse(stream);
  if (candidate.at("type") != "DriveMAReview" || candidate.at("schema_version") != 1 ||
      !candidate.at("rows").is_array() || candidate.at("rows").empty() || candidate.at("rows").size() > 479)
    throw std::runtime_error("Choose a valid DriveMA review report");
  for (const auto& row : candidate.at("rows")) {
    CheckPath(row.at("recorded_xy_m"));
    CheckPath(row.at("baseline").at("xy_m"));
    if (!row.at("prediction").is_null()) CheckPath(row.at("prediction").at("xy_m"));
  }
  report = std::move(candidate);
  Rank();
  open = true;
}

void OpenDriveMaExample(const fs::path& cache)
{
  worker.StartDriveMa(cache, {}, 0);
  open = true;
}

void DrawDriveMaReviewMenu(bool enabled)
{
  if (ImGui::MenuItem("Driving action review…", nullptr, false, enabled)) open = true;
}

void DrawDriveMaReview(const fs::path& cache)
{
  try {
    if (const auto result = worker.Poll()) OpenDriveMaReview(*result);
    if (const auto result = picker.Poll()) {
      if (!result->error.empty()) throw std::runtime_error(result->error);
      if (!result->path.empty()) switch (choosing) {
        case Pick::Report: OpenDriveMaReview(result->path); break;
        case Pick::Predictions: prediction_file = result->path; break;
        case Pick::Waymo: waymo_root = result->path; break;
        case Pick::Checkpoint: checkpoint = result->path; break;
      }
    }
  } catch (const std::exception& problem) { error = problem.what(); }
  if (std::exchange(open, false)) ImGui::OpenPopup(kTitle);
  const auto screen = ImGui::GetIO().DisplaySize;
  ImGui::SetNextWindowSize({std::min(900.f, screen.x - 28.f), std::min(735.f, screen.y - 28.f)}, ImGuiCond_Appearing);
  if (!ImGui::BeginPopupModal(kTitle, nullptr)) return;
  const auto run = [&](const fs::path& inputs) {
    try { error.clear(); inferring = false; worker.StartDriveMa(cache, inputs, repeat); }
    catch (const std::exception& problem) { error = problem.what(); }
  };
  const auto pick = [&](Pick item) {
    try {
      error.clear();
      choosing = item;
      if (item == Pick::Waymo || item == Pick::Checkpoint) picker.OpenDirectory(fs::current_path());
      else picker.OpenFile(fs::current_path());
    }
    catch (const std::exception& problem) { error = problem.what(); }
  };
  ImGui::BeginDisabled(worker.Active());
  if (ImGui::Button("Run Waymo baseline")) run({});
  ImGui::SameLine(); if (ImGui::Button("Import DriveMA JSONL…")) pick(Pick::Predictions);
  ImGui::SameLine(); if (ImGui::Button("Open report…")) pick(Pick::Report);
  if (!prediction_file.empty()) {
    ImGui::TextUnformatted(prediction_file.filename().u8string().c_str());
    ImGui::SetNextItemWidth(100.f);
    ImGui::InputInt("Repeat index", &repeat);
    repeat = std::max(0, repeat);
    ImGui::SameLine(); if (ImGui::Button("Score predictions")) run(prediction_file);
  }
  if (ImGui::TreeNode("DriveMA-2B CUDA inference")) {
    ImGui::TextDisabled("Requires Linux with NVIDIA CUDA, a vLLM Python runtime and Waymo validation images.");
    if (ImGui::Button("Waymo image folder…")) pick(Pick::Waymo);
    if (!waymo_root.empty()) { ImGui::SameLine(); ImGui::TextUnformatted(waymo_root.filename().u8string().c_str()); }
    if (ImGui::Button("Local checkpoint…")) pick(Pick::Checkpoint);
    ImGui::SameLine();
    if (checkpoint.empty()) ImGui::TextDisabled("Downloads 4.43 GB on first run");
    else if (ImGui::SmallButton("Use published download")) checkpoint.clear();
    ImGui::SetNextItemWidth(115.f);
    ImGui::InputInt("Capture limit", &inference_captures);
    inference_captures = std::clamp(inference_captures, 1, 479);
    ImGui::BeginDisabled(waymo_root.empty());
    if (ImGui::Button("Run original DriveMA")) {
      try { error.clear(); inferring = true; worker.RunDriveMa(cache, waymo_root, checkpoint, inference_captures); }
      catch (const std::exception& problem) { error = problem.what(); }
    }
    ImGui::EndDisabled();
    ImGui::TreePop();
  }
  ImGui::EndDisabled();
  if (worker.Active()) {
    ImGui::TextUnformatted(inferring ? "Running original DriveMA and scoring…" : "Preparing validation data and scoring…");
    ImGui::SameLine(); if (ImGui::SmallButton("Cancel")) worker.Cancel();
  }
  if (!error.empty()) ImGui::TextWrapped("%s", error.c_str());
  if (!report.is_null()) {
    ImGui::BeginChild("DriveMA results", {0.f, -ImGui::GetFrameHeightWithSpacing()});
    try { DrawSummary(); DrawCase(); }
    catch (const std::exception& problem) { error = problem.what(); report = {}; order.clear(); }
    ImGui::EndChild();
  }
  if (ImGui::Button("Close")) ImGui::CloseCurrentPopup();
  ImGui::EndPopup();
}
}
