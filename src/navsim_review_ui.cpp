#include "navsim_review_ui.hpp"
#include "perception/workspace.hpp"
#include "navsim_training_ui.hpp"
#include "nuscenes_import_ui.hpp"
#include "fusion_report_job.hpp"
#include "feedback_review.hpp"
#include "scene.hpp"

#include <imgui.h>
#include <lidar_viewer/file_dialog.hpp>
#include <nlohmann/json.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cfloat>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <iterator>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace perception {
namespace {
namespace fs = std::filesystem;

constexpr std::pair<const char*, const char*> ScoreMetrics[] = {
  {"no_at_fault_collisions", "No at-fault collision"}, {"drivable_area_compliance", "Drivable area"},
  {"driving_direction_compliance", "Driving direction"}, {"traffic_light_compliance", "Traffic lights"},
  {"ego_progress", "Progress"}, {"time_to_collision_within_bound", "Time to collision"},
  {"lane_keeping", "Lane keeping"}, {"history_comfort", "History comfort"},
  {"two_frame_extended_comfort", "Two-frame comfort"},
};
constexpr std::pair<const char*, const char*> PlanningModels[] = {
  {"constant_velocity", "Constant velocity"}, {"joint_direct", "Joint direct"}, {"joint_residual", "Joint residual"},
};
constexpr std::pair<const char*, const char*> MotionModels[] = {
  {"constant_velocity", "Constant velocity"}, {"motion_residual", "Past motion"},
  {"motion_camera_residual", "Past motion + cameras"},
};
constexpr std::pair<const char*, const char*> PlanningConditions[] = {
  {"stationary", "Stationary"}, {"stop", "Stopping"}, {"restart", "Restarting"},
  {"left_turn", "Left turn"}, {"right_turn", "Right turn"},
};

struct BranchModel {
  std::string name;
  double weight, distance_m, contribution, loss;
  std::array<std::optional<double>, std::size(ScoreMetrics)> metrics;
};

struct BranchDetails {
  std::string parent;
  std::array<BranchModel, 2> models;
};

struct VlaDetails {
  std::string navigation, explanation;
  std::size_t set{}, sample{};
  double fde_m{};
};

struct ReviewScene {
  fs::path directory;
  std::string token, label;
  double delta;
  std::optional<BranchDetails> branch;
  bool recorded{};
  bool has_camera = true;
  std::optional<VlaDetails> vla;
};

struct PlanningRow {
  std::string label;
  std::size_t frames{}, episodes{};
  std::vector<std::array<double, 2>> errors;
};

struct StationaryDrift {
  std::size_t frames{};
  double threshold_m{};
  std::vector<std::size_t> above;
  std::vector<double> p95;
};

struct PlanningTable {
  bool sensor_comparison{};
  std::string dataset;
  std::vector<std::string> excluded_drives;
  std::size_t total_drives{};
  bool filtered{};
  std::size_t excluded{}, condition{};
  std::vector<std::string> headers;
  std::vector<PlanningRow> rows;
  std::optional<StationaryDrift> stationary;
};

lidar_viewer::FileDialog picker;
FusionReportJob review_worker;
fs::path vla_manifest;
bool picking_vla{}, filter_poses{};
int vla_set{}, vla_sample{};
fs::path root;
std::vector<ReviewScene> scenes;
PlanningTable planning;
std::optional<feedback::Review> feedback_review;
fs::path last_feedback_image, comparison_root;
bool running_feedback{}, train_feedback{}, picking_feedback_env{};
fs::path feedback_cuda;
std::size_t selected{};
bool show{}, analysis_requested{}, run_options{}, camera_only{}, preview_dirty{}, show_scores{};
ImVec2 review_viewport_size{};
std::string error;
std::unique_ptr<studio::render::Renderer> renderer;
studio::render::Texture preview;

PlanningTable ReadPlanningScores(const fs::path& file)
{
  std::ifstream input(file);
  const auto report = nlohmann::json::parse(input);
  if (report.at("protocol") != "recorded_pose_open_loop")
    throw std::runtime_error("Expected a recorded trajectory comparison");
  const auto& models = report.at("models");
  std::vector<std::pair<std::string, std::string>> model_set;
  if (report.contains("model_order")) {
    const auto& order = report.at("model_order");
    if (!order.is_array() || order.empty() || order.size() > 8)
      throw std::runtime_error("Expected one to eight recorded trajectory models");
    for (const auto& id : order) {
      const auto key = id.get<std::string>();
      const auto label = models.at(key).at("display_name").get<std::string>();
      if (key.empty() || label.empty() || std::any_of(model_set.begin(), model_set.end(), [&](const auto& row) {
            return row.first == key;
          })) throw std::runtime_error("Invalid or repeated recorded trajectory model");
      model_set.emplace_back(key, label);
    }
  } else {
    const auto& defaults = models.contains(MotionModels[1].first) ? MotionModels : PlanningModels;
    model_set.assign(std::begin(defaults), std::end(defaults));
  }
  const auto& baseline = models.at(model_set[0].first);
  PlanningTable result;
  result.sensor_comparison = report.value("sensor_ablation", false);
  if (result.sensor_comparison)
    result.dataset = report.value("sensor_dataset", "") == "kitti-raw" ? "KITTI Raw" : "nuScenes";
  if (report.contains("kitti_poses")) {
    const auto& drives = report.at("kitti_poses");
    result.filtered = !report.at("max_pose_uncertainty_m").is_null();
    result.total_drives = drives.size();
    for (const auto& [id, drive] : drives.items()) {
      if (drive.at("included").get<bool>()) continue;
      auto label = id;
      const auto& limits = drive.at("pos_accuracy_range_m");
      if (limits.is_null()) label += " · incomplete OXTS";
      else {
        std::ostringstream value;
        value << std::fixed << std::setprecision(2) << limits.at(1).get<double>();
        label += " · max " + value.str() + " m";
      }
      result.excluded_drives.push_back(label);
    }
  }
  result.excluded = report.value("excluded_late_frames", report.value("excluded_future_camera_frames", std::size_t{0}));
  for (const auto& [key, label] : model_set) {
    const bool with_sensors = result.sensor_comparison && key != "motion_residual" && key != "constant_velocity" && key != "low_speed_blend";
    result.headers.push_back(with_sensors ? "Motion + " + label : label);
  }
  auto add_row = [&](const char* label, const char* motion) {
    const auto& baseline_row = motion ? baseline.at("by_motion").at(motion) : baseline;
    PlanningRow row{label, baseline_row.at("frames").get<std::size_t>(),
                    baseline_row.value("episodes", std::size_t{0})};
    row.errors.resize(model_set.size());
    for (std::size_t i = 0; i < row.errors.size(); ++i) {
      const auto& model = models.at(model_set[i].first);
      const auto& scores = motion ? model.at("by_motion").at(motion) : model;
      auto& [ade, fde] = row.errors[i];
      ade = scores.at("ade_m").get<double>();
      fde = scores.at("fde_m").get<double>();
      if (scores.at("frames") != row.frames || !std::isfinite(ade) || !std::isfinite(fde) || ade < 0. || fde < 0.)
        throw std::runtime_error("Invalid planning scores or mismatched frame counts");
    }
    result.rows.push_back(std::move(row));
  };
  add_row("All frames", nullptr);
  if (const auto motion_scores = baseline.find("by_motion"); motion_scores != baseline.end()) {
    for (const auto& [motion, label] : PlanningConditions)
      if (motion_scores->contains(motion)) add_row(label, motion);
  }
  if (const auto data = baseline.find("stationary_drift"); data != baseline.end() && !data->is_null()) {
    StationaryDrift drift;
    drift.above.resize(model_set.size());
    drift.p95.resize(model_set.size());
    drift.frames = data->at("frames").get<std::size_t>();
    drift.threshold_m = data->at("threshold_m").get<double>();
    if (!drift.frames || !std::isfinite(drift.threshold_m) || drift.threshold_m <= 0.)
      throw std::runtime_error("Invalid stationary drift threshold or frame count");
    for (std::size_t i = 0; i < drift.above.size(); ++i) {
      const auto& scores = models.at(model_set[i].first).at("stationary_drift");
      drift.above[i] = scores.at("frames_above_threshold").get<std::size_t>();
      drift.p95[i] = scores.at("p95_max_displacement_m").get<double>();
      if (scores.at("frames") != drift.frames || scores.at("threshold_m") != drift.threshold_m ||
          drift.above[i] > drift.frames || !std::isfinite(drift.p95[i]) || drift.p95[i] < 0.)
        throw std::runtime_error("Invalid stationary drift or mismatched frame counts");
    }
    result.stationary = drift;
  }
  return result;
}

void DrawSensorScores()
{
  ImGui::TextWrapped("%s  ·  3 s forecast  ·  1.5 s motion history  ·  %zu late frames excluded",
                     planning.dataset.c_str(), planning.excluded);
  if (planning.total_drives) {
    ImGui::TextDisabled("%zu / %zu drives  ·  %s", planning.total_drives - planning.excluded_drives.size(),
                        planning.total_drives, planning.filtered ? "OXTS limit 1 m" : "No pose filter");
    for (const auto& label : planning.excluded_drives) ImGui::TextWrapped("Excluded %s", label.c_str());
  }
  ImGui::Spacing();
  ImGui::SetNextItemWidth(180.f);
  if (ImGui::BeginCombo("##Condition", planning.rows[planning.condition].label.c_str())) {
    for (std::size_t i = 0; i < planning.rows.size(); ++i) {
      if (ImGui::Selectable(planning.rows[i].label.c_str(), planning.condition == i)) planning.condition = i;
      if (planning.condition == i) ImGui::SetItemDefaultFocus();
    }
    ImGui::EndCombo();
  }
  const auto& row = planning.rows[planning.condition];
  ImGui::SameLine();
  ImGui::TextDisabled("%zu frames", row.frames);
  if (row.episodes) {
    ImGui::SameLine();
    ImGui::TextDisabled("· %zu episodes", row.episodes);
  }
  constexpr auto flags = ImGuiTableFlags_RowBg | ImGuiTableFlags_BordersInnerH;
  if (ImGui::BeginTable("##SensorForecast", 3, flags)) {
    ImGui::TableSetupColumn("Inputs", ImGuiTableColumnFlags_WidthStretch, 2.f);
    ImGui::TableSetupColumn("Mean error (ADE)", ImGuiTableColumnFlags_WidthStretch, 1.f);
    ImGui::TableSetupColumn("Final error (FDE)", ImGuiTableColumnFlags_WidthStretch, 1.f);
    ImGui::TableHeadersRow();
    for (std::size_t i = 0; i < planning.headers.size(); ++i) {
      ImGui::TableNextRow();
      ImGui::TableNextColumn();
      ImGui::TextUnformatted(planning.headers[i].c_str());
      if (planning.headers[i] == "Fusion + low-speed prior")
        ImGui::SetItemTooltip("Below 1 m/s, blend camera + LiDAR forecasts toward constant velocity.");
      ImGui::TableNextColumn(); ImGui::Text("%.3f m", row.errors[i][0]);
      ImGui::TableNextColumn(); ImGui::Text("%.3f m", row.errors[i][1]);
    }
    ImGui::EndTable();
  }
  if (planning.stationary && ImGui::TreeNode("Stationary drift")) {
    const auto& drift = *planning.stationary;
    ImGui::TextDisabled("Predicted movement over %.2f m across %zu stationary frames", drift.threshold_m, drift.frames);
    if (ImGui::BeginTable("##SensorDrift", 3, flags)) {
      ImGui::TableSetupColumn("Inputs", ImGuiTableColumnFlags_WidthStretch, 2.f);
      ImGui::TableSetupColumn("Frames", ImGuiTableColumnFlags_WidthStretch, 1.f);
      ImGui::TableSetupColumn("P95 distance", ImGuiTableColumnFlags_WidthStretch, 1.f);
      ImGui::TableHeadersRow();
      for (std::size_t i = 0; i < planning.headers.size(); ++i) {
        ImGui::TableNextRow();
        ImGui::TableNextColumn(); ImGui::TextUnformatted(planning.headers[i].c_str());
        ImGui::TableNextColumn(); ImGui::Text("%zu (%.1f%%)", drift.above[i], 100. * drift.above[i] / drift.frames);
        ImGui::TableNextColumn(); ImGui::Text("%.2f m", drift.p95[i]);
      }
      ImGui::EndTable();
    }
    ImGui::TreePop();
  }
}

void DrawPlanningScores()
{
  if (planning.sensor_comparison) return DrawSensorScores();
  ImGui::TextUnformatted("ADE / FDE (m)");
  const bool episodes = std::any_of(planning.rows.begin(), planning.rows.end(), [](const auto& row) { return row.episodes; });
  if (!ImGui::BeginTable("##PlanningScores", (episodes ? 3 : 2) + planning.headers.size(),
                         ImGuiTableFlags_RowBg | ImGuiTableFlags_BordersInnerH)) return;
  ImGui::TableSetupColumn(planning.rows.size() == 1 ? "Scope" : "Condition");
  ImGui::TableSetupColumn("Frames");
  if (episodes) ImGui::TableSetupColumn("Episodes");
  for (const auto& header : planning.headers) ImGui::TableSetupColumn(header.c_str());
  ImGui::TableHeadersRow();
  for (const auto& row : planning.rows) {
    ImGui::TableNextRow();
    ImGui::TableNextColumn(); ImGui::TextUnformatted(row.label.c_str());
    ImGui::TableNextColumn(); ImGui::Text("%zu", row.frames);
    if (episodes) {
      ImGui::TableNextColumn();
      if (row.episodes) ImGui::Text("%zu", row.episodes);
      else ImGui::TextUnformatted("–");
    }
    for (const auto& [ade, fde] : row.errors) {
      ImGui::TableNextColumn(); ImGui::Text("%.2f / %.2f", ade, fde);
    }
  }
  ImGui::EndTable();
  if (planning.stationary) {
    const auto& drift = *planning.stationary;
    ImGui::Spacing();
    ImGui::Text("Stationary drift above %.2f m  |  %zu frames", drift.threshold_m, drift.frames);
    if (ImGui::BeginTable("##StationaryDrift", planning.headers.size(),
                         ImGuiTableFlags_RowBg | ImGuiTableFlags_BordersInnerV)) {
      for (const auto& header : planning.headers) ImGui::TableSetupColumn(header.c_str());
      ImGui::TableHeadersRow();
      ImGui::TableNextRow();
      for (std::size_t i = 0; i < drift.above.size(); ++i) {
        ImGui::TableNextColumn();
        ImGui::Text("%zu (%.1f%%)  |  P95 %.2f m", drift.above[i], 100. * drift.above[i] / drift.frames, drift.p95[i]);
      }
      ImGui::EndTable();
    }
  }
}

ReviewScene ReadScene(const fs::path& directory)
{
  std::ifstream source(directory / "metrics.json");
  const auto report = nlohmann::json::parse(source);
  const auto token = report.at("token").get<std::string>();
  const double delta = report.at("delta").get<double>();
  const bool has_camera = report.value("camera_available", true);
  if (token.empty() || !std::isfinite(delta) || !fs::is_regular_file(directory / "review.png") ||
      (has_camera && !fs::is_regular_file(directory / "front.png"))) {
    throw std::runtime_error("Expected an exported trajectory review with its available preview images");
  }
  if (report.value("protocol", std::string{}) == "recorded_pose_open_loop") {
    const auto drive = report.at("scene").get<std::string>();
    const auto event = report.at("event").get<std::string>();
    if (drive.empty() || event.empty()) throw std::runtime_error("Invalid recorded trajectory case");
    ReviewScene result{directory, token, event + " · " + drive + " · " + token, -delta, std::nullopt, true, has_camera};
    if (const auto source = report.find("vla"); source != report.end()) {
      result.vla = VlaDetails{source->value("navigation_instruction", ""),
        source->value("causal_explanation", source->value("answer", "")),
        source->at("trajectory_set").get<std::size_t>(), source->at("sample").get<std::size_t>(),
        report.at("vla_fde_m").get<double>()};
      if (!std::isfinite(result.vla->fde_m) || result.vla->fde_m < 0.)
        throw std::runtime_error("Invalid Alpamayo endpoint error.");
    }
    return result;
  }
  const auto stage = report.at("stage").get<std::string>();
  const auto map = report.at("map").get<std::string>();
  if (map.empty() || (stage != "first" && stage != "second")) {
    throw std::runtime_error("Expected a NAVSIM scene exported by navsim_review.py");
  }
  ReviewScene scene{directory, token, token + " · " + (stage == "first" ? "Stage 1" : "Stage 2") + " · " + map,
                    delta, std::nullopt};
  if (report.contains("branch")) {
    const auto& data = report.at("branch");
    BranchDetails branch{data.at("parent").get<std::string>(), {}};
    const auto& models = data.at("models");
    if (stage != "second" || branch.parent.empty() || !models.is_array() || models.size() != branch.models.size())
      throw std::runtime_error("Invalid NAVSIM Stage 2 branch details");
    for (std::size_t i = 0; i < branch.models.size(); ++i) {
      const auto& row = models.at(i);
      auto& model = branch.models[i];
      model = {row.at("name").get<std::string>(), row.at("weight").get<double>(),
               row.at("distance_m").get<double>(), row.at("epdms_contribution").get<double>(),
               row.at("epdms_loss").get<double>(), {}};
      if (model.name.empty() || !(model.weight >= 0. && model.weight <= 1.) ||
          !std::isfinite(model.distance_m) || model.distance_m < 0. ||
          !std::isfinite(model.contribution) || !std::isfinite(model.loss))
        throw std::runtime_error("Invalid NAVSIM branch scores");
      const auto& scores = report.at("models").at(model.name);
      for (std::size_t metric = 0; metric < std::size(ScoreMetrics); ++metric) {
        const auto* key = ScoreMetrics[metric].first;
        if (scores.contains(key)) model.metrics[metric] = scores.at(key).get<double>();
      }
    }
    scene.branch = std::move(branch);
  }
  return scene;
}

void DrawBranch(const BranchDetails& branch)
{
  const auto parent = std::find_if(scenes.begin(), scenes.end(), [&](const auto& scene) { return scene.token == branch.parent; });
  ImGui::Text("Stage 1: %s", branch.parent.c_str());
  if (parent != scenes.end()) {
    ImGui::SameLine();
    if (ImGui::SmallButton("Open Stage 1")) {
      selected = static_cast<std::size_t>(parent - scenes.begin());
      preview_dirty = true;
      return;
    }
  }
  if (ImGui::BeginTable("##BranchDetails", 5, ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingStretchProp)) {
    ImGui::TableSetupColumn("Model");
    ImGui::TableSetupColumn("Endpoint offset (m)");
    ImGui::TableSetupColumn("Branch weight");
    ImGui::TableSetupColumn("EPDMS contribution");
    ImGui::TableSetupColumn("EPDMS lost");
    ImGui::TableHeadersRow();
    for (const auto& model : branch.models) {
      ImGui::TableNextRow();
      ImGui::TableNextColumn(); ImGui::TextUnformatted(model.name.c_str());
      ImGui::TableNextColumn(); ImGui::Text("%.2f", model.distance_m);
      ImGui::TableNextColumn(); ImGui::Text("%.2f%%", model.weight * 100.);
      ImGui::TableNextColumn(); ImGui::Text("%.4f", model.contribution);
      ImGui::TableNextColumn(); ImGui::Text("%.4f", model.loss);
      if (ImGui::IsItemHovered()) ImGui::SetTooltip("Points lost compared with a perfect score on this branch.");
    }
    ImGui::EndTable();
  }
  const auto details_flags = ImGui::GetContentRegionAvail().y > 540.f ? ImGuiTreeNodeFlags_DefaultOpen : 0;
  if (ImGui::CollapsingHeader("Score details", details_flags) &&
      ImGui::BeginTable("##BranchScores", 3, ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingStretchProp)) {
    ImGui::TableSetupColumn("Metric");
    for (const auto& model : branch.models) ImGui::TableSetupColumn(model.name.c_str());
    ImGui::TableHeadersRow();
    for (std::size_t i = 0; i < std::size(ScoreMetrics); ++i) {
      ImGui::TableNextRow();
      ImGui::TableNextColumn(); ImGui::TextUnformatted(ScoreMetrics[i].second);
      for (const auto& model : branch.models) {
        ImGui::TableNextColumn();
        if (model.metrics[i]) ImGui::Text("%.3f", *model.metrics[i]);
        else ImGui::TextUnformatted("–");
      }
    }
    ImGui::EndTable();
  }
}

void UploadPreview(const fs::path& path)
{
  std::ifstream source(path, std::ios::binary);
  const std::vector<unsigned char> bytes{std::istreambuf_iterator<char>(source), {}};
  if (bytes.empty()) throw std::runtime_error("Cannot read " + path.filename().u8string());
  const auto image = cv::imdecode(bytes, cv::IMREAD_COLOR);
  if (image.empty()) throw std::runtime_error("Cannot decode " + path.filename().u8string());
  cv::Mat rgba;
  cv::cvtColor(image, rgba, cv::COLOR_BGR2RGBA);
  if (!renderer) renderer = studio::render::CreateOpenGLRenderer();
  preview = renderer->UploadImage({rgba.datastart, rgba.dataend}, rgba.cols, rgba.rows);
}

void DrawPreview()
{
  if (preview.handle) {
    const auto available = ImGui::GetContentRegionAvail();
    const auto scale = std::min(available.x / preview.width, available.y / preview.height);
    if (scale > 0.f) {
      ImGui::SetCursorPosX(ImGui::GetCursorPosX() + (available.x - preview.width * scale) * .5f);
      ImGui::Image(ImTextureID(preview.handle), {preview.width * scale, preview.height * scale});
    }
  }
}

}

void OpenNavsimReview(const std::filesystem::path& input)
{
  auto report_path = input;
  if (fs::is_directory(input) && fs::is_regular_file(input / "comparison.json"))
    report_path /= "comparison.json";
  const auto feedback_file = fs::is_directory(report_path) ? report_path / "report.json" : report_path;
  if (feedback_file.filename() == "report.json" && fs::is_regular_file(feedback_file) &&
      !fs::is_regular_file(feedback_file.parent_path() / "comparison.json") &&
      !fs::is_regular_file(feedback_file.parent_path() / "metrics.json")) {
    feedback_review = feedback::Read(feedback_file);
    last_feedback_image.clear();
    error.clear();
    show = true;
    return;
  }
  const bool open_scores = fs::is_regular_file(report_path);
  const auto directory = open_scores ? report_path.parent_path() / "review" : input;
  std::vector<ReviewScene> loaded;
  if (fs::is_regular_file(directory / "metrics.json")) loaded.push_back(ReadScene(directory));
  else if (fs::is_directory(directory)) {
    for (const auto& entry : fs::directory_iterator(directory)) {
      if (entry.is_directory() && fs::is_regular_file(entry.path() / "metrics.json"))
        loaded.push_back(ReadScene(entry.path()));
    }
  }
  if (loaded.empty() && !open_scores) throw std::runtime_error("No exported trajectory cases in the selected directory");
  PlanningTable scores;
  if (open_scores) scores = ReadPlanningScores(report_path);
  else if (std::all_of(loaded.begin(), loaded.end(), [](const auto& scene) { return scene.recorded; })) {
    const auto companion = directory.parent_path() / "comparison.json";
    if (fs::is_regular_file(companion)) scores = ReadPlanningScores(companion);
  }
  std::sort(loaded.begin(), loaded.end(), [](const auto& first, const auto& second) {
    if (first.branch.has_value() != second.branch.has_value()) return first.branch.has_value();
    if (first.branch && first.branch->models[1].loss != second.branch->models[1].loss)
      return first.branch->models[1].loss > second.branch->models[1].loss;
    if (first.delta != second.delta) return first.delta < second.delta;
    return first.label < second.label;
  });
  root = fs::is_directory(directory) ? directory : report_path.parent_path();
  scenes = std::move(loaded);
  planning = std::move(scores);
  feedback_review.reset();
  comparison_root = open_scores ? report_path.parent_path() : directory.parent_path();
  show_scores = open_scores;
  run_options = false;
  selected = 0;
  camera_only = false;
  preview_dirty = true;
  error.clear();
  show = true;
}

void OpenTrajectoryAnalysis()
{
  analysis_requested = true;
  show = true;
}

void DrawNavsimReviewMenu(bool busy)
{
  if (ImGui::MenuItem("Train a planner…", nullptr, false, !busy)) OpenNavsimTraining();
  if (ImGui::MenuItem("Trajectory analysis…", nullptr, false, !busy)) OpenTrajectoryAnalysis();
}

void DrawNavsimReview(const std::shared_ptr<const PreparedSession>& session, const fs::path& reports_root)
{
  DrawNavsimTraining(reports_root.empty() ? fs::path{} : reports_root.parent_path() / "navsim-training",
                     picker.Active() || review_worker.Active());
  try {
    if (const auto report = review_worker.Poll()) OpenNavsimReview(report->parent_path());
  } catch (const std::exception& problem) { error = problem.what(); }
  if (!review_worker.Active()) running_feedback = false;
  if (const auto result = picker.Poll()) {
    const bool import_vla = std::exchange(picking_vla, false);
    const bool set_cuda = std::exchange(picking_feedback_env, false);
    try {
      if (!result->error.empty()) throw std::runtime_error(result->error);
      if (!result->path.empty()) {
        if (set_cuda) {
          train_feedback = true;
          feedback_cuda = result->path;
        } else if (import_vla) vla_manifest = result->path;
        else OpenNavsimReview(result->path);
      }
    } catch (const std::exception& problem) {
      error = problem.what();
    }
  }
  if (!show) return;
  if (std::exchange(analysis_requested, false)) {
    if (!feedback_review && scenes.empty() && planning.rows.empty() && !review_worker.Active() && !picker.Active()) {
      try {
        auto recent = feedback::RecentRuns(reports_root);
        const auto dataset = session && !session->frames.empty() ? session->frames.front().dataset : "";
        const auto preferred = dataset == "kitti-raw" ? "KITTI Raw" : dataset == "nuscenes" ? "nuScenes" : "";
        // Prefer the active recording, then recorded cases. Keep newest first on ties.
        const auto rank = [&](const auto& item) { return 2 * (item.dataset == preferred) + item.cases; };
        std::stable_sort(recent.begin(), recent.end(), [&](const auto& a, const auto& b) { return rank(a) > rank(b); });
        for (const auto& item : recent) {
          try {
            OpenNavsimReview(item.file);
            break;
          } catch (const std::exception& problem) { error = problem.what(); }
        }
      } catch (const std::exception& problem) { error = problem.what(); }
    }
    ImGui::SetNextWindowCollapsed(false);
    ImGui::SetNextWindowFocus();
  }
  const auto* viewport = ImGui::GetMainViewport();
  const auto size = viewport->WorkSize;
  const bool viewport_changed = size.x != review_viewport_size.x || size.y != review_viewport_size.y;
  const ImVec2 limit{std::max(1.f, size.x - 24.f), std::max(1.f, size.y - 24.f)};
  ImGui::SetNextWindowSizeConstraints({0.f, 0.f}, limit);
  ImGui::SetNextWindowPos(viewport->GetWorkCenter(), viewport_changed ? ImGuiCond_Always : ImGuiCond_FirstUseEver, {.5f, .5f});
  ImGui::SetNextWindowSize({std::min(1240.f, limit.x), std::min(780.f, limit.y)},
                          viewport_changed ? ImGuiCond_Always : ImGuiCond_FirstUseEver);
  review_viewport_size = size;
  const char* title = feedback_review ? "Trajectory analysis · Simulation###TrajectoryReview" :
    !planning.rows.empty() || (!scenes.empty() && scenes[selected].recorded) ?
    "Trajectory analysis · Prediction vs. actual###TrajectoryReview" :
    scenes.empty() ? "Trajectory analysis###TrajectoryReview" : "Trajectory analysis · NAVSIM###TrajectoryReview";
  if (ImGui::Begin(title, &show)) {
    const bool compact_scores = planning.rows.size() == 1 && !scenes.empty();
    ImGui::BeginDisabled(picker.Active() || review_worker.Active());
    if (!reports_root.empty()) {
      static std::vector<feedback::Recent> recent;
      if (ImGui::Button("Saved results")) {
        try {
          recent = feedback::RecentRuns(reports_root);
          ImGui::OpenPopup("##StoredFeedback");
        } catch (const std::exception& problem) { error = problem.what(); }
      }
      if (ImGui::BeginPopup("##StoredFeedback")) {
        if (recent.empty()) ImGui::TextDisabled("No saved results yet.");
        for (bool cases : {true, false}) {
          bool first = true;
          for (const auto& item : recent) {
            if (item.cases != cases) continue;
            if (first) ImGui::TextDisabled("%s", cases ? "Prediction vs. actual" : "Simulation");
            first = false;
            if (ImGui::Selectable(item.label.c_str())) {
              try { OpenNavsimReview(item.file); }
              catch (const std::exception& problem) { error = problem.what(); }
            }
          }
        }
        ImGui::EndPopup();
      }
      SameLineIfFits("Open folder…");
    }
    if (ImGui::Button("Open folder…")) {
      try { picker.OpenDirectory(root.empty() ? fs::current_path() : root); }
      catch (const std::exception& problem) { error = problem.what(); }
    }
    ImGui::EndDisabled();
    if (feedback_review) {
      SameLineIfFits("Back to comparison");
      if (ImGui::Button(planning.rows.empty() && scenes.empty() ? "New comparison" : "Back to comparison")) {
        feedback_review.reset();
        preview_dirty = true;
        preview = {};
      }
    }
    if (feedback_review) {
      feedback::Draw(*feedback_review);
      const auto image = feedback_review->Image();
      if (image != last_feedback_image) {
        preview = {};
        last_feedback_image = image;
        try { UploadPreview(image); }
        catch (const std::exception& problem) { error = problem.what(); }
      }
      if (!error.empty()) ImGui::TextWrapped("%s", error.c_str());
      DrawPreview();
      ImGui::End();
      return;
    }
    const bool kitti = session && !session->frames.empty() && session->frames.front().dataset == "kitti-raw";
    const bool empty = scenes.empty() && planning.rows.empty();
    if (!compact_scores && !planning.rows.empty() && !scenes.empty()) {
      SameLineIfFits("View scores");
      if (ImGui::Button(show_scores ? "View cases" : "View scores")) show_scores = !show_scores;
    }
    if (!empty) {
      SameLineIfFits("Run options");
      if (ImGui::Button(run_options ? "Hide options" : "Run options")) run_options = !run_options;
      ImGui::SetItemTooltip("Start a new comparison or simulate a recorded drive.");
    } else if (!review_worker.Active() && error.empty()) {
      ImGui::TextWrapped("Compare 3-second trajectories from cameras and LiDAR. Choose nuScenes Mini or open a prepared KITTI drive.");
    }
    const bool configure = empty || run_options;
    if (configure && (!session || kitti || (!session->frames.empty() && session->frames.front().dataset == "nuscenes"))) {
      const auto source = session ? session->manifest :
          reports_root.parent_path() / "datasets" / "nuscenes-mini" / "prepared" / "frames.jsonl";
      std::error_code ec;
      const bool multiple = kitti || (session ?
          std::any_of(session->frames.begin(), session->frames.end(), [&](const auto& frame) {
            return frame.scene != session->frames.front().scene;
          }) : fs::is_regular_file(source, ec));
      ImGui::BeginDisabled(picker.Active() || review_worker.Active() || reports_root.empty());
      if (!multiple) {
        if (ImGui::Button("Choose nuScenes Mini scenes…")) OpenNuScenesMiniDownload();
        ImGui::SetItemTooltip("Choose at least two scenes to compare cameras and LiDAR.");
      } else if (ImGui::Button(kitti ? "Compare installed KITTI drives" :
                               session ? "Compare cameras + LiDAR" : "nuScenes Mini · Compare cameras + LiDAR")) {
        try {
          review_worker.StartSensorReview(source, reports_root,
                                          kitti ? reports_root.parent_path() / "datasets" : fs::path{}, filter_poses);
          error.clear();
        } catch (const std::exception& problem) { error = problem.what(); }
      }
      if (kitti) {
        ImGui::SetItemTooltip("Four cameras + LiDAR. Uses this recording and the longest prepared excerpt of each other KITTI drive.");
        if (ImGui::GetContentRegionAvail().x > 600.f) ImGui::SameLine();
        ImGui::Checkbox("Filter poses", &filter_poses);
        ImGui::SetItemTooltip("Next run: require every OXTS packet in a drive to report position uncertainty at most 1 m.");
      } else if (multiple) {
        ImGui::SetItemTooltip("3 s forecast with past motion, six cameras and LiDAR. Each scene is tested separately.");
      }
      ImGui::EndDisabled();
    }
    if (configure && planning.sensor_comparison && !reports_root.empty()) {
      const auto home = reports_root.parent_path();
      const auto source = session ? session->manifest : home / "datasets" / "nuscenes-mini" / "prepared" / "frames.jsonl";
      const bool same_source = kitti ? planning.dataset == "KITTI Raw" :
          planning.dataset == "nuScenes" && (!session || (!session->frames.empty() && session->frames.front().dataset == "nuscenes"));
      std::error_code ec;
      const bool ready = fs::is_regular_file(home / "waymax" / "runtime.json", ec);
      if (ImGui::GetContentRegionAvail().x > 1190.f) ImGui::SameLine();
      ImGui::BeginDisabled(!same_source || picker.Active() || review_worker.Active());
      if (ImGui::Button(ready ? "Run sensor feedback" : "Prepare Waymax and run")) {
        try {
          review_worker.StartSensorFeedback(source, reports_root, comparison_root, train_feedback, feedback_cuda);
          running_feedback = true;
          error.clear();
        } catch (const std::exception& problem) { error = problem.what(); }
      }
      ImGui::SetItemTooltip("Simulate the ego vehicle with Waymax and reproject recorded camera and LiDAR observations.");
      const float model_width = ImGui::CalcTextSize("+ Fusion network · CUDA").x + ImGui::GetFrameHeight() + 20.f;
      if (ImGui::GetItemRectMax().x + model_width + 12.f < ImGui::GetWindowPos().x + ImGui::GetWindowWidth())
        ImGui::SameLine();
      ImGui::SetNextItemWidth(model_width);
      const char* selected_model = !train_feedback ? "Baseline models" :
          feedback_cuda.empty() ? "+ Fusion network · CPU" : "+ Fusion network · CUDA";
      if (ImGui::BeginCombo("##FeedbackModel", selected_model)) {
        if (ImGui::Selectable("Baseline models", !train_feedback)) train_feedback = false;
        if (ImGui::Selectable("+ Fusion network · CPU", train_feedback && feedback_cuda.empty())) {
          train_feedback = true;
          feedback_cuda.clear();
        }
        ImGui::SetItemTooltip("Prepare NAVSIM and train the TransFuser block with both sensors for 10 epochs per split.");
        if (ImGui::Selectable("+ Fusion network · CUDA…", train_feedback && !feedback_cuda.empty())) {
          try {
            picker.OpenDirectory(feedback_cuda.empty() ? fs::current_path() : feedback_cuda);
            picking_feedback_env = true;
          } catch (const std::exception& problem) { error = problem.what(); }
        }
        ImGui::SetItemTooltip("Choose a CUDA-enabled NAVSIM Python 3.9 environment.");
        ImGui::EndCombo();
      }
      ImGui::EndDisabled();
      if (!same_source) ImGui::TextDisabled("Open the matching %s recording first.", planning.dataset.c_str());
    }
    if (configure && session && ImGui::CollapsingHeader("Import Alpamayo output")) {
      ImGui::BeginDisabled(picker.Active() || review_worker.Active());
      if (ImGui::Button(vla_manifest.empty() ? "Output manifest…" : "Change output manifest…")) {
        try {
          picker.OpenFile(vla_manifest.empty() ? session->manifest.parent_path() : vla_manifest.parent_path());
          picking_vla = true;
        } catch (const std::exception& problem) { error = problem.what(); }
      }
      if (!vla_manifest.empty()) ImGui::SetItemTooltip("%s", vla_manifest.u8string().c_str());
      ImGui::SetNextItemWidth(105.f);
      ImGui::InputInt("Trajectory set", &vla_set);
      ImGui::SetNextItemWidth(105.f);
      ImGui::InputInt("Sample", &vla_sample);
      vla_set = std::max(0, vla_set);
      vla_sample = std::max(0, vla_sample);
      ImGui::BeginDisabled(vla_manifest.empty() || reports_root.empty());
      if (ImGui::Button("Compare trajectories")) {
        try {
          review_worker.StartAlpamayoReview(session->manifest, reports_root, vla_manifest, vla_set, vla_sample);
          error.clear();
        } catch (const std::exception& problem) { error = problem.what(); }
      }
      ImGui::EndDisabled();
      ImGui::EndDisabled();
    }
    if (review_worker.Active()) {
      ImGui::TextDisabled("%s", running_feedback ? "Simulating sensor feedback…" : "Preparing trajectories…");
      ImGui::SameLine();
      if (ImGui::Button("Stop")) review_worker.Cancel();
    }

    if (compact_scores) {
      DrawPlanningScores();
      ImGui::Separator();
    }
    if (show_scores && !compact_scores) {
      DrawPlanningScores();
      if (!error.empty()) ImGui::TextWrapped("%s", error.c_str());
    } else if (!scenes.empty()) {
      if (scenes[selected].has_camera) {
        if (ImGui::Checkbox("Camera input", &camera_only)) preview_dirty = true;
      }
      if (scenes.size() > 1) {
        ImGui::BeginDisabled(selected == 0);
        if (ImGui::Button("Previous case")) { --selected; preview_dirty = true; }
        ImGui::EndDisabled();
        ImGui::SameLine();
        ImGui::BeginDisabled(selected + 1 >= scenes.size());
        if (ImGui::Button("Next case")) { ++selected; preview_dirty = true; }
        ImGui::EndDisabled();
        ImGui::SameLine();
        ImGui::TextDisabled("%zu / %zu", selected + 1, scenes.size());
      }
      if (scenes.size() == 1) ImGui::TextUnformatted(scenes.front().label.c_str());
      else ImGui::SetNextItemWidth(-FLT_MIN);
      if (scenes.size() > 1 && ImGui::BeginCombo("##NAVSIMScene", scenes[selected].label.c_str())) {
        for (std::size_t i = 0; i < scenes.size(); ++i) {
          ImGui::PushID(static_cast<int>(i));
          if (ImGui::Selectable(scenes[i].label.c_str(), selected == i)) {
            selected = i;
            preview_dirty = true;
          }
          ImGui::PopID();
        }
        ImGui::EndCombo();
      } else if (scenes.size() > 1) {
        ImGui::SetItemTooltip("%s", scenes[selected].label.c_str());
      }
      if (scenes[selected].branch) DrawBranch(*scenes[selected].branch);
      if (scenes[selected].vla) {
        const auto& text = *scenes[selected].vla;
        ImGui::Text("Alpamayo set %zu · sample %zu · FDE %.2f m", text.set, text.sample, text.fde_m);
        if (ImGui::CollapsingHeader("Model explanation", ImGuiTreeNodeFlags_DefaultOpen)) {
          if (!text.navigation.empty()) ImGui::TextWrapped("Navigation input — %s", text.navigation.c_str());
          if (!text.explanation.empty()) ImGui::TextWrapped("%s", text.explanation.c_str());
          else ImGui::TextDisabled("No explanation in this result.");
        }
      }
      if (std::exchange(preview_dirty, false)) {
        preview = {};
        error.clear();
        try {
          const auto& scene = scenes.at(selected);
          UploadPreview(scene.directory / (camera_only && scene.has_camera ? "front.png" : "review.png"));
        }
        catch (const std::exception& problem) { error = problem.what(); }
      }
      if (!error.empty()) ImGui::TextWrapped("%s", error.c_str());
      DrawPreview();
    } else if (!error.empty()) ImGui::TextWrapped("%s", error.c_str());
  }
  ImGui::End();
  if (!show && review_worker.Active()) review_worker.Cancel();
}

void ReleaseNavsimReviewImages()
{
  picker.Cancel();
  review_worker.Cancel();
  renderer.reset();
  preview = {};
  last_feedback_image.clear();
  preview_dirty = !scenes.empty();
}
}
