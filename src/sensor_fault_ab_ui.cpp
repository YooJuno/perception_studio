#include "sensor_fault_ab_ui.hpp"
#include "failure_review.hpp"
#include "camera_lidar_preview.hpp"
#include "perception/workspace.hpp"
#include "perception/runtime_paths.hpp"

#include <imgui.h>
#include <lidar_viewer/config.hpp>
#include <lidar_viewer/file_dialog.hpp>
#include <lidar_viewer/learned_detector.hpp>
#include <lidar_viewer/platform.hpp>
#include <lidar_viewer/training_job.hpp>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <charconv>
#include <cstdlib>
#include <cstdio>
#include <fstream>
#include <map>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace perception {
namespace {
namespace fs = std::filesystem;
using Json = nlohmann::json;
constexpr char Title[] = "Sensor fault A/B";
constexpr const char* TrackerPresets[]{"motion", "baseline", "appearance", "mini", "mini-offline", "mini-vehicle"};
constexpr std::array ComparisonModes{std::pair{"normal", "Fusion"}, std::pair{"dropout", "Camera dropout"},
                                     std::pair{"yaw", "Yaw"}, std::pair{"delay", "Delay"},
                                     std::pair{"lidar_dropout", "LiDAR dropout"},
                                     std::pair{"ground_recovery", "Ground recovery"}};

struct Dialog {
  std::shared_ptr<const PreparedSession> session;
  std::string scene;
  std::vector<std::string> cameras;
  int frames{}, first{1}, count{1}, camera{};
  float yaw{2.f};
  int pipeline{}, delay{180};
  int tracker{}, recovery{1};
  bool tiny{}, mini{}, choosing_fusion{}, lidar_dropout{}, ground_recovery{};
  fs::path lidar_json, fusion_json;
  std::vector<std::size_t> indices;
  bool show{}, running{}, cancelled{}, saved{};
  fs::path report, log;
  Json result, selected_changes;
  int change_frame{};
  std::string error, alignment_camera{"all"};
};

Dialog dialog;
lidar_viewer::TrainingJob worker;
lidar_viewer::FileDialog picker;

Dialog SceneDialog(std::shared_ptr<const PreparedSession> session, const std::string& scene)
{
  Dialog next;
  next.scene = scene;
  next.session = std::move(session);
  next.cameras.emplace_back("all");
  for (std::size_t i = 0; i < next.session->frames.size(); ++i) {
    const auto& capture = next.session->frames[i];
    if (capture.scene != next.scene || capture.dataset != "nuscenes") continue;
    next.indices.push_back(i);
    for (const auto& camera : capture.cameras) {
      if (std::find(next.cameras.begin(), next.cameras.end(), camera.channel) == next.cameras.end())
        next.cameras.push_back(camera.channel);
    }
  }
  next.frames = static_cast<int>(next.indices.size());
  const auto front = std::find(next.cameras.begin(), next.cameras.end(), "CAM_FRONT");
  if (front != next.cameras.end()) next.camera = static_cast<int>(front - next.cameras.begin());
  return next;
}

bool CanDropLidar()
{
  return dialog.pipeline == 1 && dialog.tracker != 4 && dialog.recovery < 3;
}

bool CanCompareGround()
{
  return dialog.pipeline == 1 && dialog.tracker != 4 && dialog.recovery == 2;
}

void Start(const fs::path& directory)
{
  std::size_t index = 1;
  fs::create_directories(directory);
  auto run = directory / "run1";
  while (!fs::create_directory(run)) run.replace_filename("run" + std::to_string(++index));
  dialog.report = run / "result" / "summary.json";
  dialog.log = run / "run.log";
  const auto script = ToolsDirectory() / (dialog.pipeline == 0 ? "sensor_fault_ab.py" : "fusion_replay.py");
  std::vector<std::string> command{PythonExecutable().u8string(), "-u", script.u8string(), dialog.session->manifest.u8string(),
    "--scene", dialog.scene, "--camera", dialog.cameras.at(dialog.camera),
    "--first-frame", std::to_string(dialog.first), "--frame-count", std::to_string(dialog.count),
    "--yaw-deg", std::to_string(dialog.yaw), "--output", dialog.report.u8string(),
    "--cache", (directory.parent_path() / "surround-tracking").u8string()};
  if (dialog.pipeline) {
    command.insert(command.end(), {"--delay-ms", std::to_string(dialog.delay),
                                   "--tracker-preset", TrackerPresets[dialog.tracker]});
  }
  if (dialog.pipeline == 1) {
    if (dialog.lidar_dropout && CanDropLidar()) command.emplace_back("--lidar-dropout");
    if (dialog.ground_recovery && CanCompareGround()) command.emplace_back("--compare-ground");
    if (dialog.recovery) command.emplace_back(dialog.recovery >= 2 ? "--sparse-recovery" : "--recover-frustums");
    if (dialog.recovery == 4) command.emplace_back("--pedestrian-detail");
    if (dialog.recovery >= 3)
      command.insert(command.end(), {"--previous-sweep", "--sweep-cache",
                                     (directory.parent_path() / "driving-inference").u8string()});
    command.insert(command.end(), {"--runner", lidar_viewer::ExecutablePath().u8string(),
      "--python-root", lidar_viewer::ProjectResourcePath("python").u8string(),
      "--detector-config", (lidar_viewer::UserConfigurationDirectory() / "detector.cfg").u8string()});
  } else if (dialog.pipeline == 2) {
    command.insert(command.end(), {"--lidar-json", dialog.lidar_json.u8string(),
                                   "--fusion-json", dialog.fusion_json.u8string()});
  }
  worker.StartCommand(command, dialog.log);
  dialog.result = nullptr;
  dialog.error.clear();
  dialog.selected_changes = nullptr;
  dialog.alignment_camera = dialog.cameras.at(dialog.camera);
  dialog.running = true;
  dialog.cancelled = false;
}

void DrawProgress()
{
  if (dialog.cancelled) {
    ImGui::TextDisabled("Stopping replay…");
    return;
  }
  auto log = worker.LogTail(450);
  const auto end = log.find_last_not_of("\r\n");
  if (end == std::string::npos) {
    ImGui::TextDisabled("Preparing recorded inputs…");
    return;
  }
  log.resize(end + 1);
  const auto line = log.find_last_of("\r\n");
  if (line != std::string::npos) log.erase(0, line + 1);
  ImGui::TextWrapped("%s", log.c_str());
  const auto space = log.find_last_of(' ');
  if (space == std::string::npos) return;
  const auto first = log.data() + space + 1;
  const auto last = log.data() + log.size();
  unsigned current{}, total{};
  const auto count = std::from_chars(first, last, current);
  if (count.ec != std::errc{} || count.ptr == last || *count.ptr != '/') return;
  const auto size = std::from_chars(count.ptr + 1, last, total);
  if (size.ec != std::errc{} || size.ptr != last || !total || current > total) return;
  ImGui::ProgressBar(float(current) / float(total), ImVec2(-1, 6.f), "");
}

void Poll()
{
  if (!dialog.running) return;
  worker.Poll();
  if (worker.Running()) return;
  dialog.running = false;
  const auto code = worker.ExitCode().value_or(1);
  if (code != 0) {
    if (!dialog.cancelled) {
      dialog.error = worker.LogTail(2200);
      if (dialog.error.empty()) dialog.error = "The replay exited before producing a comparison.";
    }
    return;
  }
  std::ifstream file(dialog.report);
  auto result = Json::parse(file);
  if (result.at("type") != "NuScenesSensorFaultAB" || result.at("version") != 1 || result.at("scene") != dialog.scene)
    throw std::runtime_error("The saved comparison does not match the selected scene.");
  dialog.result = std::move(result);
  dialog.cancelled = false;
}

void DrawPredictionFile(const char* label, bool fusion)
{
  const auto& path = fusion ? dialog.fusion_json : dialog.lidar_json;
  if (ImGui::Button(label)) {
    try {
      dialog.choosing_fusion = fusion;
      picker.OpenFile(path.empty() ? dialog.session->manifest.parent_path() : path.parent_path());
    } catch (const std::exception& error) { dialog.error = error.what(); }
  }
  if (!path.empty()) {
    ImGui::SameLine();
    ImGui::TextUnformatted(path.filename().u8string().c_str());
    ImGui::SetItemTooltip("%s", path.u8string().c_str());
  }
}

void ViewTracks(const char* mode, const char* label, std::size_t position, const Json* increase = nullptr,
                const std::string& camera_override = {})
{
  const bool nominal = std::string_view(mode) == "normal";
  const bool recovered = std::string_view(mode) == "recovered";
  const bool lidar_dropout = std::string_view(mode) == "lidar_dropout";
  const bool ground_recovery = std::string_view(mode) == "ground_recovery";
  const auto frame = dialog.indices.at(position);
  const auto camera = dialog.result.at("camera").get<std::string>();
  const auto root = dialog.report.parent_path();
  auto note = std::string(nominal ? "A: LiDAR only    B: " : "A: Fusion    B: ") + label;
  if (recovered) note = "A: Yaw    B: Yaw recovery    ·    Recorded projection";
  std::string focus;
  if (increase) {
    focus = increase->at("track_b").get<std::string>();
    char detail[112];
    std::snprintf(detail,sizeof(detail),"    Velocity error %.2f to %.2f m/s    A %s",
                  increase->at("error_a").get<double>(), increase->at("error_b").get<double>(),
                  increase->at("track_a").get_ref<const std::string&>().c_str());
    note += detail;
  }
  std::optional<CameraYawFault> yaw;
  const auto window = lidar_dropout ? std::optional{LidarDropoutWindow{std::size_t(dialog.first), std::size_t(dialog.count)}}
                                    : std::nullopt;
  if (std::string_view(mode) == "yaw") {
    const auto angle = dialog.result.at("yaw_deg").get<double>();
    yaw = CameraYawFault{camera, dialog.result.at("first_frame").get<std::size_t>(),
                         dialog.result.at("frame_count").get<std::size_t>(), angle,
                         CameraYawFault::Excluded(dialog.result.value("pipeline", ""), angle,
                                                  dialog.result.value("angle_limit_deg", 1.))};
  }
  const auto preview_camera = camera_override.empty()
    ? (camera == "all" || lidar_dropout || ground_recovery ? "" : camera) : camera_override;
  OpenFailureCameraLidar(dialog.session, frame, root / mode, false, {},
                         preview_camera, note,
                         root / (nominal ? "lidar" : recovered ? "yaw" : "normal"), focus, yaw,
                         FailurePreviewFocus::Prediction, window);
}

void DrawReacquisition(const Json& totals)
{
  const auto fault = totals.find("lidar_dropout");
  if (fault == totals.end()) return;
  const auto result = fault->find("track_reacquisition");
  if (result == fault->end()) return;
  ImGui::SeparatorText("Track reacquisition");
  const auto status = result->at("status").get<std::string>();
  if (status != "scored") {
    ImGui::TextDisabled("%s", status == "no_anchor" ? "The outage starts on the first frame."
                                                      : "LiDAR does not return within this scene.");
    return;
  }
  const auto& objects = result->at("objects");
  const auto window_seconds = result->at("window_ms").get<double>() / 1000.;
  ImGui::Text("%zu labeled objects · LiDAR returns at frame %d · %.1f s window", objects.size(),
              result->at("first_restored_frame").get<int>(), window_seconds);
  if (const auto parked = fault->value("stationary_vehicle_links", std::size_t{0}); parked)
    ImGui::TextDisabled("%zu stationary vehicle ID links in the full replay.", parked);
  if (!result->at("complete_window").get<bool>())
    ImGui::TextDisabled("The scene ends before the recovery window closes.");
  ImGui::TextDisabled("Both runs measured these objects before the outage. Predicted positions are excluded.");
  if (ImGui::BeginTable("##ReacquisitionSummary", 4, ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingStretchSame)) {
    for (const char* column : {"Input", "Same ID", "New ID", "Missing"}) ImGui::TableSetupColumn(column);
    ImGui::TableHeadersRow();
    const auto& counts = result->at("counts");
    for (const char* mode : {"normal", "lidar_dropout"}) {
      ImGui::TableNextColumn();
      ImGui::TextUnformatted(std::string_view(mode) == "normal" ? "Fusion" : "LiDAR dropout");
      for (const char* key : {"same_id", "new_id", "missing"}) {
        ImGui::TableNextColumn();
        ImGui::Text("%zu", counts.at(mode).at(key).get<std::size_t>());
      }
    }
    ImGui::EndTable();
  }
  if (objects.empty() || !ImGui::CollapsingHeader("Object reacquisition details")) return;
  if (!ImGui::BeginTable("##ReacquisitionObjects", 4, ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingStretchProp))
    return;
  for (const char* column : {"Object", "Fusion", "LiDAR dropout", "Frame"}) ImGui::TableSetupColumn(column);
  ImGui::TableHeadersRow();
  for (const auto& object : objects) {
    const auto& target = object.at("target").get_ref<const std::string&>();
    const auto& category = object.at("category").get_ref<const std::string&>();
    ImGui::PushID(target.c_str());
    ImGui::TableNextColumn();
    ImGui::TextUnformatted(category == "person" ? "Pedestrian" : "Car");
    ImGui::SetItemTooltip("%s", target.c_str());
    for (const char* mode : {"normal", "lidar_dropout"}) {
      ImGui::TableNextColumn();
      const auto& event = object.at(mode);
      const auto outcome = event.at("outcome").get<std::string>();
      if (outcome == "missing") ImGui::TextDisabled("Missing");
      else {
        ImGui::Text("%s · %.2f s", outcome == "same_id" ? "Same ID" : "New ID",
                    event.at("latency_ms").get<double>() / 1000.);
        ImGui::SetItemTooltip("%s → %s", event.at("previous_id").get_ref<const std::string&>().c_str(),
                              event.at("id").get_ref<const std::string&>().c_str());
      }
    }
    ImGui::TableNextColumn();
    const auto frame = object.at("lidar_dropout").value("frame", object.at("first_reference_frame").get<int>());
    if (ImGui::SmallButton(std::to_string(frame).c_str())) {
      try {
        const auto root = dialog.report.parent_path();
        OpenFailureCameraLidar(dialog.session, dialog.indices.at(frame - 1), root / "lidar_dropout", true, {}, {},
                               "A: Fusion    B: LiDAR dropout", root / "normal", target, {}, FailurePreviewFocus::Reference,
                               LidarDropoutWindow{std::size_t(dialog.first), std::size_t(dialog.count)});
      } catch (const std::exception& error) { dialog.error = error.what(); }
    }
    ImGui::PopID();
  }
  ImGui::EndTable();
}

void DrawGroundRecovery(const Json& totals)
{
  const auto ground = totals.find("ground_recovery");
  if (ground == totals.end()) return;
  const auto& frames = ground->at("recovered_pedestrians");
  std::size_t count = 0;
  for (const auto& frame : frames) count += frame.at("objects").size();
  const auto title = std::to_string(count) + " additional pedestrian observations###GroundRecovery";
  if (!ImGui::TreeNode(title.c_str())) return;
  for (const auto& capture : frames) {
    const auto frame = capture.at("frame").get<std::size_t>();
    const auto& objects = capture.at("objects");
    ImGui::PushID(static_cast<int>(frame));
    for (std::size_t i = 0; i < objects.size(); ++i) {
      ImGui::PushID(static_cast<int>(i));
      const auto label = "Frame " + std::to_string(frame);
      if (ImGui::SmallButton(label.c_str())) {
        try {
          const auto root = dialog.report.parent_path();
          OpenFailureCameraLidar(dialog.session, dialog.indices.at(frame - 1), root / "ground_recovery-detections", true,
                                 {}, {}, "A: Fusion    B: Ground recovery", root / "normal-detections",
                                 objects.at(i).get<std::string>(), {}, FailurePreviewFocus::Reference, {}, true);
        }
        catch (const std::exception& error) { dialog.error = error.what(); }
      }
      ImGui::SameLine();
      ImGui::Text("Pedestrian %zu of %zu", i + 1, objects.size());
      ImGui::PopID();
    }
    ImGui::PopID();
  }
  ImGui::TreePop();
}

void DrawRegressionTimeline()
{
  using Counts = std::map<std::string, SensorFaultCounts>;
  std::map<std::pair<std::string, std::string>, Counts> rows;
  for (const auto& event : dialog.result.at("cases")) {
    auto& counts = rows[{event.at("mode").get<std::string>(), event.at("frame").get<std::string>()}];
    counts.emplace(event.at("kind").get<std::string>(), ReadSensorFaultCounts(event));
  }
  ImGui::SeparatorText("Regressions by frame");
  ImGui::TextDisabled("Select a mark to compare tracks at that frame.");
  if (!ImGui::BeginTable("##RegressionGrid", 2, ImGuiTableFlags_SizingStretchProp)) return;
  ImGui::TableSetupColumn("Source", ImGuiTableColumnFlags_WidthFixed, ImGui::CalcTextSize("Camera dropout").x);
  ImGui::TableSetupColumn("Frames", ImGuiTableColumnFlags_WidthStretch);
  for (const auto& [mode, label] : ComparisonModes) {
    if (!dialog.result.at("totals").contains(mode)) continue;
    const bool timed_fault = std::string_view(mode) != "normal" && std::string_view(mode) != "ground_recovery";
    ImGui::TableNextColumn();
    ImGui::TextUnformatted(label);
    ImGui::TableNextColumn();
    const auto start = ImGui::GetCursorScreenPos();
    const float width = std::max(1.f, ImGui::GetContentRegionAvail().x);
    const float step = width / dialog.frames;
    const float height = ImGui::GetTextLineHeight() + 3.f;
    ImGui::InvisibleButton(mode, {width, height});
    auto* draw = ImGui::GetWindowDrawList();
    const auto hovered = ImGui::IsItemHovered()
      ? std::clamp(static_cast<int>((ImGui::GetIO().MousePos.x - start.x) / step), 0, dialog.frames - 1) : -1;
    for (int i = 0; i < dialog.frames; ++i) {
      const auto& frame = dialog.session->frames.at(dialog.indices.at(i));
      const auto hit = rows.find({mode, frame.token});
      const bool in_window = timed_fault && i >= dialog.first - 1 && i < dialog.first + dialog.count - 1;
      auto color = ImGui::GetColorU32(in_window ? ImGuiCol_HeaderHovered : ImGuiCol_FrameBg);
      if (hit != rows.end()) color = IM_COL32(242, 168, 75, 255);
      if (hovered == i) color = ImGui::GetColorU32(ImGuiCol_CheckMark);
      const float x = start.x + i * step;
      draw->AddRectFilled({x, start.y}, {x + step - std::min(1.5f, .1f * step), start.y + height}, color, 1.f);
      if (hovered != i) continue;
      const bool clicked = ImGui::IsItemClicked();
      if (ImGui::BeginTooltip()) {
        ImGui::Text("%s · Frame %d", label, i + 1);
        if (hit == rows.end()) ImGui::TextDisabled("No regression");
        else for (const auto& [metric, value] : hit->second) {
          const char* name = metric == "missed" ? "Missed" : metric == "false_positive" ? "False positives" :
                             metric == "track_gap" ? "Gaps" : "ID changes";
          if (value.resolved) ImGui::Text("%s  %zu new, %zu resolved", name, value.introduced, *value.resolved);
          else ImGui::Text("%s  +%zu", name, value.introduced);
        }
        ImGui::EndTooltip();
      }
      if (clicked) {
        try { ViewTracks(mode, label, static_cast<std::size_t>(i)); }
        catch (const std::exception& problem) { dialog.error = problem.what(); }
      }
    }
  }
  ImGui::EndTable();
}

void DrawVelocityReview(const Json& totals)
{
  if (!totals.contains("normal") || !totals.at("normal").contains("velocity_error_mps")) return;
  if (!ImGui::TreeNode("Velocity error (m/s)")) return;
  ImGui::TextWrapped("Only objects matched in both runs at the same time. Reference velocity comes from "
                     "the surrounding ground-truth positions.");
  if (ImGui::BeginTable("##VelocityReview", 6, ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingStretchProp)) {
    ImGui::TableSetupColumn("Input");
    ImGui::TableSetupColumn("Tracks", ImGuiTableColumnFlags_WidthStretch, 1.4f);
    ImGui::TableSetupColumn("Pairs");
    ImGui::TableSetupColumn("Mean A / B", ImGuiTableColumnFlags_WidthStretch, 1.45f);
    ImGui::TableSetupColumn("P95 A / B", ImGuiTableColumnFlags_WidthStretch, 1.45f);
    ImGui::TableSetupColumn("Largest increase", ImGuiTableColumnFlags_WidthStretch, 1.9f);
    ImGui::TableHeadersRow();
    bool any = false;
    for (const auto& [mode, label] : ComparisonModes) {
      if (!totals.contains(mode) || !totals.at(mode).contains("velocity_error_mps")) continue;
      const auto& classes = totals.at(mode).at("velocity_error_mps");
      for (const auto& [kind, row] : classes.items()) {
        any = true;
        ImGui::TableNextRow();
        ImGui::TableNextColumn();
        ImGui::TextUnformatted(label);
        ImGui::TableNextColumn();
        if (kind == "lidar_shape_relink") {
          ImGui::TextUnformatted("LiDAR shape re-links");
          ImGui::SetItemTooltip("Cars linked to a previous track by LiDAR body shape in run B, on the scan they returned.");
        } else {
          ImGui::TextUnformatted(kind == "car" ? "Car" : "Pedestrian");
        }
        ImGui::TableNextColumn();
        ImGui::Text("%zu", row.at("pairs").get<std::size_t>());
        ImGui::TableNextColumn();
        ImGui::Text("%.2f / %.2f", row.at("mean_a").get<double>(), row.at("mean_b").get<double>());
        ImGui::TableNextColumn();
        ImGui::Text("%.2f / %.2f", row.at("p95_a").get<double>(), row.at("p95_b").get<double>());
        ImGui::TableNextColumn();
        if (!row.contains("largest_increase")) {
          ImGui::TextDisabled("—");
          continue;
        }
        const auto& sample = row.at("largest_increase");
        const auto frame = sample.at("frame").get<std::size_t>();
        const auto a = sample.at("error_a").get<double>(), b = sample.at("error_b").get<double>();
        char title[80];
        std::snprintf(title,sizeof(title),"Frame %zu  (+%.2f)",frame,b - a);
        ImGui::PushID(mode);
        ImGui::PushID(kind.c_str());
        if (ImGui::SmallButton(title)) {
          try { ViewTracks(mode,label,frame - 1,&sample); }
          catch (const std::exception& error) { dialog.error = error.what(); }
        }
        ImGui::SetItemTooltip("Velocity error at frame %zu    %.2f to %.2f m/s",frame,a,b);
        ImGui::PopID();
        ImGui::PopID();
      }
    }
    ImGui::EndTable();
    if (!any) ImGui::TextDisabled("No matching tracks with ground truth on both sides.");
  }
  ImGui::TreePop();
}

void OpenRecoveredTrack(const Json& row, bool previous)
{
  try {
    const bool baseline = row.at("source") == "A";
    const auto& id = row.at(previous ? "previous_id" : "current_id").get_ref<const std::string&>();
    const int number = previous ? row.at("previous_frame").get<int>() : dialog.change_frame;
    const auto root = dialog.report.parent_path();
    const auto notice = std::string("A: Yaw    B: Yaw recovery    ·    ") +
      (baseline ? "A only" : "B only") + "    " + row.at("previous_id").get<std::string>() +
      " to " + row.at("current_id").get<std::string>();
    OpenFailureCameraLidar(dialog.session,dialog.indices.at(number-1),root / "recovered",false,
                           {},{},notice,root / "yaw",id,{},
                           baseline ? FailurePreviewFocus::Baseline : FailurePreviewFocus::Prediction);
  } catch (const std::exception& error) { dialog.error = error.what(); }
}

void DrawYawRecovery(const Json& totals)
{
  if (!totals.contains("recovered")) return;
  const auto& before = totals.at("yaw");
  const auto& after = totals.at("recovered");
  const auto& plan = before.at("yaw_review");
  if (!ImGui::TreeNode("##YawRecovery", "Yaw recovery  ·  %+.2f° estimated  ·  ID changes %d to %d",
                       plan.at("shift_deg").get<double>(), before.at("id_switch").get<int>(),
                       after.at("id_switch").get<int>())) return;
  const auto first = plan.at("first_frame").get<int>();
  const auto end = first + plan.at("frame_count").get<int>();
  const auto& evidence = plan.at("evidence");
  ImGui::Text("Frames %d–%d  ·  %zu cameras  ·  %d image matches", first, end-1,
              plan.at("channels").size(), evidence.at("pairs").get<int>());
  if (ImGui::IsItemHovered() && ImGui::BeginTooltip()) {
    ImGui::Text("Temporary adjustment %+.3f°", -plan.at("shift_deg").get<double>());
    for (const auto& channel : plan.at("channels"))
      ImGui::TextUnformatted(channel.get_ref<const std::string&>().c_str());
    ImGui::TextDisabled("The recording and the original yaw comparison stay unchanged.");
    ImGui::EndTooltip();
  }
  ImGui::TextDisabled("Select a frame to compare tracks. Teal means fewer errors, amber means more.");
  if (ImGui::BeginTable("##Recovery", 4, ImGuiTableFlags_RowBg)) {
    ImGui::TableSetupColumn("Metric", ImGuiTableColumnFlags_WidthFixed, 102.f);
    ImGui::TableSetupColumn("Yaw", ImGuiTableColumnFlags_WidthFixed, 50.f);
    ImGui::TableSetupColumn("Recovery", ImGuiTableColumnFlags_WidthFixed, 86.f);
    ImGui::TableSetupColumn("By frame", ImGuiTableColumnFlags_WidthStretch);
    ImGui::TableHeadersRow();
    for (const auto& [field, label] : {std::pair{"missed","Missed"}, {"id_switch","ID changes"},
                                       {"false_positive","False +"}, {"track_gap","Gaps"}}) {
      ImGui::TableNextRow();
      ImGui::TableNextColumn();
      ImGui::TextUnformatted(label);
      ImGui::TableNextColumn();
      ImGui::Text("%d",before.at(field).get<int>());
      ImGui::TableNextColumn();
      ImGui::Text("%d",after.at(field).get<int>());
      ImGui::TableNextColumn();
      const auto origin = ImGui::GetCursorScreenPos();
      const float width = std::max(1.f,ImGui::GetContentRegionAvail().x);
      const float height = ImGui::GetTextLineHeight() + 3.f;
      const float step = width / dialog.frames;
      ImGui::InvisibleButton(field,{width,height});
      const int hover = ImGui::IsItemHovered()
        ? std::clamp(static_cast<int>((ImGui::GetIO().MousePos.x - origin.x) / step), 0, dialog.frames - 1) : -1;
      std::vector<int> changes(dialog.frames);
      std::vector<const Json*> examples(dialog.frames);
      for (const auto& item : after.at("changes")) {
        const auto index = item.at("frame").get<std::size_t>()-1;
        changes.at(index) = item.at("delta").value(field,0);
        if (item.contains("examples") && item.at("examples").contains(field))
          examples.at(index) = &item.at("examples").at(field);
      }
      for (int i = 0; i < dialog.frames; ++i) {
        const auto delta = changes[i];
        auto color = ImGui::GetColorU32(i+1 >= first && i+1 < end ? ImGuiCol_HeaderHovered : ImGuiCol_FrameBg);
        if (delta) color = delta < 0 ? IM_COL32(35,166,161,255) : IM_COL32(242,168,75,255);
        else if (examples[i]) color = IM_COL32(162,141,228,255);
        if (i == hover) color = ImGui::GetColorU32(ImGuiCol_CheckMark);
        const float x = origin.x + step*i;
        ImGui::GetWindowDrawList()->AddRectFilled({x,origin.y},
          {x+step-std::min(1.5f,step*.1f),origin.y+height}, color,1.f);
      }
      if (hover >= 0) {
        const bool clicked = ImGui::IsItemClicked();
        const auto* events = examples[hover];
        if (ImGui::BeginTooltip()) {
          ImGui::Text("Frame %d  ·  %s %s%d",hover+1,label,changes[hover]>0 ? "+" : "",changes[hover]);
          if (events) {
            if (!changes[hover]) ImGui::TextDisabled("Same count, different objects");
            for (const auto& row : *events)
              ImGui::Text("%s only  ·  %s  ·  %s to %s",row.at("source").get_ref<const std::string&>().c_str(),
                          row.at("category").get_ref<const std::string&>().c_str(),
                          row.at("previous_id").get_ref<const std::string&>().c_str(),
                          row.at("current_id").get_ref<const std::string&>().c_str());
          }
          ImGui::EndTooltip();
        }
        if (clicked) {
          dialog.change_frame = hover+1;
          dialog.selected_changes = events ? *events : Json{};
          if (events && !events->empty()) OpenRecoveredTrack(events->front(),false);
          else {
            try { ViewTracks("recovered","Yaw recovery",static_cast<std::size_t>(hover)); }
            catch (const std::exception& error) { dialog.error = error.what(); }
          }
        }
      }
    }
    ImGui::EndTable();
  }
  int index = 0;
  for (const auto& row : dialog.selected_changes) {
    ImGui::PushID(index++);
    ImGui::Text("%s only  ·  %s",row.at("source").get_ref<const std::string&>().c_str(),
                row.at("category").get_ref<const std::string&>().c_str());
    for (const bool previous : {true,false}) {
      const auto frame = previous ? row.at("previous_frame").get<int>() : dialog.change_frame;
      const auto button = std::string("Frame ") + std::to_string(frame) + "  ·  " +
                          row.at(previous ? "previous_id" : "current_id").get<std::string>();
      ImGui::SameLine();
      if (ImGui::SmallButton(button.c_str())) OpenRecoveredTrack(row,previous);
    }
    ImGui::PopID();
  }
  ImGui::TreePop();
}

void DrawAlignment(const Json& totals)
{
  if (!totals.contains("yaw") || !totals.at("yaw").contains("alignment")) return;
  const auto& a = totals.at("normal").at("alignment");
  const auto& b = totals.at("yaw").at("alignment");
  if (a.empty() || a.size() != dialog.indices.size() || b.size() != a.size()) return;
  if (!ImGui::TreeNode("Camera alignment")) return;
  const auto camera_label = [](const std::string& channel) { return channel == "all" ? "All cameras" : channel.c_str(); };
  ImGui::SetNextItemWidth(180.f);
  if (ImGui::BeginCombo("Inspect camera", camera_label(dialog.alignment_camera))) {
    for (const auto& channel : dialog.cameras) {
      if (ImGui::Selectable(camera_label(channel), dialog.alignment_camera == channel)) dialog.alignment_camera = channel;
    }
    ImGui::EndCombo();
  }
  const bool single = dialog.alignment_camera != "all";
  const bool paired = b.front().contains("paired_views");
  if (totals.at("yaw").contains("yaw_review") && !totals.contains("recovered")) {
    const auto& plan = totals.at("yaw").at("yaw_review");
    const auto reason = plan.value("reason", "");
    ImGui::TextWrapped("Yaw recovery skipped. %s", reason == "weak_evidence"
      ? "Image and LiDAR detections did not confirm the shift." : reason == "conflicting_steps"
      ? "Camera shifts disagree." : "No stable change with matching poses before and after.");
  }
  if (single && paired)
    ImGui::TextWrapped("Amber marks a camera exclusion or a lost detection pair. Select a frame to open this camera.");
  else if (!single)
    ImGui::TextWrapped("Amber marks a persistent shift across cameras. Gray means too few matches.");
  if (ImGui::BeginTable("##AlignmentTimeline", 2)) {
    ImGui::TableSetupColumn("Input", ImGuiTableColumnFlags_WidthFixed, 80.f);
    ImGui::TableSetupColumn("Frames", ImGuiTableColumnFlags_WidthStretch);
    for (const bool nominal : {true, false}) {
      const auto& trace = nominal ? a : b;
      const char* label = nominal ? "Normal" : "Yaw";
      ImGui::TableNextRow();
      ImGui::TableNextColumn();
      ImGui::TextUnformatted(label);
      ImGui::TableNextColumn();
      const auto start = ImGui::GetCursorScreenPos();
      const float width = std::max(1.f, ImGui::GetContentRegionAvail().x);
      const float height = ImGui::GetTextLineHeight() + 3.f;
      const float step = width / static_cast<float>(trace.size());
      ImGui::InvisibleButton(label, {width, height});
      const int hover = ImGui::IsItemHovered()
        ? std::clamp(static_cast<int>((ImGui::GetIO().MousePos.x - start.x) / step), 0, dialog.frames - 1) : -1;
      for (int i = 0; i < dialog.frames; ++i) {
        const auto& row = trace.at(i);
        const bool measured = row.at("horizontal_deg").is_number();
        const auto& views = row.at("views");
        const auto view = single ? views.find(dialog.alignment_camera) : views.end();
        const Json* matched = nullptr;
        if (single && paired) {
          const auto& pairs = b.at(i).at("paired_views");
          const auto camera_pair = pairs.find(dialog.alignment_camera);
          if (camera_pair != pairs.end()) matched = &*camera_pair;
        }
        const bool has_pairs = matched ? matched->value(nominal ? "normal" : "yaw", 0) > 0
          : single ? view != views.end() && view->value("scans", 0) >= 2 : measured;
        const bool warning = single ? !nominal && matched &&
          (matched->value("status", "") == "calibration" || matched->value("common", 0) < matched->value("normal", 0))
          : row.at("review").get<bool>();
        auto color = has_pairs ? IM_COL32(44, 122, 145, 255) : ImGui::GetColorU32(ImGuiCol_FrameBg);
        if (warning) color = IM_COL32(242, 168, 75, 255);
        if (i == hover) color = ImGui::GetColorU32(ImGuiCol_CheckMark);
        const float x = start.x + i * step;
        ImGui::GetWindowDrawList()->AddRectFilled({x, start.y}, {x + step - std::min(1.5f, .1f * step), start.y + height}, color, 1.f);
        if (i != hover) continue;
        const bool clicked = ImGui::IsItemClicked();
        if (ImGui::BeginTooltip()) {
          ImGui::Text("%s · Frame %d", label, i + 1);
          if (matched) {
            ImGui::Text("%s", dialog.alignment_camera.c_str());
            if (matched->value("status", "") == "calibration") ImGui::TextDisabled("Camera excluded from yaw replay");
            ImGui::Text("Detection pairs  %d normal  ·  %d yaw  ·  %d shared",
                        matched->at("normal").get<int>(), matched->at("yaw").get<int>(), matched->at("common").get<int>());
            if (matched->contains("horizontal_deg")) {
              ImGui::Text("Yaw minus normal  H %+.2f°  ·  V %+.2f°", matched->at("horizontal_deg").get<double>(),
                          matched->at("vertical_deg").get<double>());
              ImGui::Text("Shared-pair IoU  %.2f to %.2f", matched->at("normal_iou").get<double>(),
                          matched->at("yaw_iou").get<double>());
            }
          } else if (!single && measured)
            ImGui::Text("Horizontal offset  %+.2f°  ·  %zu cameras", row.at("horizontal_deg").get<double>(),
                        row.at("channels").get<std::size_t>());
          else if (!single) ImGui::TextDisabled("Too few views for a multi-camera check");
          for (const auto& [camera, item] : views.items()) {
            if (single && camera != dialog.alignment_camera) continue;
            if (item.at("scans").get<int>() < 2) continue;
            ImGui::Text("%s  %+.2f°  ·  %zu recent pairs", camera.c_str(), item.at("horizontal_deg").get<double>(),
                        item.at("pairs").get<std::size_t>());
          }
          ImGui::EndTooltip();
        }
        if (clicked) {
          try { ViewTracks(nominal ? "normal" : "yaw", label, static_cast<std::size_t>(i), nullptr,
                           single ? dialog.alignment_camera : ""); }
          catch (const std::exception& problem) { dialog.error = problem.what(); }
        }
      }
    }
    ImGui::EndTable();
  }
  ImGui::TreePop();
}

void DrawResults()
{
  const auto& totals = dialog.result.at("totals");
  const bool tracked = totals.contains("lidar");
  ImGui::SeparatorText("Scene totals");
  ImGui::TextWrapped("%s", dialog.result.at("model").get_ref<const std::string&>().c_str());
  const bool offline = tracked && dialog.result.value("offline_refinement", false);
  if (offline)
    ImGui::TextWrapped("Offline tracking uses later frames. Hover Joined for details.");
  const bool appearance = tracked && dialog.result.value("provenance", Json::object()).contains("appearance_sha256");
  const bool vehicle_link = tracked && dialog.result.value("provenance", Json::object()).contains("vehicle_link_sha256");
  if (appearance) {
    const auto& provenance = dialog.result.at("provenance");
    ImGui::TextDisabled("OSNet · %zu crops · %.1f s preprocessing",
                        provenance.at("appearance_crops").get<std::size_t>(),
                        provenance.at("appearance_preparation_ms").get<double>() / 1000.);
  }
  if (dialog.result.value("previous_sweep", false)) {
    const auto& pairs = dialog.result.at("provenance").at("scan_pairs");
    ImGui::TextDisabled("Prior scan · %zu pairs · %zu cached · %zu fusion track updates",
                        pairs.at("pairs").get<std::size_t>(), pairs.at("cache_hits").get<std::size_t>(),
                        totals.at("normal").at("pair_updates").get<std::size_t>());
    if (pairs.contains("keyframes") && pairs.contains("keyframe_cache_hits")) {
      ImGui::SetItemTooltip("Shared with Driving · %zu/%zu current scans and %zu/%zu scan pairs reused.\n"
                            "Only unmatched vehicles can start tracks from a second pass.",
                            pairs.at("keyframe_cache_hits").get<std::size_t>(), pairs.at("keyframes").get<std::size_t>(),
                            pairs.at("cache_hits").get<std::size_t>(), pairs.at("pairs").get<std::size_t>());
    } else {
      ImGui::SetItemTooltip("Updates using the second detector pass. Only unmatched vehicles can start new tracks.");
    }
  }
  const bool detail = tracked && dialog.result.value("pedestrian_detail", false);
  if (detail) {
    const auto& summary = totals.at("normal").at("detail");
    ImGui::TextDisabled("Pedestrian detail · %zu crops · %zu detections · %zu linked to tracks",
                        summary.at("tiles").get<std::size_t>(), summary.at("detections").get<std::size_t>(),
                        summary.at("matched").get<std::size_t>());
    if (ImGui::IsItemHovered() && ImGui::BeginTooltip()) {
      ImGui::Text("Crops replaced %zu predicted positions with measurements.", summary.at("measured").get<std::size_t>());
      if (summary.value("extended", 0u))
        ImGui::Text("Track starts and ends gained %zu measured hits from all views.",
                    summary.at("extended").get<std::size_t>());
      if (summary.contains("neighbors")) {
        const auto& pairs = summary.at("neighbors");
        ImGui::Text("Close pairs · %zu more detections · %zu linked · %zu predictions replaced",
                    pairs.at("detections").get<std::size_t>(), pairs.at("matched").get<std::size_t>(),
                    pairs.at("measured").get<std::size_t>());
      }
      ImGui::EndTooltip();
    }
  }
  const bool recovery = tracked && dialog.result.value("frustum_recovery", false);
  if (ImGui::BeginTable("Replay results", tracked ? 7 + int(recovery) + int(appearance) + int(vehicle_link) + int(offline) : 3, ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingStretchSame)) {
    ImGui::TableSetupColumn("Input", ImGuiTableColumnFlags_WidthStretch, 1.7f);
    ImGui::TableSetupColumn("Missed");
    ImGui::TableSetupColumn("ID changes", ImGuiTableColumnFlags_WidthStretch, 1.35f);
    if (tracked) {
      ImGui::TableSetupColumn("False +");
      ImGui::TableSetupColumn("Gaps");
      if (recovery) ImGui::TableSetupColumn("Added");
      if (appearance) ImGui::TableSetupColumn("Re-linked");
      if (vehicle_link) ImGui::TableSetupColumn("Vehicle IDs");
      if (offline) ImGui::TableSetupColumn("Joined");
      ImGui::TableSetupColumn("p95 ms");
      ImGui::TableSetupColumn("Tracks");
    }
    ImGui::TableHeadersRow();
    for (const auto& [key, label] : {std::pair{"lidar", "LiDAR only"}, {"confirmed", "Camera check"},
        {"normal", tracked ? "Fusion" : "Normal"}, {"dropout", "Camera dropout"}, {"yaw", "Yaw"}, {"delay", "Delay"},
        {"lidar_dropout", "LiDAR dropout"}, {"ground_recovery", "Ground recovery"}}) {
      if (!totals.contains(key)) continue;
      const auto& row = totals.at(key);
      ImGui::TableNextColumn();
      ImGui::TextUnformatted(label);
      ImGui::TableNextColumn();
      ImGui::Text("%zu", row.at("missed").get<std::size_t>());
      if (row.contains("temporal_detections"))
        ImGui::SetItemTooltip("Missed detections within 30 m.\n"
                              "%zu weak pedestrian observations retained using nearby frames. Some may be false positives.",
                              row.at("temporal_detections").get<std::size_t>());
      ImGui::TableNextColumn();
      ImGui::Text("%zu", row.at("id_switch").get<std::size_t>());
      if (!tracked) continue;
      ImGui::TableNextColumn();
      ImGui::Text("%zu", row.at("false_positive").get<std::size_t>());
      if (row.contains("static_candidates_rejected"))
        ImGui::SetItemTooltip("%zu recurring candidates removed before tracking, including low-score updates.\n"
                              "%zu tracks excluded after surface review. Check for stationary people in Driving.",
                              row.at("static_candidates_rejected").get<std::size_t>(),
                              row.contains("surface_review") ? row.at("surface_review").size() : std::size_t{});
      ImGui::TableNextColumn();
      ImGui::Text("%zu", row.at("track_gap").get<std::size_t>());
      if (recovery) {
        ImGui::TableNextColumn();
        if (std::string_view(key) == "confirmed" || std::string_view(key) == "lidar") ImGui::TextDisabled("—");
        else {
          const auto recovered = row.value("recovered_boxes", std::size_t{});
          const auto crops = row.contains("detail") ? row.at("detail").at("detections").get<std::size_t>() : 0u;
          ImGui::Text("%zu", recovered + crops);
          if (detail)
            ImGui::SetItemTooltip("%zu camera-guided boxes and %zu high-resolution pedestrian detections.",
                                  recovered, crops);
          else if (dialog.result.value("sparse_recovery", false))
            ImGui::SetItemTooltip("Includes %zu of %zu sparse candidates. Added boxes can include false positives.",
                                  row.at("sparse_accepted").get<std::size_t>(),
                                  row.at("sparse_candidates").get<std::size_t>());
          else ImGui::SetItemTooltip("Extra 3D boxes from camera detections and LiDAR returns, including false positives.");
        }
      }
      if (appearance) {
        ImGui::TableNextColumn();
        if (std::string_view(key) == "lidar") ImGui::TextDisabled("—");
        else {
          ImGui::Text("%zu", row.at("appearance_links").get<std::size_t>());
          ImGui::SetItemTooltip("Pedestrian IDs restored after motion matching. Check the ID changes for errors.");
        }
      }
      if (vehicle_link) {
        ImGui::TableNextColumn();
        if (std::string_view(key) == "lidar") ImGui::TextDisabled("—");
        else {
          ImGui::Text("%zu", row.value("vehicle_appearance_links", std::size_t{}));
          ImGui::SetItemTooltip("Vehicle identities restored with a new LiDAR detection and matching appearance.");
        }
      }
      if (offline) {
        ImGui::TableNextColumn();
        ImGui::Text("%zu", row.at("joined").get<std::size_t>());
        const auto gaps = row.value("pedestrian_gaps", Json::object());
        const auto headings = row.value("heading_review", Json::object());
        ImGui::SetItemTooltip("Joined ID pairs in the full scene.\n"
                              "%zu vehicle classifications revised before joining\n"
                              "%zu heading flips corrected · %zu sections left undecided\n"
                              "%zu first observations restored · %zu vehicle gaps filled (frames)\n"
                              "Pedestrians · %zu missing positions filled · %zu predictions corrected\n"
                              "%zu short tracks discarded · %zu pedestrian speeds refined\n"
                              "%.0f ms offline pass",
                              row.contains("vehicle_review") ? row.at("vehicle_review").size() : std::size_t{},
                              headings.value("flipped", std::size_t{}), headings.value("undecided", std::size_t{}),
                              row.at("backfilled").get<std::size_t>(), row.at("interpolated").get<std::size_t>(),
                              gaps.value("added", std::size_t{}), gaps.value("corrected", std::size_t{}),
                              row.at("discarded").get<std::size_t>(), row.value("pedestrian_velocities", std::size_t{}),
                              row.at("refinement_ms").get<double>());
      }
      ImGui::TableNextColumn();
      ImGui::Text("%.1f", row.at("replay_p95_ms").get<double>());
      ImGui::SetItemTooltip("Fusion and tracking per keyframe. Excludes the offline pass, feature extraction, detection and file I/O.");
      ImGui::TableNextColumn();
      if (std::string_view(key) == "confirmed" || std::string_view(key) == "lidar") continue;
      ImGui::PushID(key);
      if (ImGui::SmallButton("View")) {
        try { ViewTracks(key, label, dialog.first - 1); }
        catch (const std::exception& error) { dialog.error = error.what(); }
      }
      ImGui::PopID();
    }
    ImGui::EndTable();
  }
  if (tracked) {
    ImGui::TextWrapped("Fusion uses LiDAR-only as A. The other comparisons use Fusion as A. p95 excludes inference.");
  }
  const auto count = dialog.result.at("cases").size();
  if (tracked) DrawReacquisition(totals);
  if (tracked) DrawGroundRecovery(totals);
  if (tracked) DrawYawRecovery(totals);
  if (tracked) DrawAlignment(totals);
  if (tracked) DrawVelocityReview(totals);
  if (tracked && count) DrawRegressionTimeline();
  if (!count) ImGui::TextDisabled("No frame-level regressions.");
  else {
    ImGui::Text("%zu regressions by frame, input and metric", count);
    if (PrimaryAction("Open in Failure review")) {
      OpenFailureReview(dialog.report);
    }
  }
}
}

bool CanRunSensorFaultAB(const PreparedSession& session, std::size_t frame)
{
  const auto& capture = session.frames.at(frame);
  std::error_code error;
  return capture.dataset == "nuscenes" && !capture.cameras.empty() && capture.world_from_ego &&
    capture.world_from_lidar && fs::is_regular_file(SessionLabelDirectory(capture,
      session.manifest.parent_path() / "labels") / "scene.json", error);
}

void OpenSensorFaultAB(std::shared_ptr<const PreparedSession> session, std::size_t frame,
                       SensorFaultPreset preset)
{
  if (!dialog.running) {
    auto next = SceneDialog(session, session->frames.at(frame).scene);
    const auto position = std::find(next.indices.begin(), next.indices.end(), frame);
    if (position != next.indices.end()) next.first = static_cast<int>(position - next.indices.begin()) + 1;
    if (next.first == 1 && next.frames >= 5) next.first = next.frames / 3 + 1;
    next.count = std::min(4, next.frames - next.first + 1);
    try {
      const auto installed = lidar_viewer::LearnedDetector::ModelInstallations(lidar_viewer::ProjectResourcePath("python"));
      const auto tiny = installed.find("tiny");
      next.tiny = tiny != installed.end() && tiny->second != lidar_viewer::DetectorModelInstallation::Missing;
      const auto source = session->manifest.parent_path() / "import.json";
      if (next.tiny && fs::is_regular_file(source)) {
        next.pipeline = 1;
        std::ifstream input(source);
        if (input) {
          const auto metadata = Json::parse(input, nullptr, false);
          next.mini = metadata.is_object() && metadata.contains("type") && metadata["type"] == "NuScenesImport" &&
                      metadata.contains("source") && metadata["source"].contains("release") &&
                      metadata["source"]["release"] == "v1.0-mini";
          if (next.mini || preset != SensorFaultPreset::Auto) {
            next.tracker = preset == SensorFaultPreset::Auto ? 3 : preset == SensorFaultPreset::MiniVehicle ? 5 : 4;
            next.recovery = preset == SensorFaultPreset::Detail ? 4 : preset == SensorFaultPreset::TwoSweep ? 3 : 2;
          }
        }
      }
    } catch (const std::exception& error) { next.error = error.what(); }
    dialog = std::move(next);
  }
  dialog.show = true;
}

void OpenSavedSensorFaultAB(const SavedComparison& comparison)
{
  if (dialog.running) throw std::runtime_error("A sensor replay is still running.");
  auto result = ReadSavedComparison(comparison);
  auto next = SceneDialog(comparison.session, comparison.scene);
  if (result.at("frames") != next.frames)
    throw std::runtime_error("The saved comparison does not match the selected scene.");
  next.report = comparison.report;
  next.first = static_cast<int>(comparison.first);
  next.count = static_cast<int>(comparison.length);
  if (std::find(next.cameras.begin(), next.cameras.end(), comparison.camera) != next.cameras.end())
    next.alignment_camera = comparison.camera;
  next.result = std::move(result);
  next.saved = next.show = true;
  dialog = std::move(next);
}

void DrawSensorFaultAB(const fs::path& directory)
{
  if (directory.empty() || !dialog.session) return;
  if (auto file = picker.Poll()) {
    if (!file->error.empty()) dialog.error = file->error;
    if (!file->path.empty()) {
      (dialog.choosing_fusion ? dialog.fusion_json : dialog.lidar_json) = file->path;
      dialog.result = nullptr;
      dialog.error.clear();
    }
  }
  try { Poll(); }
  catch (const std::exception& problem) { dialog.error = problem.what(); }
  if (std::exchange(dialog.show, false)) OpenWorkspacePage(Title);
  if (!BeginWorkspacePage(Title)) return;
  if (dialog.saved) {
    ImGui::Text("%s  ·  %s  ·  %s  ·  Fault frames %d–%d", dialog.scene.c_str(),
                dialog.report.parent_path().parent_path().filename().u8string().c_str(),
                dialog.result.at("camera").get_ref<const std::string&>().c_str(),
                dialog.first, dialog.first + dialog.count - 1);
    DrawResults();
    if (!dialog.error.empty()) ImGui::TextWrapped("%s", dialog.error.c_str());
    EndWorkspacePage();
    return;
  }
  const bool columns = ImGui::GetContentRegionAvail().x >= 1180.f &&
    ImGui::BeginTable("Fault comparison", 2, ImGuiTableFlags_BordersInnerV);
  if (columns) {
    ImGui::TableSetupColumn("Settings", ImGuiTableColumnFlags_WidthFixed, 485.f);
    ImGui::TableSetupColumn("Comparison", ImGuiTableColumnFlags_WidthStretch);
    ImGui::TableNextColumn();
  }
  ImGui::Text("%s · %d keyframes", dialog.scene.c_str(), dialog.frames);
  ImGui::TextWrapped("Cars and pedestrians within 30 m. Each fault runs separately over the same keyframes.");
  ImGui::BeginDisabled(dialog.running || picker.Active());
  ImGui::SetNextItemWidth(332.f);
  if (ImGui::Combo("Pipeline", &dialog.pipeline,
                   "Camera + LiDAR depth (KF)\0Adaptive 3D (CenterPoint + YOLOX)\0Paired 3D (BEVFusion / nuScenes JSON)\0")) {
    dialog.tracker = dialog.pipeline == 2 ? 1 : dialog.mini ? 3 : 0;
    dialog.result = nullptr;
    dialog.error.clear();
  }
  if (dialog.pipeline) {
    ImGui::SetNextItemWidth(190.f);
    const char* trackers = dialog.pipeline == 1
        ? "Motion-aware\0Baseline\0Motion + OSNet\0Mini tuned\0Mini offline\0Mini + vehicle re-ID\0"
        : "Motion-aware\0Baseline\0Motion + OSNet\0Mini tuned\0Mini offline\0";
    if (ImGui::Combo("Tracker", &dialog.tracker, trackers))
      dialog.result = nullptr;
    ImGui::SetItemTooltip("Motion-aware uses vehicle heading, one-to-one camera matching and track confidence over time.\n"
                          "Motion + OSNet also checks appearance for unmatched pedestrians.\n"
                          "Mini tuned uses motion and matching parameters selected on eight nuScenes Mini training scenes.");
    if (dialog.tracker == 4)
      ImGui::TextWrapped("Recorded scenes only. Uses later frames to reconnect IDs and fill short gaps.");
    if (dialog.tracker == 2)
      ImGui::TextWrapped("Experimental pedestrian re-linking. Downloads 0.9 MB on first use.");
    if (dialog.tracker == 5)
      ImGui::TextWrapped("Checks unmatched vehicle detections against earlier views and LiDAR motion.");
  }
  if (dialog.pipeline == 1) {
    ImGui::SetNextItemWidth(222.f);
    if (dialog.tracker != 4 && dialog.recovery == 4) dialog.recovery = 3;
    if (dialog.tracker != 3 && dialog.tracker != 4 && dialog.recovery == 3) dialog.recovery = 2;
    const auto* recovery = dialog.tracker == 4
        ? "Off\0Camera-guided\0Camera + sparse LiDAR\0Sparse + prior scan\0Prior scan + detail\0"
        : dialog.tracker == 3
        ? "Off\0Camera-guided\0Camera + sparse LiDAR\0Sparse + prior scan\0"
        : "Off\0Camera-guided\0Camera + sparse LiDAR\0";
    if (ImGui::Combo("Recovery", &dialog.recovery, recovery))
      dialog.result = nullptr;
    ImGui::SetItemTooltip("Camera-guided fits missed cars and pedestrians to LiDAR returns.\n"
                          "Sparse recovery also checks small clusters against the current view and previous scan.");
    if (dialog.recovery == 4)
      ImGui::TextWrapped("Adds up to two original-resolution pedestrian crops per frame after two-scan tracking.");
    else if (dialog.recovery == 3)
      ImGui::TextWrapped("Runs CenterPoint twice. Requires original nuScenes sweeps. Both LiDAR and fusion use the previous scan.");
    if (CanCompareGround()) {
      if (ImGui::Checkbox("Compare ground recovery", &dialog.ground_recovery)) dialog.result = nullptr;
      ImGui::SetItemTooltip("Add a Patchwork++ pass for unmatched pedestrian detections.");
    }
  }
  if (dialog.pipeline == 1 && !dialog.tiny) ImGui::TextWrapped("Install CenterPoint tiny under LiDAR > Objects.");
  if (dialog.pipeline == 2) {
    DrawPredictionFile("LiDAR JSON…", false);
    DrawPredictionFile("Fusion JSON…", true);
    ImGui::TextWrapped("Changed inputs invalidate paired predictions. The tracker then uses LiDAR alone.");
  }
  const auto previous = std::make_tuple(dialog.camera, dialog.first, dialog.count, dialog.yaw, dialog.delay);
  ImGui::SetNextItemWidth(190.f);
  const auto camera_label = [](const std::string& channel) { return channel == "all" ? "All cameras" : channel.c_str(); };
  if (ImGui::BeginCombo("Camera", camera_label(dialog.cameras.at(dialog.camera)))) {
    for (std::size_t i = 0; i < dialog.cameras.size(); ++i)
      if (ImGui::Selectable(camera_label(dialog.cameras[i]), i == static_cast<std::size_t>(dialog.camera)))
        dialog.camera = static_cast<int>(i);
    ImGui::EndCombo();
  }
  ImGui::SetNextItemWidth(190.f);
  ImGui::InputInt("First fault frame", &dialog.first);
  dialog.first = std::clamp(dialog.first, 1, std::max(1, dialog.frames));
  ImGui::SetNextItemWidth(190.f);
  ImGui::InputInt("Fault length (frames)", &dialog.count);
  dialog.count = std::clamp(dialog.count, 1, std::max(1, dialog.frames - dialog.first + 1));
  ImGui::SetNextItemWidth(190.f);
  ImGui::SliderFloat("Calibration yaw (°)", &dialog.yaw, -15.f, 15.f, "%+.1f", ImGuiSliderFlags_AlwaysClamp);
  if (dialog.pipeline) {
    ImGui::SetNextItemWidth(190.f);
    ImGui::SliderInt("Camera delay (ms)", &dialog.delay, 1, 2000, "%d", ImGuiSliderFlags_AlwaysClamp);
    ImGui::TextWrapped("Reject cameras arriving over 100 ms after LiDAR or rotated over 1° from recorded calibration.");
  }
  if (CanDropLidar() && ImGui::Checkbox("Include LiDAR dropout", &dialog.lidar_dropout))
    dialog.result = nullptr;
  if (CanDropLidar())
    ImGui::SetItemTooltip("Withhold the selected LiDAR scans while keeping the recorded camera stream.");
  if (previous != std::make_tuple(dialog.camera, dialog.first, dialog.count, dialog.yaw, dialog.delay))
    dialog.result = nullptr;
  const bool ready = dialog.pipeline == 0 || (dialog.pipeline == 1 && dialog.tiny) ||
                     (dialog.pipeline == 2 && !dialog.lidar_json.empty() && !dialog.fusion_json.empty());
  ImGui::BeginDisabled(dialog.yaw == 0.f || !ready);
  if (ImGui::Button("Run comparison")) {
    try { Start(directory); }
    catch (const std::exception& problem) { dialog.error = problem.what(); }
  }
  ImGui::EndDisabled();
  ImGui::EndDisabled();
  if (columns) ImGui::TableNextColumn();
  if (dialog.running) {
    ImGui::SeparatorText("Running comparison");
    ImGui::BeginDisabled(dialog.cancelled);
    if (ImGui::Button("Cancel")) { dialog.cancelled = true; worker.Cancel(); }
    ImGui::EndDisabled();
    DrawProgress();
  } else if (dialog.cancelled) {
    ImGui::TextDisabled("Comparison cancelled.");
  } else if (!dialog.result.is_null()) {
    DrawResults();
  }
  if (!dialog.error.empty()) ImGui::TextWrapped("%s", dialog.error.c_str());
  if (!dialog.running && dialog.result.is_null() && dialog.error.empty()) {
    ImGui::SeparatorText("Comparison plan");
    ImGui::Text("Scene frames %d–%d of %d", dialog.first, dialog.first + dialog.count - 1, dialog.frames);
    const auto start = ImGui::GetCursorScreenPos();
    const float width = ImGui::GetContentRegionAvail().x;
    const float step = width / std::max(1, dialog.frames);
    auto* draw = ImGui::GetWindowDrawList();
    for (int i = 0; i < dialog.frames; ++i) {
      const bool fault = i >= dialog.first - 1 && i < dialog.first - 1 + dialog.count;
      draw->AddRectFilled({start.x + i * step, start.y}, {start.x + (i + 1) * step - std::min(2.f, step * .1f), start.y + 22.f},
                          fault ? IM_COL32(244, 174, 74, 255) : IM_COL32(49, 139, 161, 255), 2.f);
    }
    ImGui::Dummy({width, 27.f});
    ImGui::TextWrapped("Orange marks the fault window. Review also checks later frames for ID changes.");
    ImGui::BulletText("Camera dropout · %s", camera_label(dialog.cameras.at(dialog.camera)));
    ImGui::BulletText("Calibration yaw · %+.1f°", dialog.yaw);
    if (dialog.pipeline) ImGui::BulletText("Camera delay · %d ms", dialog.delay);
    if (CanDropLidar() && dialog.lidar_dropout) ImGui::BulletText("LiDAR dropout · camera stream intact");
    if (CanCompareGround() && dialog.ground_recovery) ImGui::BulletText("Ground recovery · entire scene");
    if (ImGui::Button("Review saved failures")) OpenFailureReview();
  }
  if (columns) ImGui::EndTable();
  EndWorkspacePage();
}
}
