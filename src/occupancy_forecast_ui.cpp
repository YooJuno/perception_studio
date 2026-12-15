#include "occupancy_forecast_ui.hpp"
#include "fusion_report_job.hpp"
#include "mapping_canvas.hpp"
#include "perception/session.hpp"
#include "scene.hpp"

#include <imgui.h>
#include <lidar_viewer/file_dialog.hpp>
#include <nlohmann/json.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace perception {
namespace {
namespace fs = std::filesystem;
using nlohmann::json;
constexpr auto kTitle = "Occupancy forecast";
constexpr std::array<const char*, 4> kMethod{"ego_persistence", "world_persistence", "history_fusion", "track_motion"};
constexpr std::array<const char*, 4> kLabel{"Ego-frame copy", "World-frame copy", "Four-frame history", "Measured track motion"};
constexpr const char* kStress[][2] = {
  {"clean", "Clean history"}, {"dropout_current_easy", "Current dropout · easy"},
  {"dropout_current_mid", "Current dropout · mid"}, {"dropout_current_hard", "Current dropout · hard"},
  {"dropout_recent_hard", "Recent-burst dropout · hard"}, {"dropout_history_hard", "History dropout · hard"},
  {"misalignment_mid", "History pose drift · mid"}, {"misalignment_hard", "History pose drift · hard"},
};
constexpr std::array<const char*, 4> kLearned{"persistence", "recorded_motion", "constant_velocity", "recorded"};
constexpr std::array<const char*, 4> kLearnedLabels{"World persistence", "LO-World · Recorded motion",
                                                  "LO-World · Constant velocity", "Recorded future"};
enum class Pick { Report, Labels, Tracks, RawMini };
enum class Study { Forecast, Stress, Learned };

FusionReportJob worker;
lidar_viewer::TrainingJob label_worker;
lidar_viewer::FileDialog picker;
std::unique_ptr<studio::render::Renderer> renderer;
studio::render::Texture image;
json report;
fs::path root, labels, pending_labels, raw_mini;
std::vector<fs::path> tracks;
std::vector<std::string> report_scenes;
std::string input_scene, error;
int scene{}, horizon = 3, stress_choice = 3, learned_step = 5, lidar_choice = 1, inspected_pose = -1;
bool show{}, dirty{}, lidar_display{};
Study study = Study::Forecast;
lidar_viewer::mapping_ui::MapView lidar_view;
std::array<std::vector<Vec3>, 4> lidar_clouds;
std::string cached_lidar_scene;
Pick picking = Pick::Report;

void PrepareLabels(const fs::path& datasets, const fs::path& raw)
{
  const auto script = fs::u8path(PERCEPTION_TOOLS) / "occ3d_inputs.py";
#ifdef _WIN32
  const auto* configured = _wgetenv(L"VISION_STUDIO_PYTHON");
#else
  const auto* configured = std::getenv("VISION_STUDIO_PYTHON");
#endif
  const auto python = configured && *configured ? fs::path(configured) : fs::u8path(PERCEPTION_PYTHON);
  fs::create_directories(datasets);
  const auto destination = datasets / "occ3d-mini";
  label_worker.StartCommand({python.u8string(), "-u", script.u8string(), "install", "--source",
    (datasets / "occ3d-source").u8string(), "--dataset-root", raw.u8string(), "--output", destination.u8string()},
    datasets / "occ3d-install.log");
  pending_labels = destination;
}

void Poll()
{
  if (const auto picked = picker.Poll()) {
    if (!picked->error.empty()) throw std::runtime_error(picked->error);
    if (!picked->path.empty()) {
      if (picking == Pick::Report) OpenOccupancyForecast(picked->path);
      else if (picking == Pick::Labels) labels = picked->path;
      else if (picking == Pick::RawMini) raw_mini = picked->path;
      else if (std::find(tracks.begin(), tracks.end(), picked->path) == tracks.end()) tracks.push_back(picked->path);
    }
  }
  if (auto result = worker.Poll()) OpenOccupancyForecast(*result);
  if (!pending_labels.empty()) {
    const bool cancelled = label_worker.Stopping();
    label_worker.Poll();
    if (!label_worker.Running()) {
      const auto complete = std::exchange(pending_labels, {});
      if (!cancelled && label_worker.ExitCode().value_or(1) == 0 && fs::is_regular_file(complete / "provenance.json")) {
        labels = complete;
        error.clear();
      } else if (!cancelled) {
        throw std::runtime_error(label_worker.LogTail(720));
      }
    }
  }
}

void UploadPreview(const json& file)
{
  if (!renderer) renderer = studio::render::CreateOpenGLRenderer();
  image = {};
  const auto relative = fs::u8path(file.get<std::string>());
  if (relative != relative.filename() || relative.extension() != ".png" || fs::file_size(root / relative) > 4 * 1024 * 1024)
    throw std::runtime_error("Invalid occupancy forecast preview");
  std::ifstream input(root / relative, std::ios::binary);
  const std::vector<unsigned char> bytes{std::istreambuf_iterator<char>(input), {}};
  const auto decoded = cv::imdecode(bytes, cv::IMREAD_COLOR);
  if (decoded.empty()) throw std::runtime_error("Cannot read the occupancy forecast preview");
  cv::Mat rgba;
  cv::cvtColor(decoded, rgba, cv::COLOR_BGR2RGBA);
  image = renderer->UploadImage({rgba.datastart, rgba.dataend}, rgba.cols, rgba.rows);
}

void Upload()
{
  image = {};
  for (const auto& item : report.at("trials")) {
    if (!item.contains("preview") || item.at("scene") != report_scenes[scene] || item.at("horizon_s") != horizon) continue;
    UploadPreview(item.at("preview"));
    return;
  }
}

void PrintStressPercent(const json& value)
{
  if (value.is_number()) ImGui::Text("%.2f%%", value.get<double>());
  else ImGui::TextDisabled("–");
}

void Metric(const json& row, const char* key)
{
  const auto value = row.find(key);
  if (value != row.end() && value->is_number()) ImGui::Text("%.1f%%", 100. * value->get<double>());
  else ImGui::TextDisabled("–");
}

void DrawStress()
{
  const auto& scores = report.at("scores");
  const auto& examples = report.at("examples");
  const auto& clean = scores.at("clean").at("horizons").at(5).at("iou");
  ImGui::TextDisabled("OccStress on Occ3D Mini · %zu anchors · Original dropout, pose drift and scoring",
                      report.at("anchors").size());
  if (ImGui::BeginTable("Occupancy robustness metrics", 6, ImGuiTableFlags_SizingStretchProp | ImGuiTableFlags_RowBg)) {
    ImGui::TableSetupColumn("Condition", ImGuiTableColumnFlags_WidthStretch, 2.4f);
    for (const auto* label : {"1 s IoU", "2 s IoU", "3 s IoU", "Mean mIoU", "3 s change"}) ImGui::TableSetupColumn(label);
    ImGui::TableHeadersRow();
    for (int i = 0; i < static_cast<int>(std::size(kStress)); ++i) {
      if (!scores.contains(kStress[i][0])) continue;
      const auto& score = scores.at(kStress[i][0]);
      ImGui::TableNextColumn();
      if (!i) ImGui::TextUnformatted(kStress[i][1]);
      else if (ImGui::Selectable(kStress[i][1], stress_choice == i, ImGuiSelectableFlags_SpanAllColumns)) {
        stress_choice = i;
        dirty = true;
      }
      for (int step : {1, 3, 5}) { ImGui::TableNextColumn(); PrintStressPercent(score.at("horizons").at(step).at("iou")); }
      ImGui::TableNextColumn(); PrintStressPercent(score.at("paper_1_2_3s").at("miou"));
      ImGui::TableNextColumn();
      const auto& value = score.at("horizons").at(5).at("iou");
      if (value.is_number() && clean.is_number()) ImGui::Text("%+.2f pp", value.get<double>() - clean.get<double>());
      else ImGui::TextDisabled("–");
    }
    ImGui::EndTable();
  }
  const auto test = kStress[stress_choice][0];
  if (!examples.contains(test)) return;
  const auto& example = examples.at(test);
  ImGui::TextDisabled("%s · 3 s ahead · %.1f%% known voxels",
    example.at("scene").get_ref<const std::string&>().c_str(), scores.at(test).at("coverage").at(5).get<double>() * 100.);
  if (std::exchange(dirty, false)) UploadPreview(example.at("preview"));
  if (!image.handle) return;
  const auto room = ImGui::GetContentRegionAvail();
  const float scale = std::min(room.x / image.width, std::max(160.f, room.y - ImGui::GetFrameHeightWithSpacing()) / image.height);
  if (ImGui::BeginTable("Stress preview labels", 3, ImGuiTableFlags_SizingStretchSame, {image.width * scale, 0.f})) {
    for (const auto* label : {"Clean forecast", kStress[stress_choice][1], "Recorded future occupancy"}) {
      ImGui::TableNextColumn(); ImGui::TextUnformatted(label);
    }
    ImGui::EndTable();
  }
  ImGui::Image(ImTextureID(image.handle), {image.width * scale, image.height * scale});
}

void DrawLearnedLidar(const json& trial)
{
  const auto& scene_name = trial.at("scene").get_ref<const std::string&>();
  if (cached_lidar_scene != scene_name) {
    const auto& files = trial.at("lidar_files");
    std::array<std::vector<Vec3>, 4> loaded;
    for (std::size_t i = 0; i < loaded.size(); ++i) {
      const auto relative = fs::u8path(files.at(kLearned[i]).get<std::string>());
      if (relative != relative.filename() || relative.extension() != ".bin" || fs::file_size(root / relative) > 20'000'000)
        throw std::runtime_error("Invalid LO-World LiDAR cloud");
      const auto frame = LoadFramePoints({root / relative, InputFormat::KittiXyzi});
      const auto stride = std::max<std::size_t>(1, (frame.points.size() + 15999) / 16000);
      for (std::size_t j = 0; j < frame.points.size(); j += stride) {
        const auto& p = frame.points[j];
        loaded[i].push_back({p.x, p.y, p.z});
      }
    }
    lidar_clouds = std::move(loaded);
    lidar_view.Fit(lidar_clouds.back());
    cached_lidar_scene = scene_name;
  }
  ImGui::SetNextItemWidth(290.f);
  ImGui::Combo("Point cloud", &lidar_choice, kLearnedLabels.data(), static_cast<int>(kLearnedLabels.size()));
  ImGui::SameLine();
  if (ImGui::SmallButton("Fit view")) lidar_view.Fit(lidar_clouds.back());
  ImGui::SameLine();
  ImGui::Checkbox("Top view", &lidar_view.top);
  const lidar_viewer::mapping::MethodResult geometry{lidar_viewer::mapping::Method::Gicp, {}, {}};
  lidar_viewer::mapping_ui::DrawMap(lidar_view, geometry, geometry, {}, lidar_clouds.at(lidar_choice),
                                    false, 0, 0, inspected_pose, 1.f);
}

void DrawLearned()
{
  ImGui::TextDisabled("LO-World 6-frame checkpoint · %zu recorded anchors · CPU", report.at("anchors").size());
  ImGui::SetNextItemWidth(155.f);
  if (ImGui::BeginCombo("Scene", report_scenes.at(scene).c_str())) {
    for (std::size_t i = 0; i < report_scenes.size(); ++i) {
      if (ImGui::Selectable(report_scenes[i].c_str(), static_cast<int>(i) == scene)) {
        scene = static_cast<int>(i);
        dirty = true;
      }
    }
    ImGui::EndCombo();
  }
  ImGui::SameLine();
  ImGui::SetNextItemWidth(110.f);
  ImGui::Combo("Score horizon", &learned_step, "0.5 s\0" "1 s\0" "1.5 s\0" "2 s\0" "2.5 s\0" "3 s\0");
  if (ImGui::BeginTable("Learned occupancy scores", 4, ImGuiTableFlags_SizingStretchProp | ImGuiTableFlags_RowBg)) {
    ImGui::TableSetupColumn("Method", ImGuiTableColumnFlags_WidthStretch, 2.f);
    for (const auto* label : {"Voxel IoU", "Semantic mIoU", "LiDAR Chamfer (m²)"}) ImGui::TableSetupColumn(label);
    ImGui::TableHeadersRow();
    for (std::size_t i = 0; i < 3; ++i) {
      const auto& score = report.at("summary").at(kLearned[i]).at(learned_step);
      ImGui::TableNextColumn(); ImGui::TextUnformatted(kLearnedLabels[i]);
      ImGui::TableNextColumn(); Metric(score, "voxel_iou");
      ImGui::TableNextColumn(); Metric(score, "semantic_miou");
      ImGui::TableNextColumn();
      const auto& distance = score.at("lidar_chamfer_m2");
      if (distance.is_number()) ImGui::Text("%.3f", distance.get<double>());
      else ImGui::TextDisabled("–");
    }
    ImGui::EndTable();
  }
  const auto& trials = report.at("trials");
  const auto row = std::find_if(trials.begin(), trials.end(), [&](const json& trial) {
    return trial.contains("preview") && trial.at("scene") == report_scenes.at(scene);
  });
  if (row == trials.end()) return;
  ImGui::TextDisabled("3 s preview · All clouds in the recorded future LiDAR frame");
  if (ImGui::RadioButton("Occupancy", !lidar_display)) lidar_display = false;
  ImGui::SameLine();
  if (ImGui::RadioButton("LiDAR", lidar_display)) lidar_display = true;
  if (lidar_display) { DrawLearnedLidar(*row); return; }
  if (std::exchange(dirty, false)) UploadPreview(row->at("preview"));
  if (!image.handle) return;
  const auto room = ImGui::GetContentRegionAvail();
  const float scale = std::min(room.x / image.width, std::max(160.f, room.y - ImGui::GetFrameHeightWithSpacing()) / image.height);
  if (ImGui::BeginTable("LO-World preview columns", 4, ImGuiTableFlags_SizingStretchSame, {image.width * scale, 0.f})) {
    for (const auto* label : {"Persistence", "Recorded ego motion", "Constant velocity", "Recorded occupancy"}) {
      ImGui::TableNextColumn(); ImGui::TextUnformatted(label);
    }
    ImGui::EndTable();
  }
  ImGui::Image(ImTextureID(image.handle), {image.width * scale, image.height * scale});
}

void DrawResult()
{
  if (study == Study::Stress) { DrawStress(); return; }
  if (study == Study::Learned) { DrawLearned(); return; }
  if (report_scenes.empty()) return;
  ImGui::TextDisabled("Occ3D  ·  %zu reference poses and horizons compared", report.at("trials").size());
  ImGui::SetNextItemWidth(200.f);
  if (ImGui::BeginCombo("Scene", report_scenes[scene].c_str())) {
    for (std::size_t i = 0; i < report_scenes.size(); ++i) {
      if (ImGui::Selectable(report_scenes[i].c_str(), i == static_cast<std::size_t>(scene))) {
        scene = static_cast<int>(i);
        dirty = true;
      }
    }
    ImGui::EndCombo();
  }
  for (int step = 1; step <= 3; ++step) {
    if (step != 1) ImGui::SameLine();
    const auto text = std::to_string(step) + " s ahead";
    if (ImGui::RadioButton(text.c_str(), horizon == step)) {
      horizon = step;
      dirty = true;
    }
  }
  const auto step = std::to_string(horizon);
  const bool motion = report.at("occupancy").contains("track_motion");
  if (ImGui::BeginTable("Voxel forecast metrics", 5, ImGuiTableFlags_SizingStretchProp | ImGuiTableFlags_RowBg)) {
    for (auto label : {"Baseline", "Occupancy IoU", "Semantic mIoU", "Vehicle / person IoU", "Observed coverage"}) ImGui::TableSetupColumn(label);
    ImGui::TableHeadersRow();
    for (std::size_t i = 0; i < kMethod.size(); ++i) {
      if (!report.at("occupancy").contains(kMethod[i])) continue;
      const auto& row = report.at("occupancy").at(kMethod[i]).at(step);
      ImGui::TableNextColumn(); ImGui::TextUnformatted(kLabel[i]);
      ImGui::TableNextColumn(); Metric(row, "voxel_iou");
      ImGui::TableNextColumn(); Metric(row, "semantic_miou");
      ImGui::TableNextColumn(); Metric(row, "movable_iou");
      ImGui::TableNextColumn(); Metric(row, "coverage");
    }
    ImGui::EndTable();
  }
  const auto& ego = report.at("ego_error_m");
  ImGui::Text("Mean ego position error  ·  Stationary %.2f m  ·  Constant velocity %.2f m",
      ego.at("stationary").at(step).get<double>(), ego.at("constant_velocity").at(step).get<double>());
  if (std::exchange(dirty, false)) Upload();
  if (!image.handle) return;
  const auto room = ImGui::GetContentRegionAvail();
  const float scale = std::min(room.x / image.width, std::max(160.f, room.y - ImGui::GetFrameHeightWithSpacing()) / image.height);
  if (ImGui::BeginTable("Forecast preview labels", motion ? 4 : 3, ImGuiTableFlags_SizingStretchSame,
                        {image.width * scale, 0.f})) {
    for (auto label : {kLabel[1], kLabel[2], kLabel[3], "Recorded future labels"}) {
      if (label == kLabel[3] && !motion) continue;
      ImGui::TableNextColumn();
      ImGui::TextUnformatted(label);
    }
    ImGui::EndTable();
  }
  ImGui::Image(ImTextureID(image.handle), {image.width * scale, image.height * scale});
}
}

void OpenOccupancyForecast(const fs::path& input)
{
  if (fs::file_size(input) > 32 * 1024 * 1024) throw std::runtime_error("Choose a smaller occupancy forecast report");
  std::ifstream stream(input);
  auto loaded = json::parse(stream);
  if (loaded.at("type") == "OccStressMiniForecast" && loaded.at("schema_version") == 1) {
    if (!loaded.at("anchors").is_array() || loaded.at("anchors").empty() || !loaded.at("scores").contains("clean"))
      throw std::runtime_error("Invalid OccStress Mini report");
    root = input.parent_path();
    report = std::move(loaded);
    study = Study::Stress;
    stress_choice = 3;
    show = dirty = true;
    error.clear();
    return;
  }
  if (loaded.at("type") == "LoWorldMiniForecast" && loaded.at("schema_version") == 1) {
    std::vector<std::string> scenes;
    for (const auto& anchor : loaded.at("anchors")) {
      const auto name = anchor.at("scene").get<std::string>();
      if (std::find(scenes.begin(), scenes.end(), name) == scenes.end()) scenes.push_back(name);
    }
    if (scenes.empty() || scenes.size() > 10) throw std::runtime_error("Invalid LO-World report scene count");
    root = input.parent_path();
    report = std::move(loaded);
    report_scenes = std::move(scenes);
    study = Study::Learned;
    lidar_display = false;
    cached_lidar_scene.clear();
    scene = 0;
    show = dirty = true;
    error.clear();
    return;
  }
  if (loaded.at("type") != "Occ3DOccupancyForecast" || loaded.at("schema_version") != 1 || !loaded.at("trials").is_array())
    throw std::runtime_error("Choose an Occ3D occupancy forecast report");
  auto scenes = loaded.at("protocol").at("scene_split").get<std::vector<std::string>>();
  if (scenes.empty() || scenes.size() > 10) throw std::runtime_error("Invalid forecast scene count");
  for (int i = 1; i <= 3; ++i) {
    const auto step = std::to_string(i);
    for (const auto* method : kMethod) {
      if (std::string_view(method) == "track_motion" && !loaded.at("occupancy").contains(method)) continue;
      const auto& values = loaded.at("occupancy").at(method).at(step);
      for (const char* metric : {"voxel_iou", "semantic_miou", "coverage"}) {
        const auto& value = values.at(metric);
        if (!value.is_null() && (!value.is_number() || value < 0. || value > 1.))
          throw std::runtime_error("Invalid occupancy forecast metric");
      }
    }
    for (const char* model : {"stationary", "constant_velocity"}) {
      const auto& value = loaded.at("ego_error_m").at(model).at(step);
      if (!value.is_number() || value < 0.) throw std::runtime_error("Invalid ego position error");
    }
  }
  root = input.parent_path();
  study = Study::Forecast;
  report = std::move(loaded);
  report_scenes = std::move(scenes);
  scene = 0;
  horizon = 3;
  show = dirty = true;
  error.clear();
}

void DrawOccupancyForecastMenu(bool available)
{
  if (ImGui::MenuItem("Occupancy forecast…", nullptr, false, available)) show = true;
}

void DrawOccupancyForecast(const std::shared_ptr<const PreparedSession>& session, const fs::path& output)
{
  try { Poll(); }
  catch (const std::exception& issue) { error = issue.what(); }
  if (std::exchange(show, false)) ImGui::OpenPopup(kTitle);
  if (!ImGui::IsPopupOpen(kTitle)) return;
  const auto datasets = output.empty() ? fs::path{} : output.parent_path() / "datasets";
  if (labels.empty() && !output.empty()) {
    const auto local = datasets / "occ3d-mini";
    if (fs::is_regular_file(local / "provenance.json")) labels = local;
  }
  if (raw_mini.empty() && !datasets.empty()) {
    const auto local = datasets / "nuscenes-mini/raw";
    if (fs::is_regular_file(local / "v1.0-mini/sample.json")) raw_mini = local;
  }
  const auto room = ImGui::GetMainViewport()->WorkSize;
  ImGui::SetNextWindowSize({std::min(1050.f, room.x - 24.f), std::min(775.f, room.y - 24.f)}, ImGuiCond_Appearing);
  if (!ImGui::BeginPopupModal(kTitle)) return;
  ImGui::BeginDisabled(worker.Active() || !pending_labels.empty() || picker.Active());
  if (ImGui::Button("Close")) ImGui::CloseCurrentPopup();
  ImGui::SameLine();
  try {
    if (ImGui::Button("Open report…")) {
      picking = Pick::Report;
      picker.OpenFile(fs::is_directory(output) ? output : fs::current_path());
    }
    if (labels.empty() && !datasets.empty()) {
      ImGui::SameLine();
      if (raw_mini.empty()) {
        if (ImGui::Button("Choose nuScenes Mini…")) {
          picking = Pick::RawMini;
          picker.OpenDirectory(fs::is_directory(datasets) ? datasets : fs::current_path());
        }
      } else if (ImGui::Button("Prepare Occ3D labels")) {
        error.clear();
        PrepareLabels(datasets, raw_mini);
      }
    }
    if (session && !output.empty()) {
      ImGui::SameLine();
      if (ImGui::Button("Choose Occ3D labels…")) {
        picking = Pick::Labels;
        picker.OpenDirectory(fs::is_directory(output) ? output : fs::current_path());
      }
      std::vector<std::string> names;
      for (const auto& frame : session->frames) {
        if (frame.dataset == "nuscenes" && std::find(names.begin(), names.end(), frame.scene) == names.end())
          names.push_back(frame.scene);
      }
      if (!names.empty() && !labels.empty()) {
        ImGui::TextDisabled("%s", labels.filename().u8string().c_str());
        if (std::find(names.begin(), names.end(), input_scene) == names.end()) input_scene = names.front();
        ImGui::SetNextItemWidth(200.f);
        if (ImGui::BeginCombo("Input scene", input_scene.c_str())) {
          for (const auto& name : names) if (ImGui::Selectable(name.c_str(), input_scene == name)) input_scene = name;
          ImGui::EndCombo();
        }
        ImGui::SameLine();
        if (ImGui::Button("Evaluate occupancy")) worker.StartOccupancyForecast(session->manifest, output, labels, input_scene, tracks);
        ImGui::SameLine();
        if (ImGui::Button("Run robustness check")) worker.StartOccupancyStress(session->manifest, output, labels, input_scene);
        ImGui::SameLine();
        if (ImGui::Button("Run LO-World")) worker.StartLoWorld(session->manifest, output, labels, input_scene);
        if (ImGui::SmallButton("Add measured tracks…")) {
          picking = Pick::Tracks;
          picker.OpenFile(session->manifest.parent_path());
        }
        if (!tracks.empty()) {
          ImGui::SameLine();
          ImGui::TextDisabled("%zu track revisions", tracks.size());
          ImGui::SameLine();
          if (ImGui::SmallButton("Clear tracks")) tracks.clear();
        }
      }
    }
  } catch (const std::exception& issue) { error = issue.what(); }
  ImGui::EndDisabled();
  if (worker.Active()) {
    ImGui::TextUnformatted("Evaluating future occupancy…");
    ImGui::SameLine();
    if (ImGui::SmallButton("Stop")) worker.Cancel();
  }
  if (!pending_labels.empty()) {
    ImGui::TextUnformatted("Downloading and matching Occ3D labels…");
    ImGui::SameLine();
    if (ImGui::SmallButton("Cancel label setup")) label_worker.Cancel();
  }
  try { DrawResult(); }
  catch (const std::exception& issue) { error = issue.what(); }
  if (!error.empty()) ImGui::TextWrapped("%s", error.c_str());
  ImGui::EndPopup();
}

void ReleaseOccupancyForecastImages()
{
  picker.Cancel();
  worker.Cancel();
  label_worker.Cancel();
  renderer.reset();
  image = {};
  dirty = study != Study::Forecast || !report_scenes.empty();
}
}
