#include "dynamic_map_review_ui.hpp"
#include "background_review.hpp"
#include "mapping_canvas.hpp"

#include <imgui.h>
#include <lidar_viewer/file_dialog.hpp>
#include <lidar_viewer/training_job.hpp>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cstdlib>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace perception {
namespace {
namespace fs = std::filesystem;
namespace canvas = lidar_viewer::mapping_ui;
using nlohmann::json;
constexpr auto kTitle = "Static map benchmark";
constexpr std::array<const char*, 6> kSequence{"00", "05", "av2", "semindoor", "kthcampus", "twofloor"};
constexpr std::array<const char*, 7> kDataset{"KITTI 00", "KITTI 05", "Argoverse 2", "Semi-indoor", "KTH Campus", "Indoor floors", "Boreas revisit"};
constexpr std::array<const char*, 3> kLayer{"clean", "static_removed", "dynamic_kept"};
constexpr std::array<const char*, 3> kLabel{"Clean map", "Static points removed", "Dynamic points retained"};

struct Review {
  std::optional<BackgroundReview> background;
  std::string dataset;
  std::size_t scans{}, points{};
  std::optional<json> metrics;
  std::array<std::vector<Vec3>, kLayer.size()> map;
};

enum class Job { Prepare, Download, Evaluate, Recover };
lidar_viewer::FileDialog dialog;
lidar_viewer::TrainingJob job;
Job running{};
Review review;
canvas::MapView view;
fs::path local_data, pending, log_file;
std::string error;
std::string progress;
bool show{}, choose_report{};
int sequence{}, preview{}, inspected{}, direction{};
constexpr int boreas = static_cast<int>(kSequence.size());
double next_update{};

Review Read(const fs::path& report)
{
  if (fs::file_size(report) > 8 * 1024 * 1024) throw std::runtime_error("Choose a dynamic-map report under 8 MB");
  std::ifstream input(report);
  const auto data = json::parse(input);
  Review loaded;
  if (data.at("type") == "KthBackgroundRecovery" || data.at("type") == "BoreasBackgroundRecovery") {
    loaded.background.emplace(report.parent_path(), data);
    return loaded;
  }
  if (data.at("type") != "KthDynamicMapReview" || data.at("schema_version") != 1)
    throw std::runtime_error("Choose a KTH dynamic map or background recovery report");
  loaded.dataset = data.at("dataset").get<std::string>();
  loaded.scans = data.at("scans").get<std::size_t>();
  loaded.points = data.at("points_kept").get<std::size_t>();
  if (data.contains("metrics")) {
    loaded.metrics = data.at("metrics");
    for (const char* key : {"static_accuracy", "dynamic_accuracy", "associated_accuracy"}) {
      const auto& metric = loaded.metrics->at(key);
      if (!metric.is_null() && (!metric.is_number() || metric.get<double>() < 0. || metric.get<double>() > 1.))
        throw std::runtime_error("Invalid KTH evaluation metric");
    }
    for (const char* key : {"static_removed", "dynamic_kept"}) {
      if (!loaded.metrics->at(key).is_number_unsigned()) throw std::runtime_error("Invalid KTH point count");
    }
  }
  const auto& files = data.at("previews");
  for (std::size_t index = 0; index < kLayer.size(); ++index) {
    const auto entry = files.find(kLayer[index]);
    if (entry == files.end() || entry->is_null()) continue;
    const auto file = fs::u8path(entry->get<std::string>());
    loaded.map[index] = ReadBenchmarkCloud(report.parent_path(), file);
  }
  if (loaded.map[0].empty()) throw std::runtime_error("The clean map preview is empty");
  return loaded;
}

void Start(const fs::path& cache, const fs::path& data, Job next)
{
  if (cache.empty()) throw std::runtime_error("The app data directory is unavailable");
  fs::create_directories(cache);
#ifdef _WIN32
  const auto* configured = _wgetenv(L"VISION_STUDIO_PYTHON");
#else
  const auto* configured = std::getenv("VISION_STUDIO_PYTHON");
#endif
  const auto python = configured && *configured ? fs::path(configured) : fs::u8path(PERCEPTION_PYTHON);
  const bool revisit = local_data.empty() && sequence == boreas;
  const auto* script = revisit ? (next == Job::Download ? "boreas_imu.py" : "boreas_background.py") :
                       next == Job::Recover ? "background_recovery.py" : "dynamic_map_benchmark.py";
  std::vector<std::string> cmd{python.u8string(), "-u", (fs::u8path(PERCEPTION_TOOLS) / script).u8string()};
  if (next == Job::Prepare) {
    cmd.insert(cmd.end(), {"prepare", "--cache", cache.u8string()});
    log_file = cache / "setup.log";
  } else if (next == Job::Download) {
    if (revisit)
      cmd.insert(cmd.end(), {data.u8string(), "--cache", (data.parent_path() / "boreas-multisession-raw").u8string(), "--install"});
    else cmd.insert(cmd.end(), {"download", kSequence.at(sequence), "--cache", (cache / "datasets").u8string()});
    log_file = cache / "download.log";
  } else {
    const auto runs = cache / "runs";
    fs::create_directories(runs);
    std::size_t id = 1;
    auto directory = runs / "run-1";
    while (!fs::create_directory(directory)) directory = runs / ("run-" + std::to_string(++id));
    pending = directory / "result" / (next == Job::Recover ? "background.json" : "dynamic-map.json");
    if (next == Job::Evaluate) cmd.push_back("run");
    cmd.insert(cmd.end(), {data.u8string(), "--output", pending.parent_path().u8string(),
                           revisit ? "--source" : "--runtime",
                           revisit ? (direction ? "revisit" : "reference") : (cache / "runtime.json").u8string()});
    log_file = directory / "run.log";
  }
  job.StartCommand(cmd, log_file);
  running = next;
  next_update = 0.;
  error.clear();
  progress.clear();
}

void Poll()
{
  if (const auto selected = dialog.Poll()) {
    if (!selected->error.empty()) throw std::runtime_error(selected->error);
    if (!selected->path.empty()) {
      if (choose_report) OpenDynamicMapReview(selected->path);
      else local_data = selected->path;
    }
  }
  if (!job.Running()) return;
  const bool stopping = job.Stopping();
  job.Poll();
  if (job.Running()) {
    if (ImGui::GetTime() >= next_update) {
      progress = job.LogTail(850);
      next_update = ImGui::GetTime() + .5;
    }
  } else if (!stopping) {
    if (job.ExitCode().value_or(1) != 0)
      throw std::runtime_error(job.LogTail(1400));
    if (running == Job::Evaluate || running == Job::Recover) OpenDynamicMapReview(pending);
  }
}

void DrawResult()
{
  if (review.background) {
    review.background->Draw();
    return;
  }
  if (review.scans == 0) return;
  const auto dataset = std::find(kSequence.begin(), kSequence.end(), review.dataset);
  const auto* name = dataset == kSequence.end() ? review.dataset.c_str() : kDataset[std::distance(kSequence.begin(), dataset)];
  ImGui::Text("%s  ·  DUFOMap  ·  %zu scans  ·  %zu points kept", name, review.scans, review.points);
  if (review.metrics) {
    for (const auto& item : {std::pair{"static_accuracy", "Static preservation"}, {"dynamic_accuracy", "Dynamic removal"},
                             {"associated_accuracy", "Associated accuracy"}}) {
      const auto& metric = review.metrics->at(item.first);
      if (metric.is_number()) ImGui::Text("%s  %.2f%%", item.second, 100. * metric.get<double>());
      else ImGui::TextDisabled("%s  –", item.second);
      if (std::string_view(item.first) != "associated_accuracy") ImGui::SameLine();
    }
  }
  for (std::size_t index = 0; index < kLayer.size(); ++index) {
    if (index > 0) ImGui::SameLine();
    ImGui::BeginDisabled(review.map[index].empty());
    if (ImGui::RadioButton(kLabel[index], preview == static_cast<int>(index))) preview = static_cast<int>(index);
    ImGui::EndDisabled();
  }
  if (review.metrics && preview > 0) {
    const auto count = review.metrics->at(kLayer[preview]).get<std::size_t>();
    const auto color = preview == 1 ? ImVec4{1.f, .68f, .32f, 1.f} : ImVec4{1.f, .37f, .51f, 1.f};
    ImGui::TextColored(color, "%zu reference points", count);
  }
  if (ImGui::SmallButton("Fit layer")) view.Fit(review.map[preview]);
  ImGui::SameLine();
  if (ImGui::SmallButton(view.top ? "3D view" : "Top view")) {
    view.top = !view.top;
    view.Fit(review.map[0]);
  }
  const lidar_viewer::mapping::MethodResult geometry{};
  canvas::DrawMap(view, geometry, geometry, {}, review.map[preview], false, 0, 0, inspected, 1.f);
}
}

void OpenDynamicMapReview(const fs::path& report)
{
  review = Read(report);
  if (review.background && review.background->IsRevisit()) {
    sequence = boreas;
    direction = review.background->JulySource() ? 1 : 0;
    local_data.clear();
  } else if (sequence == boreas && local_data.empty()) sequence = 0;
  preview = 0;
  view.top = true;
  view.Fit(review.map[0]);
  view.Zoom(3.f);
  error.clear();
  show = true;
}

void DrawDynamicMapReviewMenu(bool available)
{
  if (ImGui::MenuItem("Static map benchmark…", nullptr, false, available)) show = true;
}

void DrawDynamicMapReview(const fs::path& cache)
{
  try { Poll(); }
  catch (const std::exception& issue) { error = issue.what(); }
  if (std::exchange(show, false)) ImGui::OpenPopup(kTitle);
  if (!ImGui::IsPopupOpen(kTitle)) return;
  const auto area = ImGui::GetMainViewport()->WorkSize;
  ImGui::SetNextWindowSize({std::min(1050.f, area.x - 24.f), std::min(750.f, area.y - 24.f)}, ImGuiCond_Appearing);
  if (!ImGui::BeginPopupModal(kTitle)) return;
  ImGui::BeginDisabled(job.Running() || dialog.Active());
  if (ImGui::Button("Close")) ImGui::CloseCurrentPopup();
  ImGui::SameLine();
  const auto choose = [&](bool report) {
    try {
      choose_report = report;
      const auto directory = fs::is_directory(cache) ? cache : fs::current_path();
      if (report) dialog.OpenFile(directory);
      else dialog.OpenDirectory(directory);
    } catch (const std::exception& issue) { error = issue.what(); }
  };
  if (ImGui::Button("Open report…")) choose(true);
  ImGui::SameLine();
  if (ImGui::Button("Open KTH sequence…")) choose(false);
  ImGui::BeginDisabled(cache.empty());
  if (local_data.empty()) {
    ImGui::SetNextItemWidth(210.f);
    ImGui::Combo("Public sequence", &sequence, kDataset.data(), static_cast<int>(kDataset.size()));
  } else {
    ImGui::TextDisabled("%s", local_data.filename().u8string().c_str());
    ImGui::SameLine();
    if (ImGui::SmallButton("Public sequences")) local_data.clear();
  }
  const bool revisit = local_data.empty() && sequence == boreas;
  const auto data = revisit ? cache.parent_path() / "datasets" / "prepared-boreas-revisit" :
                    local_data.empty() ? cache / "datasets" / kSequence.at(sequence) : local_data;
  const auto trigger = [&](const char* label, Job next) {
    if (ImGui::Button(label)) {
      try { Start(cache, data, next); }
      catch (const std::exception& issue) { error = issue.what(); }
    }
  };
  if (revisit) {
    if (!fs::is_regular_file(data / "reference/session-imu.json") || !fs::is_regular_file(data / "revisit/session-imu.json"))
      trigger("Install Boreas revisit", Job::Download);
    else {
      ImGui::SetNextItemWidth(176.f);
      ImGui::Combo("Recover from", &direction, "Nov 2020\0Jul 2021\0");
      if (ImGui::GetContentRegionAvail().x > 530.f) ImGui::SameLine();
      trigger(direction ? "Check against Nov 2020" : "Check against Jul 2021", Job::Recover);
    }
  } else if (!fs::is_directory(data / "pcd") && local_data.empty()) trigger("Download sequence", Job::Download);
  else if (!fs::is_regular_file(cache / "runtime.json")) trigger("Prepare DUFOMap", Job::Prepare);
  else {
    trigger("Run DUFOMap", Job::Evaluate);
    if (fs::is_regular_file(data / "gt_cloud.pcd")) {
      ImGui::SameLine();
      trigger("Check background recovery", Job::Recover);
    }
  }
  ImGui::EndDisabled();
  ImGui::EndDisabled();
  if (job.Running()) {
    ImGui::TextUnformatted(job.Stopping() ? "Stopping…" : running == Job::Download ? "Downloading public sequence…" :
                          running == Job::Prepare ? "Building original research tools…" :
                          running == Job::Recover ? "Checking hidden surfaces against held-out scans…" : "Cleaning and evaluating the map…");
    if (!progress.empty() && ImGui::TreeNode("Log")) {
      ImGui::TextWrapped("%s", progress.c_str());
      ImGui::TreePop();
    }
    ImGui::SameLine();
    ImGui::BeginDisabled(job.Stopping());
    if (ImGui::SmallButton("Stop")) job.Cancel();
    ImGui::EndDisabled();
  }
  if (!error.empty()) ImGui::TextWrapped("%s", error.c_str());
  try { DrawResult(); }
  catch (const std::exception& issue) { error = issue.what(); }
  ImGui::EndPopup();
}
}
