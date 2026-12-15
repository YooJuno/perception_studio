#include "stride_review_ui.hpp"
#include "scene.hpp"

#include <imgui.h>
#include <lidar_viewer/file_dialog.hpp>
#include <lidar_viewer/training_job.hpp>
#include <nlohmann/json.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <utility>

namespace perception {
namespace {
namespace fs = std::filesystem;
using nlohmann::json;
constexpr auto kTitle = "Spatial reasoning · STRIDE-QA";
constexpr std::array<const char*, 2> kMode{"current", "history"};
constexpr std::array<const char*, 2> kModeLabel{"Current frame", "Four frames"};
constexpr std::array<const char*, 4> kFrameLabel{"-1.5 s", "-1.0 s", "-0.5 s", "Current"};

struct Group {
  std::string id, name;
  std::array<fs::path, 4> images;
  json questions;
};

struct Runtime { fs::path python, upstream, model; };
enum class Job { Prepare, Download, Run, Score };
Job running{};
lidar_viewer::TrainingJob worker;
lidar_viewer::FileDialog picker;
std::unique_ptr<studio::render::Renderer> renderer;
studio::render::Texture texture;
std::vector<Group> groups;
json report;
std::string error, progress;
fs::path pending, example_cache;
double next_log{};
int scene_index{}, question_index{}, frame = 3;
bool open{}, choosing_result{}, upload{};

fs::path Inside(const fs::path& root, const json& entry)
{
  if (entry.is_null()) return {};
  const auto path = fs::u8path(entry.get<std::string>());
  if (path.empty() || path.is_absolute()) throw std::runtime_error("Invalid relative STRIDE-QA path");
  for (const auto& part : path) if (part == "..") throw std::runtime_error("Invalid relative STRIDE-QA path");
  return root / path;
}

Runtime ReadRuntime(const fs::path& cache)
{
  std::ifstream file(cache / "runtime.json");
  if (!file) return {};
  const auto manifest = json::parse(file);
  if (manifest.at("type") != "StrideQaRuntime" || manifest.at("schema_version") != 1)
    throw std::runtime_error("Invalid STRIDE-QA runtime");
  Runtime runtime{Inside(cache, manifest.at("python")), Inside(cache, manifest.at("source")), Inside(cache, manifest.at("model"))};
  if (!fs::is_regular_file(runtime.python) || !fs::is_directory(runtime.upstream)) return {};
  if (!runtime.model.empty() && !fs::is_regular_file(runtime.model / "model.safetensors")) runtime.model.clear();
  return runtime;
}

void Start(const fs::path& cache, Job job, const fs::path& predictions = {})
{
  if (cache.empty()) throw std::runtime_error("The app data directory is unavailable");
  fs::create_directories(cache);
  const auto runtime = ReadRuntime(cache);
#ifdef _WIN32
  const auto* configured = _wgetenv(L"VISION_STUDIO_PYTHON");
#else
  const auto* configured = std::getenv("VISION_STUDIO_PYTHON");
#endif
  const auto bootstrap = configured && *configured ? fs::path(configured) : fs::u8path(PERCEPTION_PYTHON);
  const auto python = job == Job::Prepare || job == Job::Download ? bootstrap : runtime.python;
  if (python.empty()) throw std::runtime_error("Prepare the STRIDE-QA runtime first");
  fs::path log;
  const auto data = cache / "data";
  std::vector<std::string> command{python.u8string(), "-u", (fs::u8path(PERCEPTION_TOOLS) / "stride_qa_review.py").u8string()};
  if (job == Job::Prepare) {
    command.insert(command.end(), {"prepare", "--cache", cache.u8string()});
    log = cache / "setup.log";
  } else if (job == Job::Download) {
    command.insert(command.end(), {"download", "--cache", data.u8string()});
    log = cache / "dataset.log";
  } else {
    const auto runs = cache / "runs";
    fs::create_directories(runs);
    auto directory = runs / "run-1";
    std::size_t index = 1;
    while (!fs::create_directory(directory)) directory = runs / ("run-" + std::to_string(++index));
    pending = directory / "review/stride-qa.json";
    command.insert(command.end(), {job == Job::Score ? "score" : "run-mlx", "--data", data.u8string(),
      "--selection", (data / "audit-selection.json").u8string(), "--output", pending.parent_path().u8string(),
      "--upstream", runtime.upstream.u8string()});
    if (job == Job::Score) command.insert(command.end(), {"--predictions", predictions.u8string()});
    else command.insert(command.end(), {"--model", runtime.model.u8string()});
    log = directory / "run.log";
  }
  worker.StartCommand(command, log);
  running = job;
  next_log = 0.;
  progress.clear();
  error.clear();
}

void Poll(const fs::path& cache)
{
  if (const auto selected = picker.Poll()) {
    if (!selected->error.empty()) throw std::runtime_error(selected->error);
    if (!selected->path.empty()) {
      if (choosing_result) OpenStrideReview(selected->path);
      else Start(cache, Job::Score, selected->path);
    }
  }
  if (!worker.Running()) return;
  const bool stopped = worker.Stopping();
  worker.Poll();
  if (worker.Running()) {
    if (ImGui::GetTime() >= next_log) {
      progress = worker.LogTail(800);
      next_log = ImGui::GetTime() + .5;
    }
  } else if (!stopped) {
    if (worker.ExitCode().value_or(1) != 0) throw std::runtime_error(worker.LogTail(1300));
    if (running == Job::Run || running == Job::Score) OpenStrideReview(pending);
  }
}

void Upload()
{
  const auto& image = groups.at(scene_index).images.at(frame);
  std::ifstream input(image, std::ios::binary);
  const std::vector<unsigned char> bytes{std::istreambuf_iterator<char>(input), {}};
  if (bytes.empty()) throw std::runtime_error("The STRIDE-QA image is missing");
  const auto decoded = cv::imdecode(bytes, cv::IMREAD_COLOR);
  if (decoded.empty()) throw std::runtime_error("The STRIDE-QA image could not be read");
  cv::Mat rgba;
  cv::cvtColor(decoded, rgba, cv::COLOR_BGR2RGBA);
  if (!renderer) renderer = studio::render::CreateOpenGLRenderer();
  texture = renderer->UploadImage({rgba.datastart, rgba.dataend}, rgba.cols, rgba.rows);
}

void DrawReport()
{
  if (groups.empty()) return;
  ImGui::TextDisabled("%s  ·  %zu benchmark recordings", report.at("models").value("model", "Imported model").c_str(), groups.size());
  if (ImGui::TreeNode("Scores by prediction horizon")) {
    for (std::size_t side = 0; side < kMode.size(); ++side) {
      int success = 0, total = 0;
      const auto& rows = report.at("metrics").at(kMode[side]);
      for (const auto& metric : rows) {
        if (metric.at("metric") != "distance" && metric.at("metric") != "direction") continue;
        success += metric.at("correct").get<int>();
        total += metric.at("evaluated").get<int>();
      }
      ImGui::Text("%s  ·  %d / %d within tolerance", kModeLabel[side], success, total);
      for (int horizon = 0; horizon <= 3; ++horizon) {
        int correct = 0, evaluated = 0;
        for (const auto& metric : rows) {
          if (metric.at("horizon_s") != horizon || (metric.at("metric") != "distance" && metric.at("metric") != "direction")) continue;
          correct += metric.at("correct").get<int>();
          evaluated += metric.at("evaluated").get<int>();
        }
        ImGui::TextDisabled("%d s  %d/%d", horizon, correct, evaluated);
        if (horizon != 3) ImGui::SameLine();
      }
    }
    ImGui::TreePop();
  }
  ImGui::SetNextItemWidth(240.f);
  if (ImGui::BeginCombo("Recording", groups[scene_index].name.c_str())) {
    for (std::size_t index = 0; index < groups.size(); ++index) {
      if (ImGui::Selectable(groups[index].name.c_str(), index == static_cast<std::size_t>(scene_index))) {
        scene_index = static_cast<int>(index);
        question_index = 0;
        frame = 3;
        upload = true;
      }
    }
    ImGui::EndCombo();
  }
  const auto& items = groups[scene_index].questions;
  ImGui::TextUnformatted("Question horizon");
  for (std::size_t index = 0; index < items.size(); ++index) {
    ImGui::SameLine();
    const auto seconds = items[index].at("horizon_s").get<int>();
    const auto label = seconds ? std::to_string(seconds) + " s" : index == 0 ? "Distance now" : "Bearing now";
    ImGui::PushID(static_cast<int>(index));
    if (ImGui::RadioButton(label.c_str(), question_index == static_cast<int>(index))) question_index = static_cast<int>(index);
    ImGui::PopID();
  }
  const auto& row = items[question_index];
  ImGui::TextWrapped("%s", row.at("question").get_ref<const std::string&>().c_str());
  ImGui::TextDisabled("Reference");
  ImGui::TextWrapped("%s", row.at("reference").get_ref<const std::string&>().c_str());
  if (ImGui::BeginTable("Vision-language responses", 2, ImGuiTableFlags_SizingStretchSame | ImGuiTableFlags_RowBg)) {
    for (std::size_t side = 0; side < kMode.size(); ++side) {
      ImGui::TableNextColumn();
      const auto& value = row.at("responses").at(kMode[side]);
      const auto& metrics = value.at("metrics");
      const auto correct = std::count_if(metrics.begin(), metrics.end(), [](const auto& item) { return item.at("success").template get<bool>(); });
      ImGui::Text("%s  ·  %td / %zu within tolerance", kModeLabel[side], correct, metrics.size());
      ImGui::TextWrapped("%s", value.at("text").get_ref<const std::string&>().c_str());
    }
    ImGui::EndTable();
  }
  for (std::size_t index = 0; index < kFrameLabel.size(); ++index) {
    if (index > 0) ImGui::SameLine();
    if (ImGui::RadioButton(kFrameLabel[index], frame == static_cast<int>(index))) {
      frame = static_cast<int>(index);
      upload = true;
    }
  }
  if (std::exchange(upload, false)) Upload();
  if (texture.handle) {
    const auto available = ImGui::GetContentRegionAvail();
    const auto scale = std::min(available.x / texture.width, std::max(165.f, available.y) / texture.height);
    ImGui::SetCursorPosX(ImGui::GetCursorPosX() + (available.x - texture.width * scale) * .5f);
    ImGui::Image(ImTextureID(texture.handle), {texture.width * scale, texture.height * scale});
  }
}
}

void OpenStrideReview(const fs::path& input)
{
  if (fs::file_size(input) > 16 * 1024 * 1024) throw std::runtime_error("Choose a smaller STRIDE-QA report");
  std::ifstream file(input);
  auto data = json::parse(file);
  if (data.at("type") != "StrideQaReview" || data.at("schema_version") != 1)
    throw std::runtime_error("Choose a STRIDE-QA report");
  if (!data.at("models").is_object() || !data.at("groups").is_array())
    throw std::runtime_error("Invalid STRIDE-QA report metadata");
  for (const auto* mode : kMode) {
    const auto& metrics = data.at("metrics").at(mode);
    if (!metrics.is_array()) throw std::runtime_error("Invalid STRIDE-QA evaluation");
    for (const auto& metric : metrics) {
      if (!metric.at("horizon_s").is_number_integer() || !metric.at("correct").is_number_unsigned() ||
          !metric.at("evaluated").is_number_unsigned() || !metric.at("metric").is_string())
        throw std::runtime_error("Invalid STRIDE-QA evaluation counts");
    }
  }
  std::vector<Group> next;
  for (const auto& item : data.at("groups")) {
    Group group;
    group.id = item.at("id").get<std::string>();
    group.questions = item.at("questions");
    if (!group.questions.is_array() || group.questions.size() != 5 || item.at("images").size() != group.images.size())
      throw std::runtime_error("Incomplete STRIDE-QA group");
    for (const auto& question : group.questions) {
      if (!question.at("question").is_string() || !question.at("reference").is_string() ||
          !question.at("horizon_s").is_number_integer()) throw std::runtime_error("Invalid STRIDE-QA question");
      for (const auto* mode : kMode) {
        const auto& answer = question.at("responses").at(mode);
        const auto& metrics = answer.at("metrics");
        if (!answer.at("text").is_string() || !metrics.is_array() ||
            !std::all_of(metrics.begin(), metrics.end(), [](const auto& test) { return test.at("success").is_boolean(); }))
          throw std::runtime_error("Invalid STRIDE-QA answer");
      }
    }
    group.name = group.questions.front().at("object").get<std::string>() + " · " + group.id;
    for (std::size_t i = 0; i < group.images.size(); ++i) {
      group.images[i] = Inside(input.parent_path(), item.at("images").at(i));
      if (fs::file_size(group.images[i]) > 4 * 1024 * 1024) throw std::runtime_error("STRIDE image is too large");
    }
    next.push_back(std::move(group));
  }
  if (next.empty()) throw std::runtime_error("No STRIDE recordings in the report");
  report = std::move(data);
  groups = std::move(next);
  scene_index = question_index = 0;
  frame = 3;
  open = upload = true;
  error.clear();
}

void DrawStrideReviewMenu(bool available)
{
  if (ImGui::MenuItem("Spatial reasoning…", nullptr, false, available)) open = true;
}

void OpenStrideExample(const fs::path& cache)
{
  example_cache = cache;
  try {
    if (ReadRuntime(cache).model.empty()) throw std::runtime_error("Prepare the STRIDE-QA camera model first");
    Start(cache, Job::Run);
  } catch (const std::exception& issue) { error = issue.what(); }
  open = true;
}

void DrawStrideReview(const fs::path& default_cache)
{
  const auto& cache = example_cache.empty() ? default_cache : example_cache;
  try { Poll(cache); }
  catch (const std::exception& issue) { error = issue.what(); }
  if (std::exchange(open, false)) ImGui::OpenPopup(kTitle);
  if (!ImGui::IsPopupOpen(kTitle)) return;
  const auto room = ImGui::GetMainViewport()->WorkSize;
  ImGui::SetNextWindowSize({std::min(1050.f, room.x - 24.f), std::min(780.f, room.y - 24.f)}, ImGuiCond_Appearing);
  if (!ImGui::BeginPopupModal(kTitle)) return;
  ImGui::BeginDisabled(worker.Running() || picker.Active());
  if (ImGui::Button("Close")) ImGui::CloseCurrentPopup();
  ImGui::SameLine();
  const auto choose = [&](bool report_file) {
    choosing_result = report_file;
    picker.OpenFile(fs::is_directory(cache) ? cache : fs::current_path());
  };
  try {
    if (ImGui::Button("Open report…")) choose(true);
    const auto runtime = ReadRuntime(cache);
    const bool data = !cache.empty() && fs::is_regular_file(cache / "data/audit-selection.json");
    if (!cache.empty()) {
      ImGui::SameLine();
      if (!data) {
        if (ImGui::Button("Download four recordings")) Start(cache, Job::Download);
      } else if (runtime.python.empty()) {
        if (ImGui::Button("Prepare runtime")) Start(cache, Job::Prepare);
      } else {
        if (ImGui::Button("Score responses…")) choose(false);
        if (!runtime.model.empty()) {
          ImGui::SameLine();
          if (ImGui::Button("Compare camera history")) Start(cache, Job::Run);
        }
      }
    }
  } catch (const std::exception& issue) { error = issue.what(); }
  ImGui::EndDisabled();
  if (worker.Running()) {
    ImGui::TextUnformatted(worker.Stopping() ? "Stopping…" : "Running STRIDE-QA…");
    ImGui::SameLine();
    ImGui::BeginDisabled(worker.Stopping());
    if (ImGui::SmallButton("Stop")) worker.Cancel();
    ImGui::EndDisabled();
    if (!progress.empty() && ImGui::TreeNode("Log")) {
      ImGui::TextWrapped("%s", progress.c_str());
      ImGui::TreePop();
    }
  }
  try { DrawReport(); }
  catch (const std::exception& issue) { error = issue.what(); }
  if (!error.empty()) ImGui::TextWrapped("%s", error.c_str());
  ImGui::EndPopup();
}

void ReleaseStrideReviewImages()
{
  picker.Cancel();
  worker.Cancel();
  renderer.reset();
  texture = {};
  upload = !groups.empty();
}
}
