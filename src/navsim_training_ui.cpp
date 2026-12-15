#include "navsim_training_ui.hpp"
#include "navsim_review_ui.hpp"
#include "perception/workspace.hpp"

#include <imgui.h>
#include <lidar_viewer/file_dialog.hpp>
#include <lidar_viewer/training_job.hpp>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <charconv>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#include <utility>

namespace perception {
namespace {
namespace fs = std::filesystem;
constexpr auto title = "Train a planner";
constexpr auto progress = "NAVSIM | ";
lidar_viewer::TrainingJob worker;
lidar_viewer::FileDialog picker;
struct State {
  bool open{}, preparing{}, configured{}, custom{}, cuda{};
  int model{}, epochs{100}, steps{8}, batch{4}, threads{8};
  int newest{}, finished{}, unfinished{};
  double next_read{};
  fs::path env, run;
  std::string status, error;
  const char* Model() const { return model ? "camera" : "state"; }
};
State state;

template<typename Action>
void Attempt(Action action)
{
  try { action(); }
  catch (const std::exception& error) { state.error = error.what(); }
}

fs::path Run(const fs::path& root, int id)
{
  return root / "runs" / state.Model() / ("run-" + std::to_string(id));
}

void Refresh(const fs::path& root)
{
  state.newest = state.finished = state.unfinished = 0;
  state.configured = state.custom = state.cuda = false;
  state.env.clear();
  if (root.empty()) return;
  std::error_code ec;
  fs::directory_iterator it(root / "runs" / state.Model(), ec);
  while (!ec && it != fs::directory_iterator{}) {
    const auto name = it->path().filename().u8string();
    if (name.rfind("run-", 0) == 0) {
      int id{};
      const auto end = name.data() + name.size();
      const auto parsed = std::from_chars(name.data() + 4, end, id);
      if (parsed.ec == std::errc{} && parsed.ptr == end && id > 0) {
        const auto path = it->path();
        state.newest = std::max(state.newest, id);
        if (fs::is_regular_file(path / "completed.json") && fs::is_regular_file(path / "review/comparison.json"))
          state.finished = std::max(state.finished, id);
        else if (fs::is_regular_file(path / "training/trained.ckpt"))
          state.unfinished = std::max(state.unfinished, id);
      }
    }
    it.increment(ec);
  }
  std::ifstream file(root / (std::string(state.Model()) + ".json"));
  if (!file) return;
  const auto config = nlohmann::json::parse(file);
  const auto python = fs::u8path(config.at("python").get<std::string>());
  state.custom = !config.at("managed").get<bool>();
  if (state.custom) {
    state.env = python.parent_path();
    if (state.env.filename() == "bin" || state.env.filename() == "Scripts") state.env = state.env.parent_path();
  }
  state.cuda = config.at("device") == "cuda";
  state.configured = fs::is_regular_file(python) && fs::is_regular_file(root / "mini/provenance.json") &&
                     (!state.model || fs::is_regular_file(root / "cameras/provenance.json"));
}

void Start(const fs::path& root, bool prepare, int resume = 0)
{
  const auto* configured = std::getenv("VISION_STUDIO_PYTHON");
  const auto python = configured && *configured ? fs::u8path(configured) : fs::u8path(PERCEPTION_PYTHON);
  const auto script = fs::u8path(PERCEPTION_TOOLS) / "navsim_workflow.py";
  state.error.clear();
  state.preparing = prepare;
  state.next_read = 0;
  state.status = prepare ? "Preparing NAVSIM…" : "Checking inputs…";
  std::vector<std::string> args{python.u8string(), "-Bu", script.u8string(), prepare ? "prepare" : "train",
                                 "--cache", root.u8string(), "--model", state.Model()};
  fs::create_directories(root);
  if (prepare) {
    if (state.custom) args.insert(args.end(), {"--environment", state.env.u8string()});
    args.insert(args.end(), {"--device", state.cuda ? "cuda" : "cpu"});
    worker.StartCommand(args, root / "prepare.log");
  } else {
    if (!resume && state.newest == std::numeric_limits<int>::max()) throw std::runtime_error("No free run numbers");
    const int id = resume ? resume : state.newest + 1;
    state.run = Run(root, id);
    fs::create_directories(state.run.parent_path());
    if (!resume && !fs::create_directory(state.run)) throw std::runtime_error("Open the training window again to refresh runs");
    args.insert(args.end(), {"--run-id", std::to_string(id), "--epochs", std::to_string(state.epochs),
                             "--steps", std::to_string(state.steps), "--batch", std::to_string(state.batch),
                             "--threads", std::to_string(state.threads)});
    worker.StartCommand(args, state.run / "worker.log");
  }
}

bool Poll(const fs::path& root)
{
  if (auto item = picker.Poll()) {
    if (!item->error.empty()) state.error = item->error;
    else if (!item->path.empty()) {
      state.env = item->path;
      state.configured = false;
      state.error.clear();
    }
  }
  if (!worker.Running()) return false;
  const bool stopping = worker.Stopping();
  worker.Poll();
  if (worker.Running()) {
    if (ImGui::GetTime() >= state.next_read) {
      state.next_read = ImGui::GetTime() + .4;
      const auto text = worker.LogTail(4096);
      if (auto index = text.rfind(progress); index != std::string::npos) {
        index += std::char_traits<char>::length(progress);
        state.status = text.substr(index, text.find_first_of("\r\n", index) - index);
      }
    }
    return false;
  }
  if (!stopping && worker.ExitCode().value_or(1) != 0) {
    auto tail = worker.LogTail(4096);
    const auto last = tail.rfind("NAVSIM: ");
    if (last != std::string::npos) {
      if (tail.find("exited with status", last) == std::string::npos) tail.erase(0, last + 8);
      else tail.resize(last);
    }
    tail.erase(tail.find_last_not_of(" \r\n") + 1);
    state.error = tail.substr(tail.find_last_of("\r\n") + 1);
    if (state.error.size() > 420) state.error = state.error.substr(0, 417) + "...";
    if (state.error.empty()) state.error = "NAVSIM stopped before completing the job.";
    if (!state.preparing) Refresh(root);
    return false;
  }
  Refresh(root);
  if (stopping || state.preparing) return false;
  if (!fs::is_regular_file(state.run / "completed.json"))
    throw std::runtime_error("Checkpoint verification did not finish.");
  OpenNavsimReview(state.run / "review");
  return true;
}

void Settings()
{
  if (!ImGui::TreeNode("Training settings")) return;
  const auto field = [](const char* label, int& value, int maximum) {
    ImGui::SetNextItemWidth(125.f);
    ImGui::InputInt(label, &value);
    value = std::clamp(value, 1, maximum);
  };
  if (state.model) {
    field("Optimizer steps", state.steps, 1000);
    field("Batch size", state.batch, 32);
  } else field("Epochs", state.epochs, 1000);
  field("CPU threads", state.threads, 128);
  if (ImGui::Checkbox("Use an existing Python environment", &state.custom)) {
    state.configured = false;
    state.cuda = false;
  }
  if (state.custom) {
    ImGui::TextDisabled("Python 3.9 · PyTorch 2.0.1 · Lightning 2.2.1 · nuPlan 1.2.0");
    if (ImGui::Button("Environment folder…"))
      Attempt([] { picker.OpenDirectory(state.env.empty() ? fs::current_path() : state.env); });
    if (state.env.empty()) ImGui::TextWrapped("Select an environment folder to continue.");
    else {
      SameLineIfFits(state.env.filename().u8string().c_str());
      ImGui::TextUnformatted(state.env.filename().u8string().c_str());
      ImGui::SetItemTooltip("%s", state.env.u8string().c_str());
    }
    if (ImGui::Checkbox("Use CUDA", &state.cuda)) state.configured = false;
  }
  ImGui::TreePop();
}
}

void OpenNavsimTraining() { state.open = true; }

void DrawNavsimTraining(const fs::path& cache, bool busy)
{
  const bool opening = std::exchange(state.open, false);
  if (opening) ImGui::OpenPopup(title);
  if (!ImGui::IsPopupOpen(title)) return;
  const auto area = ImGui::GetMainViewport()->WorkSize;
  const float width = std::clamp(area.x - 24.f, 1.f, 505.f);
  ImGui::SetNextWindowSizeConstraints({width, 0.f}, {width, std::max(1.f, area.y - 24.f)});
  if (!ImGui::BeginPopupModal(title, nullptr, ImGuiWindowFlags_AlwaysAutoResize)) return;
  if (opening) {
    state.error.clear();
    Attempt([&] { Refresh(cache); });
  }
  try {
    if (Poll(cache)) {
      ImGui::CloseCurrentPopup();
      ImGui::EndPopup();
      return;
    }
    ImGui::TextDisabled("NAVSIM   ·   OpenScene Mini   ·   4 s prediction");
    if (worker.Running()) {
      ImGui::TextWrapped("%s", state.status.c_str());
      if (worker.Stopping()) ImGui::TextDisabled("Canceling…");
      else if (ImGui::Button("Cancel")) worker.Cancel();
    } else {
      ImGui::BeginDisabled(busy || picker.Active() || cache.empty());
      ImGui::SetNextItemWidth(-1);
      if (ImGui::Combo("##Planner", &state.model, "Vehicle state · EgoStatusMLP\0Three cameras + vehicle state · Latent TransFuser\0")) {
        state.error.clear();
        Attempt([&] { Refresh(cache); });
      }
      if (!state.configured)
        ImGui::TextWrapped("%s", state.model ? "Mini logs and maps, 4,554 front images and published weights. Allow 14 GB for setup and training." :
                           "Mini logs and nuPlan maps · up to 1.51 GB of data plus Python packages. Allow 7 GB for setup.");
      else if (state.model) ImGui::Text("%s   ·   %d updates   ·   Batch %d", state.cuda ? "CUDA" : "CPU", state.steps, state.batch);
      else ImGui::Text("%s   ·   %d epochs", state.cuda ? "CUDA" : "CPU", state.epochs);
      Settings();
      ImGui::BeginDisabled(state.custom && state.env.empty());
      if (PrimaryAction(state.configured ? "Train and evaluate" : "Prepare NAVSIM"))
        Attempt([&] { Start(cache, !state.configured); });
      ImGui::EndDisabled();
      if (state.finished) {
        SameLineIfFits("Last results");
        if (ImGui::Button("Last results")) Attempt([&] {
          OpenNavsimReview(Run(cache, state.finished) / "review");
          ImGui::CloseCurrentPopup();
        });
      }
      if (state.configured && state.unfinished > state.finished) {
        SameLineIfFits("Finish validation");
        if (ImGui::Button("Finish validation"))
          Attempt([&] { Start(cache, false, state.unfinished); });
      }
      ImGui::EndDisabled();
    }
  } catch (const std::exception& e) { state.error = e.what(); }
  if (!worker.Running()) {
    if (cache.empty()) ImGui::TextWrapped("Set a writable dataset location to prepare NAVSIM.");
    if (!state.error.empty()) {
      ImGui::TextWrapped("%s", state.error.c_str());
      if (state.configured && !cache.empty() && ImGui::Button("Check setup again")) state.configured = false;
    }
    ImGui::BeginDisabled(picker.Active());
    if (ImGui::Button("Close")) ImGui::CloseCurrentPopup();
    ImGui::EndDisabled();
  }
  ImGui::EndPopup();
}
}
