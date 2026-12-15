#include "waymax_review_ui.hpp"
#include "vmax_plans.hpp"

#include <imgui.h>
#include <lidar_viewer/file_dialog.hpp>
#include <lidar_viewer/training_job.hpp>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <optional>
#include <set>
#include <stdexcept>
#include <utility>
#include <vector>

namespace perception {
namespace {
using Json = nlohmann::json;
namespace fs = std::filesystem;
constexpr auto kTitle = "Closed-loop driving";
constexpr std::array<const char*, 2> kTraffic{"recorded_traffic", "reactive_traffic"};
constexpr std::array<const char*, 3> kPolicies{"expert", "first", "final"};
constexpr std::array<const char*, 3> kMatchedPolicies{"expert", "imitation", "hybrid"};
constexpr std::array<const char*, 3> kPlanners{"expert", "idm", "pdm"};
constexpr std::array<const char*, 3> kPlannerLabels{"Expert", "IDM", "PDM"};
constexpr std::array<const char*, 3> kPpoLabels{"Expert", "Early PPO", "Final PPO"};
constexpr std::array<const char*, 3> kMatchedLabels{"Expert", "Imitation only", "BC + SAC"};

using rollout::Box;
using rollout::Snapshot;

struct Frame {
  std::array<Snapshot, 2> traffic;
  double response_m{};
  std::optional<int> reactive_vehicle;
};

struct Scenario {
  std::string id;
  std::vector<std::array<float, 2>> road;
  std::vector<Frame> frames;
  double peak{};
};

struct Review {
  std::vector<Scenario> scenarios;
  std::string device;
  double step_s{}, brake_m_s2{};
  int brake_start{}, brake_steps{};
  bool official_example{};
};

struct PolicyMetrics {
  int steps{};
  bool completed{}, overlap{}, offroad{}, red_light{};
  std::optional<double> progress, score, comfort, step_ms;
};

struct PolicyScenario {
  std::string id;
  std::array<PolicyMetrics, kPolicies.size()> metrics;
  std::vector<std::array<float, 2>> road;
  rollout::Policies trajectories;
  std::vector<rollout::Plan> plans;
};

struct PolicyReview {
  std::vector<PolicyScenario> scenarios;
  std::string file, device;
  int training_scenes{}, first_steps{}, steps{}, updates{};
  bool paired{}, planners{};
  int hybrid_il{}, hybrid_rl{};
  const auto& Labels() const { return planners ? kPlannerLabels : paired ? kMatchedLabels : kPpoLabels; }
};

enum class Pick { Report, Recording };
enum class Job { WaymaxSetup, Traffic, VmaxSetup, Pilot };
struct Runtime { fs::path python, upstream; };

lidar_viewer::FileDialog picker;
lidar_viewer::TrainingJob worker;
Review review;
PolicyReview policy_review;
std::string error;
std::string progress;
fs::path recording, pending_result, startup_cache;
std::optional<Runtime> runtime, vmax_runtime;
Pick picking = Pick::Report;
Job active_job = Job::WaymaxSetup;
int scenario_index{}, frame_index{};
rollout::Playback playback;
int policy_index{}, traffic_policy = 2, training_scenes = 4, heldout_scenes = 2, transitions = 128;
int first_record{}, case_count = 3, simulated_steps = 42;
int experiment{}, matched_epochs = 4, planner_scenes = 6;
bool show_proposals = true;
bool showing{}, playing{}, cancelled{};
std::optional<bool> select_policy_tab;
double next_frame{}, next_log{};

void DrawTrafficReview();

std::optional<Runtime> ReadRuntime(const fs::path& cache, bool vmax = false)
{
  std::ifstream file(cache / (vmax ? "vmax-runtime.json" : "runtime.json"));
  if (!file) return std::nullopt;
  const auto manifest = Json::parse(file);
  if (manifest.at("type") != (vmax ? "VMaxRuntime" : "WaymaxRuntime") || manifest.at("schema_version") != 1)
    throw std::runtime_error("Invalid research runtime record");
  const auto inside = [&](const char* field) {
    const auto relative = fs::u8path(manifest.at(field).get<std::string>());
    if (relative.empty() || relative.is_absolute()) throw std::runtime_error("Invalid Waymax runtime path");
    for (const auto& part : relative) if (part == "..") throw std::runtime_error("Invalid Waymax runtime path");
    return cache / relative;
  };
  Runtime result{inside("python"), inside("upstream")};
  if (!fs::is_regular_file(result.python) || !fs::is_directory(result.upstream)) return std::nullopt;
  return result;
}

fs::path NewRun(const fs::path& runs)
{
  fs::create_directories(runs);
  std::size_t index = 1;
  auto run = runs / "run-1";
  while (!fs::create_directory(run)) run = runs / ("run-" + std::to_string(++index));
  return run;
}

void Start(const fs::path& cache, Job job)
{
  if (cache.empty()) throw std::runtime_error("The app data directory is unavailable");
  fs::create_directories(cache);
  const auto tools = fs::u8path(PERCEPTION_TOOLS);
  if (job != Job::WaymaxSetup && !runtime) throw std::runtime_error("Prepare Waymax first");
  if (job == Job::WaymaxSetup) {
#ifdef _WIN32
    const auto* configured = _wgetenv(L"VISION_STUDIO_PYTHON");
#else
    const auto* configured = std::getenv("VISION_STUDIO_PYTHON");
#endif
    const auto python = configured && *configured ? fs::path(configured) : fs::u8path(PERCEPTION_PYTHON);
    worker.StartCommand({python.u8string(), "-u", (tools / "waymax_runtime.py").u8string(),
                         "--cache", cache.u8string()}, cache / "waymax-setup.log");
  } else if (job == Job::Traffic) {
    const auto run = NewRun(cache / "runs");
    pending_result = run / "closed-loop.json";
    std::vector<std::string> command{runtime->python.u8string(), "-u", (tools / "waymax_review.py").u8string(),
      "--upstream", runtime->upstream.u8string(), "--first", std::to_string(first_record), "--scenes",
      std::to_string(case_count), "--steps", std::to_string(simulated_steps), "--output", pending_result.u8string()};
    if (!recording.empty()) command.insert(command.end(), {"--records", recording.u8string()});
    worker.StartCommand(command, run / "run.log");
  } else if (job == Job::VmaxSetup) {
    worker.StartCommand({runtime->python.u8string(), "-u", (tools / "vmax_pilot.py").u8string(),
                         "--prepare", cache.u8string(), "--waymax", runtime->upstream.u8string()},
                        cache / "vmax-setup.log");
  } else {
    if (!vmax_runtime) throw std::runtime_error("Prepare V-Max first");
    const bool paired = experiment == 1;
    const bool planners = experiment == 2;
    const auto run = NewRun(cache / (planners ? "planner-runs" : paired ? "matched-runs" : "ppo-runs"));
    pending_result = run / "results/vmax-pilot.json";
    std::vector<std::string> command{vmax_runtime->python.u8string(), "-u", (tools / "vmax_pilot.py").u8string(),
      "--run", pending_result.parent_path().u8string(), "--waymax", runtime->upstream.u8string(),
      "--upstream", vmax_runtime->upstream.u8string(), "--first", std::to_string(first_record),
      "--training-scenes", std::to_string(training_scenes), "--heldout-scenes", std::to_string(planners ? planner_scenes : heldout_scenes),
      "--transitions", std::to_string(paired ? matched_epochs * 320 : transitions)};
    if (paired) command.push_back("--paired");
    if (planners) command.push_back("--planners");
    if (!recording.empty()) command.insert(command.end(), {"--records", recording.u8string()});
    worker.StartCommand(command, run / "pilot.log");
  }
  active_job = job;
  error.clear();
  progress.clear();
  next_log = 0.;
  cancelled = false;
}

void PollJob(const fs::path& cache)
{
  if (!worker.Running()) return;
  worker.Poll();
  if (worker.Running()) {
    if (ImGui::GetTime() >= next_log) {
      const auto log = worker.LogTail(1500);
      const auto end = log.find_last_not_of("\r\n");
      if (end != std::string::npos) {
        const auto previous = log.rfind('\n', end);
        const auto start = previous == std::string::npos ? 0 : previous + 1;
        progress = log.substr(start, end - start + 1);
      }
      next_log = ImGui::GetTime() + .6;
    }
    return;
  }
  if (cancelled) return;
  if (worker.ExitCode().value_or(1) != 0) {
    const auto log = worker.LogTail(1800);
    throw std::runtime_error(log.empty() ? "The research job closed before saving a result" : log);
  }
  if (active_job == Job::WaymaxSetup) runtime = ReadRuntime(cache);
  else if (active_job == Job::VmaxSetup) vmax_runtime = ReadRuntime(cache, true);
  else OpenWaymaxReview(pending_result);
}

float Coordinate(const Json& value)
{
  const auto coordinate = value.get<float>();
  if (!std::isfinite(coordinate) || std::abs(coordinate) > 10000.f)
    throw std::runtime_error("Invalid coordinate in the closed-loop report");
  return coordinate;
}

Box ReadBox(const Json& row, bool ego)
{
  if (!row.is_array() || row.size() != (ego ? 5u : 7u)) throw std::runtime_error("Invalid simulated box");
  Box box;
  const std::size_t offset = ego ? 0 : 2;
  for (std::size_t i = 0; i < box.pose.size(); ++i) box.pose[i] = Coordinate(row.at(offset + i));
  if (!(box.pose[3] > 0.f && box.pose[4] > 0.f)) throw std::runtime_error("Simulated box has an invalid size");
  if (!ego) {
    box.id = row[0].get<int>();
    box.type = row[1].get<int>();
  }
  return box;
}

std::optional<double> Metric(const Json& metrics, const char* name)
{
  const auto& entry = metrics.at(name);
  if (entry.is_null()) return std::nullopt;
  const auto value = entry.get<double>();
  if (!std::isfinite(value) || value < 0.) throw std::runtime_error("Invalid Waymax metric value");
  return value;
}

Snapshot ReadSnapshot(const Json& item)
{
  Snapshot snap;
  snap.ego = ReadBox(item.at("ego"), true);
  if (!item.at("traffic").is_array() || item.at("traffic").size() > 128)
    throw std::runtime_error("Invalid simulated traffic");
  for (const auto& box : item.at("traffic")) snap.traffic.push_back(ReadBox(box, false));
  const auto& metrics = item.at("metrics");
  snap.overlap = Metric(metrics, "overlap");
  snap.offroad = Metric(metrics, "offroad");
  if (metrics.contains("run_red_light")) snap.red_light = Metric(metrics, "run_red_light");
  if (metrics.contains("log_divergence")) snap.divergence = Metric(metrics, "log_divergence");
  return snap;
}

Review ReadReview(const Json& report)
{
  Review result;
  const auto& protocol = report.at("protocol");
  result.step_s = protocol.at("step_s").get<double>();
  result.brake_m_s2 = protocol.at("brake_m_s2").get<double>();
  result.brake_start = protocol.at("brake_start").get<int>();
  result.brake_steps = protocol.at("brake_steps").get<int>();
  result.device = report.at("simulator").at("backend").get<std::string>();
  result.official_example = report.at("records").at("example_shard").get<bool>();
  if (!(result.step_s >= .01 && result.step_s <= 1. && result.brake_start >= 0 && result.brake_steps > 0 &&
        result.brake_steps <= 200 && result.brake_start <= 200) || !std::isfinite(result.brake_m_s2))
    throw std::runtime_error("Invalid closed-loop timing");
  const auto& cases = report.at("cases");
  if (!cases.is_array() || cases.empty() || cases.size() > 12) throw std::runtime_error("Invalid number of simulation cases");
  for (const auto& entry : cases) {
    Scenario scene;
    scene.id = entry.at("id").get<std::string>();
    scene.peak = entry.at("peak_reactive_response_m").get<double>();
    const auto& road = entry.at("roadgraph");
    if (!road.is_array() || road.size() > 30000) throw std::runtime_error("Invalid simulator road geometry");
    for (const auto& point : road) scene.road.push_back({Coordinate(point.at(0)), Coordinate(point.at(1))});
    const auto& frames = entry.at("frames");
    if (!frames.is_array() || frames.empty() || frames.size() > 81) throw std::runtime_error("Invalid simulator frame count");
    for (const auto& row : frames) {
      Frame frame;
      if (row.at("step") != scene.frames.size()) throw std::runtime_error("Simulation steps are out of order");
      const auto& reaction = row.at("idm_response");
      frame.response_m = reaction.at("m").get<double>();
      if (!reaction.at("vehicle").is_null()) frame.reactive_vehicle = reaction.at("vehicle").get<int>();
      if (!std::isfinite(frame.response_m) || frame.response_m < 0.)
        throw std::runtime_error("Invalid traffic response distance");
      for (std::size_t i = 0; i < kTraffic.size(); ++i) frame.traffic[i] = ReadSnapshot(row.at(kTraffic[i]));
      scene.frames.push_back(std::move(frame));
    }
    result.scenarios.push_back(std::move(scene));
  }
  return result;
}

PolicyReview ReadPolicyReview(const Json& report)
{
  PolicyReview result;
  result.paired = report.at("type") == "VMaxMatchedPolicy";
  result.planners = report.at("type") == "VMaxPlanners";
  const auto& policies = result.planners ? kPlanners : result.paired ? kMatchedPolicies : kPolicies;
  const auto& scenes = report.at("scenes");
  const auto train = scenes.at("train").get<std::vector<std::string>>();
  const auto test = scenes.at("heldout").get<std::vector<std::string>>();
  if ((result.planners ? !train.empty() : train.size() < 4) || train.size() > 128 || test.empty() || test.size() > 32 ||
      std::set<std::string>(train.begin(), train.end()).size() != train.size() ||
      std::find(train.begin(), train.end(), "") != train.end())
    throw std::runtime_error("Invalid V-Max training or validation scenes");
  result.training_scenes = static_cast<int>(train.size());
  result.device = report.at("device").get<std::string>();
  result.file = report.at("input").at("file").get<std::string>();
  const auto& training = report.at("training");
  if (!result.planners) result.steps = training.at("transitions").get<int>();
  if (result.planners) {
    if (!training.is_null() || !report.contains("replay")) throw std::runtime_error("Invalid planner experiment");
  } else if (result.paired) {
    const auto& control = training.at("policies").at("imitation");
    const auto& hybrid = training.at("policies").at("hybrid");
    result.updates = control.at("il_gradient_steps").get<int>();
    result.hybrid_il = hybrid.at("il_gradient_steps").get<int>();
    result.hybrid_rl = hybrid.at("rl_gradient_steps").get<int>();
    const auto hash = control.at("first_epoch_sha256").get<std::string>();
    if (result.steps <= 0 || result.steps % 640 != 0 ||
        control.at("transitions") != result.steps || hybrid.at("transitions") != result.steps ||
        hash.size() != 64 || hash.find_first_not_of("0123456789abcdef") != std::string::npos ||
        hash != hybrid.at("first_epoch_sha256") || control.at("rl_gradient_steps") != 0 ||
        result.updates != result.steps / 16 || result.hybrid_il != result.updates / 2 ||
        result.hybrid_rl != result.hybrid_il)
      throw std::runtime_error("The initial checkpoints or training budgets do not match");
  } else {
    result.first_steps = training.at("first_transitions").get<int>();
    result.updates = training.at("gradient_updates").get<int>();
    if (result.first_steps <= 0 || result.steps <= result.first_steps || result.updates <= 0)
      throw std::runtime_error("Invalid PPO training counts");
  }
  for (const auto& id : test) {
    if (id.empty() || std::find(train.begin(), train.end(), id) != train.end() ||
        std::any_of(result.scenarios.begin(), result.scenarios.end(), [&](const auto& row) { return row.id == id; }))
      throw std::runtime_error("V-Max scene IDs overlap or are duplicated");
    PolicyScenario scenario;
    scenario.id = id;
    const auto replay = report.contains("replay") ? &report.at("replay").at(id) : nullptr;
    if (replay) {
      const auto& road = replay->at("road");
      if (!road.is_array() || road.size() > 30000) throw std::runtime_error("Invalid V-Max road geometry");
      for (const auto& point : road) scenario.road.push_back({Coordinate(point.at(0)), Coordinate(point.at(1))});
    }
    for (std::size_t i = 0; i < kPolicies.size(); ++i) {
      const auto& item = report.at("metrics").at(policies[i]).at(id);
      auto& row = scenario.metrics[i];
      row.steps = item.at("episode_length").get<int>();
      if (row.steps < 0 || row.steps > 80) throw std::runtime_error("Invalid V-Max episode length");
      row.completed = Metric(item, "accuracy").value_or(0.) > .5;
      row.overlap = Metric(item, "overlap").value_or(0.) > .5;
      row.offroad = Metric(item, "offroad").value_or(0.) > .5;
      row.red_light = Metric(item, "run_red_light").value_or(0.) > .5;
      row.progress = Metric(item, "progress_ratio");
      row.score = Metric(item, "vmax_aggregate_score");
      if (item.contains("comfort")) row.comfort = Metric(item, "comfort");
      if (item.contains("warm_step_p95_ms")) row.step_ms = Metric(item, "warm_step_p95_ms");
      if (replay) {
        const auto& trajectory = replay->at("policies").at(policies[i]);
        if (!trajectory.is_array() || trajectory.size() != static_cast<std::size_t>(row.steps + 1))
          throw std::runtime_error("Invalid V-Max replay length");
        for (const auto& frame : trajectory) {
          auto& path = scenario.trajectories[i];
          path.push_back(ReadSnapshot(frame));
          if (result.planners && i == 2 && path.size() < trajectory.size())
            scenario.plans.push_back(rollout::ReadPlan(frame.at("plan"), path.back().ego));
        }
      }
    }
    result.scenarios.push_back(std::move(scenario));
  }
  return result;
}

template <typename Projection>
void DrawBox(ImDrawList* draw, const Box& box, ImU32 color, float thickness, const Projection& project)
{
  const float x = box.pose[0], y = box.pose[1], yaw = box.pose[2], length = box.pose[3], width = box.pose[4];
  const auto c = std::cos(yaw), s = std::sin(yaw);
  const auto corner = [&](float front, float left) { return project(x + c * front - s * left, y + s * front + c * left); };
  const ImVec2 corners[]{corner(length * .5f, width * .5f), corner(length * .5f, -width * .5f),
                         corner(-length * .5f, -width * .5f), corner(-length * .5f, width * .5f)};
  draw->AddPolyline(corners, 4, color, ImDrawFlags_Closed, thickness);
  if (thickness > 1.f) draw->AddLine(project(x, y), corner(length * .5f, 0.f), color, thickness);
}

constexpr std::array<ImU32, 3> kPolicyColors{IM_COL32(86, 211, 229, 255), IM_COL32(221, 181, 113, 255),
                                           IM_COL32(246, 115, 141, 255)};

void FocusPolicy(int index)
{
  traffic_policy = index;
  const auto& scene = policy_review.scenarios[policy_index];
  if (policy_review.planners && index == 2) playback.Seek(0);
  else playback.Seek(rollout::FirstEvent(scene.trajectories[index]).value_or(scene.metrics[index].steps));
}

void DrawPolicyMap(const PolicyScenario& scene)
{
  if (scene.trajectories[0].empty()) return;
  const auto& path = scene.trajectories[traffic_policy];
  const int last = static_cast<int>(path.size()) - 1;
  const auto event = rollout::FirstEvent(path);
  const auto now = ImGui::GetTime();
  playback.Tick(now);
  ImGui::BeginDisabled(!last);
  if (ImGui::Button(playback.until ? "Pause" : "Play", {65.f, 0.f})) {
    if (playback.until) playback.until.reset();
    else playback.Play(last, now);
  }
  ImGui::SameLine();
  ImGui::SetNextItemWidth(std::clamp(ImGui::GetContentRegionAvail().x - 295.f, 85.f, 460.f));
  if (ImGui::SliderInt("##Policy step", &playback.step, 0, last, "Step %d", ImGuiSliderFlags_AlwaysClamp))
    playback.until.reset();
  ImGui::SameLine();
  ImGui::Text("%.1f / %.1f s", playback.step * .1, last * .1);
  if (event) {
    ImGui::SameLine();
    if (ImGui::Button("Replay incident")) {
      playback.Seek(std::max(0, *event - 10));
      playback.Play(*event, now);
    }
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Replay up to one second before the first event and pause there");
  }
  ImGui::EndDisabled();
  const int policy_frame = playback.step;
  const auto& traffic = path[policy_frame];
  const auto color = ImGui::ColorConvertU32ToFloat4(kPolicyColors[traffic_policy]);
  ImGui::TextColored(color, "%s", policy_review.Labels()[traffic_policy]);
  if (policy_frame > 0 && rollout::HasEvent(traffic)) {
    if (traffic.offroad > .5) { ImGui::SameLine(); ImGui::TextUnformatted("Off road"); }
    if (traffic.red_light > .5) { ImGui::SameLine(); ImGui::TextUnformatted("Red light"); }
    if (traffic.overlap > .5) {
      std::string ids;
      for (const auto& box : traffic.traffic)
        if (rollout::Intersects(traffic.ego, box)) ids += " #" + std::to_string(box.id);
      ImGui::SameLine();
      ImGui::Text("Box overlap%s", ids.empty() ? " (ID unknown)" : ids.c_str());
    }
  }
  if (traffic_policy && policy_frame < static_cast<int>(scene.trajectories[0].size())) {
    const auto& expert = scene.trajectories[0][policy_frame].ego.pose;
    ImGui::SameLine();
    ImGui::TextDisabled("%.2f m from Expert", std::hypot(expert[0] - traffic.ego.pose[0], expert[1] - traffic.ego.pose[1]));
  }
  const auto* plan = traffic_policy == 2 && policy_frame < static_cast<int>(scene.plans.size())
      ? &scene.plans[policy_frame] : nullptr;
  if (plan) {
    ImGui::SameLine();
    ImGui::Checkbox("15 proposals", &show_proposals);
    ImGui::SameLine();
    ImGui::TextDisabled("Best #%d   %.3f", plan->chosen + 1, plan->scores[plan->chosen]);
    if (plan->braking) {
      ImGui::SameLine();
      ImGui::TextColored({1.f,.68f,.25f,1.f}, "Brake override");
    }
    if (!show_proposals) plan = nullptr;
  }
  const float height = std::clamp(ImGui::GetContentRegionAvail().y - 5.f, 175.f, 490.f);
  ImGui::InvisibleButton("##PPO scene", {std::max(1.f, ImGui::GetContentRegionAvail().x), height});
  const auto min = ImGui::GetItemRectMin(), max = ImGui::GetItemRectMax();
  const auto& center = traffic.ego.pose;
  const bool inspect_overlap = event && path[*event].overlap > .5;
  float scale = std::min(max.x - min.x, max.y - min.y) / (inspect_overlap ? 22.f : 40.f);
  auto cx = center[0], cy = center[1];
  if (plan) {
    auto x1 = cx - 8.f, x2 = cx + 8.f, y1 = cy - 8.f, y2 = cy + 8.f;
    for (const auto& candidate : plan->paths) for (const auto& pt : candidate) {
      x1 = std::min(x1, pt[0]); x2 = std::max(x2, pt[0]);
      y1 = std::min(y1, pt[1]); y2 = std::max(y2, pt[1]);
    }
    cx = (x1 + x2) * .5f; cy = (y1 + y2) * .5f;
    scale = std::min((max.x - min.x) / (x2 - x1 + 12.f), (max.y - min.y) / (y2 - y1 + 12.f));
  }
  const auto project = [&](float x, float y) {
    return ImVec2{(min.x + max.x) * .5f + (x - cx) * scale,
                  (min.y + max.y) * .5f - (y - cy) * scale};
  };
  auto* draw = ImGui::GetWindowDrawList();
  draw->AddRectFilled(min, max, IM_COL32(13, 19, 25, 255), 6.f);
  draw->PushClipRect(min, max, true);
  for (const auto& point : scene.road) {
    const auto pixel = project(point[0], point[1]);
    if (pixel.x >= min.x && pixel.x <= max.x && pixel.y >= min.y && pixel.y <= max.y)
      draw->AddCircleFilled(pixel, .75f, IM_COL32(128, 153, 171, 104), 5);
  }
  for (const auto& box : traffic.traffic) {
    const bool hit = policy_frame > 0 && traffic.overlap > .5 && rollout::Intersects(traffic.ego, box);
    DrawBox(draw, box, hit ? IM_COL32(255, 94, 49, 255) : IM_COL32(189, 209, 224, 155), hit ? 3.f : 1.f, project);
  }
  for (std::size_t side = 0; side < kPolicies.size(); ++side) {
    const auto& trajectory = scene.trajectories[side];
    const auto step = std::min(policy_frame, static_cast<int>(trajectory.size()) - 1);
    for (int i = 1; i <= step; ++i) {
      const auto& a = trajectory[i - 1].ego.pose;
      const auto& b = trajectory[i].ego.pose;
      draw->AddLine(project(a[0], a[1]), project(b[0], b[1]), kPolicyColors[side], 2.f);
    }
    if (policy_frame == step && side != static_cast<std::size_t>(traffic_policy))
      DrawBox(draw, trajectory[step].ego, (kPolicyColors[side] & ~IM_COL32_A_MASK) | IM_COL32(0, 0, 0, 135), 1.f, project);
  }
  if (plan) {
    const auto line = [&](int candidate, ImU32 tint, float weight) {
      ImVec2 pixels[11];
      for (int i = 0; i < 11; ++i) {
        const auto& pt = plan->paths[candidate][i];
        pixels[i] = project(pt[0], pt[1]);
      }
      draw->AddPolyline(pixels, 11, tint, ImDrawFlags_None, weight);
      draw->AddCircleFilled(pixels[10], weight + 1.f, tint);
    };
    for (int i = 0; i < 15; ++i)
      if (i != plan->chosen) line(i, IM_COL32(154,178,218,101), 1.f);
    const auto tint = plan->braking ? IM_COL32(255,167,70,255) : IM_COL32(100,244,171,255);
    line(plan->chosen, tint, 2.5f);
    draw->AddText({min.x + 10.f, min.y + 9.f}, tint, plan->braking ? "4 s proposal · overridden" : "4 s proposal");
  }
  DrawBox(draw, traffic.ego, kPolicyColors[traffic_policy], 2.5f, project);
  const ImVec2 tick{min.x + 14.f, max.y - 15.f};
  const ImVec2 end{tick.x + 5.f * scale, tick.y};
  constexpr auto ruler = IM_COL32(190, 203, 220, 235);
  draw->AddLine(tick, end, ruler, 2.f);
  draw->AddText({end.x + 6.f, end.y - ImGui::GetFontSize() * .5f}, ruler, "5 m");
  draw->PopClipRect();
}

void DrawPolicyReview()
{
  if (policy_review.scenarios.empty()) return;
  if (ImGui::TreeNode("Run details")) {
    ImGui::TextWrapped("%s  ·  %s", policy_review.file.c_str(), policy_review.device.c_str());
    if (policy_review.planners) ImGui::TextDisabled("%zu scenes  ·  Route derived from recording", policy_review.scenarios.size());
    else ImGui::TextDisabled("%d training scenes  ·  %zu held out  ·  %d transitions  ·  %d gradient updates",
                        policy_review.training_scenes, policy_review.scenarios.size(), policy_review.steps, policy_review.updates);
    if (policy_review.paired)
      ImGui::TextDisabled("BC + SAC  ·  %d imitation updates  ·  %d reinforcement updates", policy_review.hybrid_il, policy_review.hybrid_rl);
    ImGui::TreePop();
  }
  ImGui::SetNextItemWidth(245.f);
  if (ImGui::BeginCombo(policy_review.planners ? "Scene" : "Held-out scene", policy_review.scenarios[policy_index].id.c_str())) {
    for (std::size_t i = 0; i < policy_review.scenarios.size(); ++i) {
      ImGui::PushID(static_cast<int>(i));
      if (ImGui::Selectable(policy_review.scenarios[i].id.c_str(), i == static_cast<std::size_t>(policy_index))) {
        policy_index = static_cast<int>(i);
        FocusPolicy(traffic_policy);
      }
      ImGui::PopID();
    }
    ImGui::EndCombo();
  }
  constexpr auto flags = ImGuiTableFlags_BordersInnerH | ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingStretchProp;
  const auto& labels = policy_review.Labels();
  const auto& current = policy_review.scenarios[policy_index];
  const bool replay = !current.trajectories[0].empty();
  const int common = rollout::CommonSteps(current.trajectories);
  if (replay) {
    if (ImGui::GetContentRegionAvail().x > 745.f) ImGui::SameLine(0.f, 22.f);
    if (common) ImGui::TextDisabled("Select a row to replay  ·  ADE vs Expert over %.1f s", common * .1);
    else ImGui::TextDisabled("Select a row to view its first event or finish");
  }
  const auto width = std::max(890.f, ImGui::GetContentRegionAvail().x);
  if (!ImGui::BeginTable("Policy metrics", common ? 8 : 7, flags | ImGuiTableFlags_ScrollX,
                         {0, ImGui::GetTextLineHeightWithSpacing() * 5.f}, width)) return;
  for (auto label : {"Policy", "Simulated", "Episode outcome"}) ImGui::TableSetupColumn(label);
  if (common) ImGui::TableSetupColumn("ADE");
  for (auto label : {"Progress", "Comfort", "Step p95", "V-Max score"}) ImGui::TableSetupColumn(label);
  ImGui::TableHeadersRow();
  if (common && ImGui::TableGetHoveredColumn() == 3)
    ImGui::SetTooltip("Mean distance to Expert over the first %.1f s shared by all policies", common * .1);
  if (ImGui::TableGetHoveredColumn() == (common ? 6 : 5))
    ImGui::SetTooltip("Policy and simulator step, excluding the first step of each scene");
  for (std::size_t step = 0; step < kPolicies.size(); ++step) {
    const auto& item = current.metrics[step];
    ImGui::TableNextColumn();
    const auto color = ImGui::ColorConvertU32ToFloat4(kPolicyColors[step]);
    std::string name = labels[step];
    if (step && !policy_review.paired && !policy_review.planners) name += " · " + std::to_string(step == 1 ? policy_review.first_steps : policy_review.steps) + " steps";
    if (replay) {
      ImGui::PushStyleColor(ImGuiCol_Text, color);
      if (ImGui::Selectable(name.c_str(), static_cast<int>(step) == traffic_policy,
                            ImGuiSelectableFlags_SpanAllColumns | ImGuiSelectableFlags_DontClosePopups))
        FocusPolicy(static_cast<int>(step));
      ImGui::PopStyleColor();
    } else ImGui::TextColored(color, "%s", name.c_str());
    ImGui::TableNextColumn();
    ImGui::Text("%.1f s", item.steps * .1);
    ImGui::TableNextColumn();
    if (item.completed) ImGui::TextUnformatted("Completed");
    else {
      if (item.overlap) ImGui::TextUnformatted("Box overlap");
      if (item.offroad) ImGui::TextUnformatted("Off road");
      if (item.red_light) ImGui::TextUnformatted("Red light");
      if (!item.overlap && !item.offroad && !item.red_light) ImGui::TextUnformatted("Ended early");
    }
    ImGui::TableNextColumn();
    if (common) {
      const auto ade = rollout::ExpertADE(current.trajectories, step);
      if (ade) ImGui::Text("%.2f m", *ade);
      else ImGui::TextDisabled("Reference");
      ImGui::TableNextColumn();
    }
    if (item.progress) ImGui::Text("%.1f%%", *item.progress * 100.);
    else ImGui::TextDisabled("–");
    ImGui::TableNextColumn();
    if (item.comfort) ImGui::Text("%.2f", *item.comfort);
    else ImGui::TextDisabled("–");
    ImGui::TableNextColumn();
    if (item.step_ms) ImGui::Text("%.2f ms", *item.step_ms);
    else ImGui::TextDisabled("–");
    ImGui::TableNextColumn();
    if (item.score) ImGui::Text("%.3f", *item.score);
    else ImGui::TextDisabled("–");
  }
  ImGui::EndTable();
  DrawPolicyMap(current);
}

void DrawScene(const Scenario& scene, const Frame& frame, std::size_t side, float height)
{
  const char* name = side == 0 ? "Recorded traffic" : "Reactive traffic · IDM";
  ImGui::TextUnformatted(name);
  ImGui::InvisibleButton("##Waymax scene", {std::max(1.f, ImGui::GetContentRegionAvail().x), height});
  const auto min = ImGui::GetItemRectMin(), max = ImGui::GetItemRectMax();
  const auto& view_center = frame.traffic[0].ego.pose;
  const float scale = std::min(max.x - min.x, max.y - min.y) / 85.f;
  const auto project = [&](float x, float y) {
    return ImVec2{(min.x + max.x) * .5f + (x - view_center[0]) * scale,
                  (min.y + max.y) * .5f - (y - view_center[1]) * scale};
  };
  auto* draw = ImGui::GetWindowDrawList();
  draw->AddRectFilled(min, max, IM_COL32(13, 19, 25, 255), 6.f);
  draw->PushClipRect(min, max, true);
  for (const auto& point : scene.road) {
    const auto pixel = project(point[0], point[1]);
    if (pixel.x >= min.x && pixel.x <= max.x && pixel.y >= min.y && pixel.y <= max.y)
      draw->AddCircleFilled(pixel, .8f, IM_COL32(128, 153, 171, 104), 5);
  }
  const auto& state = frame.traffic[side];
  for (const auto& box : state.traffic) {
    const bool focus = frame.response_m > .05 && frame.reactive_vehicle == box.id;
    DrawBox(draw, box, focus ? IM_COL32(255, 180, 89, 255) : IM_COL32(189, 209, 224, 190), focus ? 2.f : 1.f, project);
  }
  DrawBox(draw, state.ego, IM_COL32(82, 215, 246, 255), 2.f, project);
  draw->PopClipRect();
  const auto event = [](const std::optional<double>& score) { return !score ? "–" : *score > .5 ? "Yes" : "No"; };
  ImGui::Text("Overlap %s   ·   Off-road %s", event(state.overlap), event(state.offroad));
  if (state.divergence) ImGui::TextDisabled("%.2f m from logged ego position", *state.divergence);
}
}

void OpenWaymaxReview(const fs::path& report)
{
  if (fs::file_size(report) > 90 * 1024 * 1024) throw std::runtime_error("Choose a smaller closed-loop report");
  std::ifstream file(report);
  const auto data = Json::parse(file);
  const auto type = data.at("type").get<std::string>();
  if (data.at("schema_version") != 1 || (type != "WaymaxClosedLoopReview" && type != "VMaxPpoPilot" && type != "VMaxMatchedPolicy" && type != "VMaxPlanners"))
    throw std::runtime_error("Choose a Waymax or V-Max report");
  if (type != "WaymaxClosedLoopReview") {
    policy_review = ReadPolicyReview(data);
    experiment = policy_review.planners ? 2 : policy_review.paired ? 1 : 0;
    policy_index = 0;
    FocusPolicy(2);
    select_policy_tab = true;
  } else {
    review = ReadReview(data);
    scenario_index = 0;
    const auto& frames = review.scenarios.front().frames;
    const auto peak = std::max_element(frames.begin(), frames.end(),
      [](const auto& a, const auto& b) { return a.response_m < b.response_m; });
    frame_index = static_cast<int>(std::distance(frames.begin(), peak));
    select_policy_tab = false;
  }
  showing = true;
  playing = false;
  error.clear();
}

void OpenWaymaxExample(const fs::path& cache, bool ppo)
{
  startup_cache = cache;
  try {
    runtime = ReadRuntime(cache);
    if (ppo) vmax_runtime = ReadRuntime(cache, true);
    Start(cache, ppo ? Job::Pilot : Job::Traffic);
  } catch (const std::exception& issue) {
    error = issue.what();
  }
  select_policy_tab = ppo;
  showing = true;
}

void DrawWaymaxReviewMenu(bool busy)
{
  if (ImGui::MenuItem("Closed-loop driving…", nullptr, false, !busy && !picker.Active())) showing = true;
}

void DrawWaymaxReview(const fs::path& default_cache)
{
  const auto& cache = startup_cache.empty() ? default_cache : startup_cache;
  try {
    PollJob(cache);
    if (auto choice = picker.Poll()) {
      if (!choice->error.empty()) throw std::runtime_error(choice->error);
      if (!choice->path.empty()) {
        if (picking == Pick::Report) OpenWaymaxReview(choice->path);
        else recording = std::move(choice->path);
      }
    }
  } catch (const std::exception& issue) {
    error = issue.what();
    showing = true;
  }
  if (std::exchange(showing, false)) {
    ImGui::OpenPopup(kTitle);
    if (!worker.Running() && !cache.empty()) {
      try {
        runtime = ReadRuntime(cache);
        vmax_runtime = ReadRuntime(cache, true);
      }
      catch (const std::exception& issue) { error = issue.what(); }
    }
  }
  if (!ImGui::IsPopupOpen(kTitle)) return;
  const auto view = ImGui::GetMainViewport()->WorkSize;
  ImGui::SetNextWindowSize({std::min(1060.f, view.x - 24.f), std::min(750.f, view.y - 24.f)}, ImGuiCond_Appearing);
  if (!ImGui::BeginPopupModal(kTitle)) return;
  ImGui::BeginDisabled(worker.Running() || picker.Active());
  if (ImGui::Button("Close")) {
    playing = false;
    playback.until.reset();
    ImGui::CloseCurrentPopup();
  }
  ImGui::SameLine();
  const auto choose = [&](Pick kind, const fs::path& start) {
    try {
      picking = kind;
      picker.OpenFile(fs::is_directory(start) ? start : fs::current_path());
    } catch (const std::exception& issue) { error = issue.what(); }
  };
  if (ImGui::Button("Open report…")) choose(Pick::Report, cache);
  const auto launch = [&](const char* label, Job job) {
    ImGui::BeginDisabled(cache.empty() || worker.Running() || picker.Active());
    if (ImGui::Button(label)) {
      try { Start(cache, job); }
      catch (const std::exception& issue) { error = issue.what(); }
    }
    ImGui::EndDisabled();
  };
  if (!runtime) {
    ImGui::SameLine();
    launch("Prepare Waymax", Job::WaymaxSetup);
  }
  if (runtime && ImGui::TreeNode("Recording")) {
    if (ImGui::Button("Choose TFRecord…")) choose(Pick::Recording, recording.parent_path());
    if (!recording.empty()) {
      ImGui::SameLine();
      if (ImGui::SmallButton("Official example")) recording.clear();
    }
    ImGui::TextDisabled("%s", recording.empty() ? "Official Waymax example" : recording.filename().u8string().c_str());
    ImGui::SetNextItemWidth(110.f);
    if (ImGui::InputInt("First record", &first_record)) first_record = std::max(0, first_record);
    ImGui::TreePop();
  }
  ImGui::EndDisabled();
  if (worker.Running()) {
    ImGui::TextWrapped("%s", cancelled ? "Stopping…" : progress.empty() ?
        (active_job == Job::Traffic ? "Running the simulation…" : "Starting the research job…") : progress.c_str());
    ImGui::BeginDisabled(cancelled);
    if (ImGui::SmallButton("Cancel")) { cancelled = true; worker.Cancel(); }
    ImGui::EndDisabled();
  }
  if (!error.empty()) ImGui::TextWrapped("%s", error.c_str());
  if (!ImGui::BeginTabBar("Closed-loop methods")) {
    ImGui::EndPopup();
    return;
  }
  const auto select = [&](bool policy) {
    return select_policy_tab == policy ? ImGuiTabItemFlags_SetSelected : ImGuiTabItemFlags_None;
  };
  if (ImGui::BeginTabItem("Traffic response", nullptr, select(false))) {
    if (select_policy_tab == false) select_policy_tab.reset();
    if (runtime) {
      launch(recording.empty() ? "Run official example" : "Run recording", Job::Traffic);
      ImGui::BeginDisabled(worker.Running());
      if (ImGui::TreeNode("Simulation settings")) {
        ImGui::SetNextItemWidth(110.f);
        ImGui::SliderInt("Scenes", &case_count, 1, 12, "%d", ImGuiSliderFlags_AlwaysClamp);
        ImGui::SetNextItemWidth(110.f);
        ImGui::SliderInt("Steps", &simulated_steps, 20, 80, "%d", ImGuiSliderFlags_AlwaysClamp);
        ImGui::TreePop();
      }
      ImGui::EndDisabled();
    }
    playback.until.reset();
    DrawTrafficReview();
    ImGui::EndTabItem();
  }
  if (ImGui::BeginTabItem("Driving policies", nullptr, select(true))) {
    if (select_policy_tab == true) select_policy_tab.reset();
    if (runtime && !vmax_runtime) launch("Prepare V-Max", Job::VmaxSetup);
    if (runtime && vmax_runtime) {
      ImGui::BeginDisabled(worker.Running());
      ImGui::SetNextItemWidth(245.f);
      ImGui::Combo("Experiment", &experiment, "PPO checkpoints\0Imitation vs BC + SAC\0IDM vs PDM\0");
      ImGui::EndDisabled();
      ImGui::SameLine();
      launch(experiment == 2 ? "Compare planners" : "Train and evaluate", Job::Pilot);
      ImGui::BeginDisabled(worker.Running());
      if (experiment == 2) {
        ImGui::SameLine();
        ImGui::SetNextItemWidth(105.f);
        ImGui::SliderInt("Scenes", &planner_scenes, 1, 32, "%d", ImGuiSliderFlags_AlwaysClamp);
      } else if (ImGui::TreeNode("Training settings")) {
        ImGui::SetNextItemWidth(110.f);
        ImGui::SliderInt("Training scenes", &training_scenes, 4, 128, "%d", ImGuiSliderFlags_AlwaysClamp);
        ImGui::SetNextItemWidth(110.f);
        ImGui::SliderInt("Held-out scenes", &heldout_scenes, 1, 32, "%d", ImGuiSliderFlags_AlwaysClamp);
        ImGui::SetNextItemWidth(110.f);
        if (experiment == 1) {
          if (ImGui::InputInt("Epochs per policy", &matched_epochs, 2))
            matched_epochs = std::clamp(matched_epochs, 2, 204) / 2 * 2;
          ImGui::TextDisabled("%d transitions per policy", matched_epochs * 320);
        } else if (ImGui::InputInt("Target transitions", &transitions, 64)) transitions = std::clamp(transitions, 64, 65536);
        ImGui::TreePop();
      }
      ImGui::EndDisabled();
    }
    playing = false;
    DrawPolicyReview();
    ImGui::EndTabItem();
  }
  ImGui::EndTabBar();
  ImGui::EndPopup();
}

namespace {
void DrawTrafficReview()
{
    if (review.scenarios.empty()) return;
    ImGui::TextDisabled("Waymax · %s · %.0f Hz%s", review.device.c_str(), 1. / review.step_s,
                        review.official_example ? " · Official example" : "");
    ImGui::SetNextItemWidth(265.f);
    if (ImGui::BeginCombo("Scenario", review.scenarios[scenario_index].id.c_str())) {
      for (std::size_t i = 0; i < review.scenarios.size(); ++i) {
        const auto& item = review.scenarios[i];
        ImGui::PushID(static_cast<int>(i));
        if (ImGui::Selectable(item.id.c_str(), scenario_index == static_cast<int>(i))) {
          scenario_index = static_cast<int>(i);
          frame_index = 0;
          playing = false;
        }
        ImGui::PopID();
      }
      ImGui::EndCombo();
    }
    const auto& scene = review.scenarios[scenario_index];
    const int last = static_cast<int>(scene.frames.size()) - 1;
    if (ImGui::Button(playing ? "Pause" : "Play")) {
      playing = !playing;
      if (playing && frame_index == last) frame_index = 0;
      next_frame = ImGui::GetTime() + review.step_s;
    }
    if (playing && ImGui::GetTime() >= next_frame) {
      frame_index = std::min(frame_index + 1, last);
      playing = frame_index < last;
      next_frame += review.step_s;
    }
    ImGui::SameLine();
    ImGui::SetNextItemWidth(std::clamp(ImGui::GetContentRegionAvail().x * .55f, 110.f, 450.f));
    if (ImGui::SliderInt("Step", &frame_index, 0, last)) playing = false;
    const auto& frame = scene.frames[frame_index];
    ImGui::TextWrapped("%.1f s   ·   Reactive traffic moved %.2f m vs. the run without braking   ·   Peak %.2f m",
                frame_index * review.step_s, frame.response_m, scene.peak);
    ImGui::TextDisabled("Ego braking probe %.1f–%.1f s · up to %.1f m/s²",
        review.brake_start * review.step_s, (review.brake_start + review.brake_steps) * review.step_s, review.brake_m_s2);
    constexpr ImGuiTableFlags flags = ImGuiTableFlags_SizingStretchSame;
    const float height = std::clamp(ImGui::GetContentRegionAvail().y - 70.f, 150.f, 450.f);
    if (ImGui::BeginTable("Traffic modes", 2, flags)) {
      for (std::size_t side = 0; side < kTraffic.size(); ++side) {
        ImGui::TableNextColumn();
        ImGui::PushID(static_cast<int>(side));
        DrawScene(scene, frame, side, height);
        ImGui::PopID();
      }
      ImGui::EndTable();
    }
}
}
}
