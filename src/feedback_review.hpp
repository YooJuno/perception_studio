#pragma once

#include <algorithm>
#include <array>
#include <set>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace perception::feedback {
namespace fs = std::filesystem;
using Json = nlohmann::json;

struct Frame {
  double error{};
  std::optional<double> support, camera_delta, lidar_delta;
};

struct Policy {
  std::string outcome;
  std::optional<double> ade, jerk, latency, progress;
  std::vector<Frame> frames;
};

struct Segment {
  std::string label;
  double common{}, duration{};
  std::vector<Policy> policies;
  std::vector<double> times;
};

struct Score {
  double ade{}, fde{};
};

struct Training {
  int frames{}, epochs{};
  double ade{}, fde{}, ridge_ade{}, ridge_fde{};
  std::string device;
  std::set<std::string> scenes;
  std::optional<std::array<Score, 3>> checks;
};

struct Review {
  fs::path root;
  std::string dataset;
  bool annotations{};
  std::optional<Training> network;
  std::vector<Segment> segments;
  std::vector<std::string> skipped;
  int selected{}, policy{2}, step{};
  bool playing{}, totals{};
  double start{};

  int LargestDifference(bool improvement) const {
    int best = -1;
    double largest = 0.;
    if (!network) return best;
    for (int i = 0; i < static_cast<int>(segments.size()); ++i) {
      const auto& models = segments[i].policies;
      if (!models[2].ade || !models[4].ade) continue;
      const auto gain = (*models[2].ade - *models[4].ade) * (improvement ? 1. : -1.);
      if (gain > largest) { largest = gain; best = i; }
    }
    return best;
  }

  fs::path Image() const {
    return root / (std::to_string(selected) + "-" + std::to_string(policy) + "-" + std::to_string(step) + ".jpg");
  }
};

inline double Number(const Json& value)
{
  const auto number = value.get<double>();
  if (!std::isfinite(number)) throw std::runtime_error("Non-finite feedback value");
  return number;
}

inline std::optional<double> Metric(const Json& value)
{
  if (value.is_null()) return std::nullopt;
  return Number(value);
}

inline Review Parse(const Json& report, const fs::path& file)
{
  const auto& rows = report.at("segments");
  const bool neural = report.at("schema_version") == 2;
  auto names = Json::array({"motion", "logged", "fusion", "blend"});
  if (neural) names.push_back("neural");
  if (report.at("type") != "SensorFeedback" || (!neural && report.at("schema_version") != 1) ||
      (report.at("dataset") != "nuscenes" && report.at("dataset") != "kitti-raw") ||
      report.at("traffic") != "recorded" ||
      report.at("policies") != names ||
      !rows.is_array() || rows.empty() || rows.size() > 4096)
    throw std::runtime_error("Invalid sensor feedback comparison");
  Review review;
  if (neural) {
    const auto& model = report.at("network");
    Training record{model.at("frames").get<int>(), model.at("epochs").get<int>(),
                    Number(model.at("ade_m")), Number(model.at("fde_m")),
                    Number(model.at("ridge_ade_m")), Number(model.at("ridge_fde_m")),
                    model.at("device").get<std::string>(), {}, {}};
    if (record.frames <= 0 || record.epochs <= 0 || record.ade < 0 || record.fde < 0 ||
        record.ridge_ade < 0 || record.ridge_fde < 0 || (record.device != "cpu" && record.device != "cuda"))
      throw std::runtime_error("Invalid fusion training results");
    const auto& folds = model.at("folds");
    if (!folds.is_array() || folds.size() < 2 || folds.size() > 4096)
      throw std::runtime_error("Invalid number of training splits");
    for (const auto& fold : folds) {
      if (!record.scenes.insert(fold.at("test_scene").get<std::string>()).second)
        throw std::runtime_error("Repeated evaluation scene");
    }
    if (folds.front().contains("input_check")) record.checks.emplace();
    double ade = 0., fde = 0.;
    int frames = 0;
    for (const auto& fold : folds) {
      const auto scene = fold.at("test_scene").get<std::string>();
      const int count = fold.at("test_frames").get<int>();
      const auto train = fold.at("training_scenes").get<std::set<std::string>>();
      const double a = Number(fold.at("ade_m")), f = Number(fold.at("fde_m"));
      if (count <= 0 || count > record.frames - frames || a < 0 || f < 0 ||
          fold.at("training_frames") != record.frames - count || train.count(scene) ||
          train.size() + 1 != record.scenes.size() || train.size() != fold.at("training_scenes").size() ||
          !std::includes(record.scenes.begin(), record.scenes.end(), train.begin(), train.end()))
        throw std::runtime_error("Inconsistent fusion training split");
      if (fold.contains("input_check") != record.checks.has_value())
        throw std::runtime_error("Missing sensor check for a training split");
      if (record.checks) {
        std::size_t i = 0;
        for (const auto* name : {"camera", "lidar", "both"}) {
          const auto& score = fold.at("input_check").at(name);
          const auto ma = Number(score.at("ade_m")), mf = Number(score.at("fde_m"));
          if (ma < 0. || mf < 0.) throw std::runtime_error("Invalid sensor check");
          auto& avg = (*record.checks)[i++];
          avg.ade += ma * count / record.frames;
          avg.fde += mf * count / record.frames;
        }
      }
      frames += count;
      ade += count * a;
      fde += count * f;
    }
    if (frames != record.frames || std::abs(ade / frames - record.ade) > 1e-6 ||
        std::abs(fde / frames - record.fde) > 1e-6)
      throw std::runtime_error("Fusion forecast metrics do not match the training splits");
    review.network = record;
    review.policy = 4;
  }
  review.root = file.parent_path();
  review.dataset = report.at("dataset") == "nuscenes" ? "nuScenes" : "KITTI Raw";
  review.annotations = report.at("annotated_boxes").get<bool>();
  if (review.annotations && report.at("dataset") != "nuscenes")
    throw std::runtime_error("Unexpected contact labels");
  review.skipped = report.at("skipped_scenes").get<std::vector<std::string>>();
  for (const auto& row : rows) {
    Segment segment;
    segment.policies.resize(names.size());
    if (review.network && !review.network->scenes.count(row.at("scene").get<std::string>()))
      throw std::runtime_error("Missing training split for feedback segment");
    segment.label = std::to_string(review.segments.size()+1) + " · " + row.at("scene").get<std::string>();
    segment.common = Number(row.at("common_s"));
    segment.duration = Number(row.at("horizon_s"));
    for (const auto& reference : row.at("reference")) {
      const auto t = Number(reference.at(0));
      if (segment.times.empty() ? t != 0. : t <= segment.times.back() || t - segment.times.back() > .750001)
        throw std::runtime_error("Feedback clock mismatch");
      segment.times.push_back(t);
    }
    if (segment.times.empty() || segment.times.size() > 4096 || segment.times.back() > segment.duration + 1e-6 ||
        row.at("traces").size() != names.size() || row.at("summaries").size() != names.size())
      throw std::runtime_error("Invalid feedback duration or policy count");
    auto common = segment.times.size();
    for (std::size_t i = 0; i < names.size(); ++i) {
      auto& policy = segment.policies[i];
      const auto& summary = row.at("summaries").at(i);
      const auto& trace = row.at("traces").at(i);
      policy.ade = Metric(summary.at("ade_m"));
      policy.jerk = Metric(summary.at("jerk_rms"));
      policy.latency = Metric(summary.at("policy_p95_ms"));
      policy.progress = Metric(summary.at("progress"));
      policy.outcome = summary.at("outcome").get<std::string>();
      if (policy.outcome != "complete" && policy.outcome != "view limit" &&
          policy.outcome != "pose limit" && policy.outcome != "overlap")
        throw std::runtime_error("Unknown feedback termination");
      if (policy.outcome == "overlap" && !review.annotations)
        throw std::runtime_error("Feedback overlap without contact labels");
      if (!trace.is_array() || trace.empty() || trace.size() > segment.times.size() ||
          std::abs(segment.times[trace.size()-1] - Number(summary.at("seconds"))) > 1e-6 ||
          policy.outcome != trace.back().at("outcome"))
        throw std::runtime_error("Feedback trace and summary disagree");
      common = std::min(common, trace.size());
      for (const auto& step : trace) {
        const auto support = Metric(step.at("support"));
        const auto error = Number(step.at("error_m"));
        if ((support && (*support < 0 || *support > 1)) || error < 0)
          throw std::runtime_error("Invalid view coverage or position error");
        Frame frame{error, support, {}, {}};
        if (step.contains("camera_delta_m") || step.contains("lidar_delta_m")) {
          frame.camera_delta = Number(step.at("camera_delta_m"));
          frame.lidar_delta = Number(step.at("lidar_delta_m"));
          if (!support || i < 2 || !step.contains("plan") || *frame.camera_delta < 0 || *frame.lidar_delta < 0)
            throw std::runtime_error("Invalid sensor sensitivity");
        }
        policy.frames.push_back(frame);
      }
    }
    if (std::abs(segment.common - segment.times[common-1]) > 1e-6)
      throw std::runtime_error("Invalid shared feedback horizon");
    for (const auto& policy : segment.policies) {
      if (policy.outcome == "complete" && std::abs(segment.times[policy.frames.size()-1] - segment.duration) > 1e-6)
        throw std::runtime_error("Incomplete feedback segment marked complete");
      double total = 0.;
      for (std::size_t i = 1; i < common; ++i) total += policy.frames[i].error;
      if ((common > 1) != policy.ade.has_value() ||
          (common > 1 && std::abs(total / (common-1) - *policy.ade) > 1e-6))
        throw std::runtime_error("Feedback error differs from the common horizon");
    }
    review.segments.push_back(std::move(segment));
  }
  if (review.network) {
    // Start with the longest available neural rollout, even if every run terminated early.
    const auto duration = [](const Segment& s) { return s.times[s.policies[4].frames.size()-1]; };
    const auto longest = std::max_element(review.segments.begin(), review.segments.end(),
                                        [&](const auto& a, const auto& b) { return duration(a) < duration(b); });
    review.selected = static_cast<int>(std::distance(review.segments.begin(), longest));
  }
  return review;
}

inline Review Read(const fs::path& file)
{
  if (fs::file_size(file) > 64 * 1024 * 1024) throw std::runtime_error("Feedback report too large");
  std::ifstream source(file);
  return Parse(Json::parse(source), file);
}

struct Recent {
  fs::path file;
  std::string label;
  std::string dataset;
  bool cases{};
};

inline std::vector<Recent> RecentRuns(const fs::path& folder)
{
  std::vector<std::pair<fs::file_time_type, fs::path>> files;
  std::error_code ec;
  if (folder.empty() || !fs::is_directory(folder, ec)) return {};
  for (const auto& entry : fs::directory_iterator(folder, fs::directory_options::skip_permission_denied)) {
    auto path = entry.path() / "result" / "report.json";
    if (!fs::is_regular_file(path, ec) || fs::file_size(path, ec) > 64 * 1024 * 1024) continue;
    const auto time = fs::last_write_time(path, ec);
    if (!ec) files.emplace_back(time, std::move(path));
  }
  std::sort(files.rbegin(), files.rend());
  std::vector<Recent> recent;
  std::set<std::string> added;
  for (const auto& file : files) {
    try {
      const auto dir = file.second.parent_path();
      const auto scores = dir / "comparison.json";
      if (fs::is_regular_file(scores)) {
        if (!fs::is_directory(dir / "review") || fs::file_size(scores) > 64 * 1024 * 1024) continue;
        std::ifstream input(scores);
        const auto report = Json::parse(input);
        const auto id = report.value("sensor_dataset", "");
        if (report.value("protocol", "") != "recorded_pose_open_loop" || !report.value("sensor_ablation", false)
            || (id != "kitti-raw" && id != "nuscenes")) continue;
        const std::string dataset = id == "kitti-raw" ? "KITTI Raw" : "nuScenes";
        if (added.count(dataset)) continue;
        int count = 0;
        for (const auto& scene : fs::directory_iterator(dir / "review")) {
          if (!scene.is_directory()) continue;
          if (!fs::is_regular_file(scene.path() / "metrics.json") || !fs::is_regular_file(scene.path() / "review.png"))
            throw std::runtime_error("Incomplete trajectory case");
          ++count;
        }
        if (!count) continue;
        added.insert(dataset);
        recent.push_back({dir / "review", dataset + " · " + std::to_string(count) + " cases", dataset, true});
        continue;
      }
      const auto run = Read(file.second);
      if (!fs::is_regular_file(run.Image())) continue;
      const auto label = run.dataset + (run.network ? " · Fusion network" : " · Baseline models");
      if (!added.insert(label).second) continue;
      recent.push_back({file.second, label + " · " + std::to_string(run.segments.size()) + " segments", run.dataset});
      if (added.size() == 6) break;
    } catch (const std::exception&) {
      // Skip unrelated or incomplete reports.
    }
  }
  return recent;
}

void Draw(Review& review);
}  // namespace perception::feedback
