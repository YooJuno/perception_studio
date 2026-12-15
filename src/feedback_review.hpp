#pragma once

#include <algorithm>
#include <array>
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
  std::array<Policy, 4> policies;
  std::vector<double> times;
};

struct Review {
  fs::path root;
  std::string dataset;
  bool annotations{};
  std::vector<Segment> segments;
  std::vector<std::string> skipped;
  int selected{}, policy{2}, step{};
  bool playing{}, totals{};
  double start{};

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
  if (report.at("type") != "SensorFeedback" || report.at("schema_version") != 1 ||
      (report.at("dataset") != "nuscenes" && report.at("dataset") != "kitti-raw") ||
      report.at("traffic") != "recorded" ||
      report.at("policies") != Json::array({"motion", "logged", "fusion", "blend"}) ||
      !rows.is_array() || rows.empty() || rows.size() > 4096)
    throw std::runtime_error("Invalid sensor feedback comparison");
  Review review;
  review.root = file.parent_path();
  review.dataset = report.at("dataset") == "nuscenes" ? "nuScenes" : "KITTI Raw";
  review.annotations = report.at("annotated_boxes").get<bool>();
  if (review.annotations && report.at("dataset") != "nuscenes")
    throw std::runtime_error("Unexpected contact labels");
  review.skipped = report.at("skipped_scenes").get<std::vector<std::string>>();
  for (const auto& row : rows) {
    Segment segment;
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
        row.at("traces").size() != 4 || row.at("summaries").size() != 4)
      throw std::runtime_error("Invalid feedback duration or policy count");
    auto common = segment.times.size();
    for (int i = 0; i < 4; ++i) {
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
  return review;
}

inline Review Read(const fs::path& file)
{
  if (fs::file_size(file) > 64 * 1024 * 1024) throw std::runtime_error("Feedback report too large");
  std::ifstream source(file);
  return Parse(Json::parse(source), file);
}

void Draw(Review& review);
}  // namespace perception::feedback
