#pragma once
#include "vmax_replay.hpp"
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace perception::rollout {
struct Plan {
  using Point = std::array<float, 2>;
  std::array<std::array<Point, 11>, 15> paths{};
  std::array<double, 15> scores{};
  int chosen{};
  bool braking{};
};

inline Plan ReadPlan(const nlohmann::json& data, const Box& ego)
{
  Plan result;
  result.chosen = data.at("chosen").get<int>();
  result.braking = data.at("braking").get<bool>();
  const auto& paths = data.at("paths");
  const auto& scores = data.at("scores");
  if (!data.at("chosen").is_number_unsigned() || data.at("chosen") >= 15 || !scores.is_array() ||
      scores.size() != 15 || !paths.is_array() || paths.size() != 15)
    throw std::runtime_error("Invalid PDM candidate count or index");
  const auto c = std::cos(ego.pose[2]), s = std::sin(ego.pose[2]);
  for (int i = 0; i < 15; ++i) {
    result.scores[i] = scores[i].get<double>();
    if (!std::isfinite(result.scores[i]) || !paths[i].is_array() || paths[i].size() != 11)
      throw std::runtime_error("Invalid PDM score or preview length");
    for (int j = 0; j < 11; ++j) {
      const auto& point = paths[i][j];
      if (!point.is_array() || point.size() != 2) throw std::runtime_error("Invalid PDM point");
      const auto x = point[0].get<float>(), y = point[1].get<float>();
      if (!(std::abs(x) < 1000.f && std::abs(y) < 1000.f)) throw std::runtime_error("Invalid PDM coordinates");
      result.paths[i][j] = {ego.pose[0] + c*x - s*y, ego.pose[1] + s*x + c*y};
    }
  }
  if (result.scores[result.chosen] != *std::max_element(result.scores.begin(), result.scores.end()))
    throw std::runtime_error("Selected PDM path does not match the ranking");
  return result;
}
}  // namespace perception::rollout
