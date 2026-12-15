#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <optional>
#include <vector>

namespace perception::rollout {
struct Box {
  std::array<float, 5> pose;  // x, y, yaw, length, width
  int id{}, type{};
};

struct Snapshot {
  Box ego;
  std::vector<Box> traffic;
  std::optional<double> overlap, offroad, divergence, red_light;
};

using Path = std::vector<Snapshot>;
using Policies = std::array<Path, 3>;  // Expert, baseline, candidate

inline bool HasEvent(const Snapshot& frame)
{
  return frame.overlap > .5 || frame.offroad > .5 || frame.red_light > .5;
}

inline std::optional<int> FirstEvent(const Path& path)
{
  // Index zero is the reset state, excluded by the V-Max episode evaluator.
  for (std::size_t i = 1; i < path.size(); ++i)
    if (HasEvent(path[i])) return static_cast<int>(i);
  return {};
}

inline int CommonSteps(const Policies& paths)
{
  return std::max(0, static_cast<int>(std::min({paths[0].size(), paths[1].size(), paths[2].size()})) - 1);
}

inline std::optional<double> ExpertADE(const Policies& paths, std::size_t policy)
{
  const int steps = CommonSteps(paths);
  if (!steps || policy == 0) return {};
  double sum = 0.;
  for (int i = 1; i <= steps; ++i) {
    const auto& a = paths.at(policy)[i].ego.pose;
    const auto& b = paths[0][i].ego.pose;
    sum += std::hypot(a[0] - b[0], a[1] - b[1]);
  }
  return sum / steps;
}

// Use the exported rectangles only to identify the participants of an existing
// overlap event. Rounded replay coordinates must never change the simulator score.
inline bool Intersects(const Box& a, const Box& b)
{
  const auto radius = [](const Box& box, double axis) {
    const auto angle = box.pose[2] - axis;
    return .5 * (box.pose[3] * std::abs(std::cos(angle)) + box.pose[4] * std::abs(std::sin(angle)));
  };
  constexpr double half_pi = 1.5707963267948966;
  for (double heading : {a.pose[2], b.pose[2]}) {
    for (double axis : {heading, heading + half_pi}) {
      const auto gap = (a.pose[0] - b.pose[0]) * std::cos(axis) + (a.pose[1] - b.pose[1]) * std::sin(axis);
      if (std::abs(gap) >= radius(a, axis) + radius(b, axis)) return false;
    }
  }
  return true;
}

struct Playback {
  int step{};
  std::optional<int> until;
  double next{};
  void Seek(int target) { step = target; until.reset(); }
  void Play(int end, double now)
  {
    if (step >= end) step = 0;
    until = end;
    next = now + .1;
  }
  void Tick(double now)
  {
    if (!until || now < next) return;
    step = std::min(step + 1, *until);
    if (step == *until) until.reset();
    next += .1;
  }
};
}  // namespace perception::rollout
