#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <string_view>
#include <utility>
#include <vector>

namespace perception {

// Frame-local display comparison. Track IDs from independent runs are unrelated.
struct FrameBoxCenter {
  std::string_view label;
  double x, y;
};

struct FrameBoxDifference {
  std::vector<std::size_t> only_a, only_b;
};

inline FrameBoxDifference CompareFrameBoxes(const std::vector<FrameBoxCenter>& a,
                                             const std::vector<FrameBoxCenter>& b)
{
  // Use the same 2 m horizontal gate as Evaluation. Prefer nearby candidates,
  // but allow reassignment so a crowded pair doesn't hide a valid match.
  std::vector<std::vector<std::pair<double, std::size_t>>> edges(a.size());
  for (std::size_t i = 0; i < a.size(); ++i) {
    for (std::size_t j = 0; j < b.size(); ++j) {
      if (a[i].label != b[j].label) continue;
      const double distance = std::hypot(a[i].x - b[j].x, a[i].y - b[j].y);
      if (distance <= 2.) edges[i].emplace_back(distance, j);
    }
    std::sort(edges[i].begin(), edges[i].end());
  }
  std::vector<std::size_t> owner(b.size(), a.size()), visited(b.size(), a.size());
  FrameBoxDifference result;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const auto connect = [&](const auto& self, std::size_t index) -> bool {
      for (const auto& edge : edges[index]) {
        const auto j = edge.second;
        if (visited[j] == i) continue;
        visited[j] = i;
        if (owner[j] == a.size() || self(self, owner[j])) {
          owner[j] = index;
          return true;
        }
      }
      return false;
    };
    if (!connect(connect, i)) result.only_a.push_back(i);
  }
  for (std::size_t j = 0; j < b.size(); ++j)
    if (owner[j] == a.size()) result.only_b.push_back(j);
  return result;
}

}
