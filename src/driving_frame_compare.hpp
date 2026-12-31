#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

namespace perception {

// Frame-local display comparison. Track IDs from independent runs are unrelated.
struct FrameBoxCenter {
  std::string_view label;
  double x, y;
  std::string_view track{};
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

// Positions are relative to the active scene, not the recording's frame IDs.
struct DifferenceClip {
  std::size_t first, last;
  std::optional<double> shown_since;

  std::size_t Next(std::size_t cursor) const
  {
    return cursor < first || cursor >= last ? first : cursor + 1;
  }

  // Start the dwell time only when both the sensor view and saved boxes are ready.
  bool Due(double now, double interval)
  {
    if (!shown_since) shown_since = now;
    if (now < *shown_since + interval) return false;
    shown_since.reset();
    return true;
  }
};

struct DifferenceInterval {
  std::size_t first{}, last{};  // Inclusive positions within the scene.
  bool only_a{};
  std::string label, track;
  double seconds{};  // Measured between observations, zero for single or untimed frames.

  std::optional<DifferenceClip> Clip(std::size_t frames, bool context) const
  {
    if (first > last || last >= frames || frames < 2) return {};
    // A single-frame discrepancy always needs its neighbours for playback.
    const std::size_t padding = context || first == last ? 2 : 0;
    return DifferenceClip{first - std::min(first, padding),
                          last + std::min(frames - 1 - last, padding), {}};
  }

  bool MatchesDuration(int filter) const
  {
    const auto count = last - first + 1;
    switch (filter) {
      case 1: return count >= 2;
      case 2: return count >= 5;
      case 3: return count == 1;
      case 4: return seconds >= 1.;
      case 5: return seconds >= 2.;
      default: return true;
    }
  }
};

class DifferenceIntervals {
public:
  // Feed frames in scene order. Missing positions break the interval.
  void Add(std::size_t position, const std::vector<FrameBoxCenter>& a,
           const std::vector<FrameBoxCenter>& b)
  {
    const auto diff = CompareFrameBoxes(a, b);
    Tracks current;
    const auto append = [&](bool only_a, const FrameBoxCenter& box) {
      if (!box.track.empty()) {
        // One event per run, class and track, even if the ID occurs twice.
        const auto [it, inserted] = current.try_emplace(Key{only_a, box.label, box.track}, intervals_.size());
        if (!inserted) return;
        const auto previous = previous_.find(it->first);
        if (previous != previous_.end() && position && intervals_[previous->second].last == position - 1) {
          it->second = previous->second;
          intervals_[it->second].last = position;
          return;
        }
      }
      intervals_.push_back({position, position, only_a, std::string(box.label), std::string(box.track)});
    };
    for (auto i : diff.only_a) append(true, a[i]);
    for (auto i : diff.only_b) append(false, b[i]);
    previous_ = std::move(current);
  }

  std::vector<DifferenceInterval> Take()
  {
    previous_.clear();
    return std::exchange(intervals_, {});
  }

private:
  // Box views expire when the next pair of frame results is loaded.
  using Key = std::tuple<bool, std::string, std::string>;
  using Tracks = std::map<Key, std::size_t>;
  Tracks previous_;
  std::vector<DifferenceInterval> intervals_;
};

}
