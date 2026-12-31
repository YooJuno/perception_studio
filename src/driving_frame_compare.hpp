#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <queue>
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
  bool observed{true};
};

struct FrameBoxDifference {
  std::vector<std::size_t> only_a, only_b;
  // Final assignment, after any augmenting paths displaced earlier matches.
  std::vector<std::size_t> owner;
  std::optional<std::size_t> Partner(bool side_a, std::size_t index) const
  {
    if (!side_a) {
      if (index < owner.size() && owner[index] != unmatched) return owner[index];
      return {};
    }
    const auto it = std::find(owner.begin(), owner.end(), index);
    if (it == owner.end()) return {};
    return std::size_t(it - owner.begin());
  }
  static constexpr auto unmatched = std::numeric_limits<std::size_t>::max();
};

// Small, sparse bipartite graph: maximize the number of matches first, then
// minimize the sum of XY distances. Each augmentation may undo existing pairs.
inline std::vector<std::size_t> MatchFrameBoxes(const std::vector<FrameBoxCenter>& left,
                                               const std::vector<FrameBoxCenter>& right,
                                               bool observed_only)
{
  constexpr auto none = FrameBoxDifference::unmatched;
  using Cost = std::int64_t;
  constexpr auto infinity = std::numeric_limits<Cost>::max();
  struct Edge { std::size_t column; Cost cost; };
  std::vector<std::vector<Edge>> edges(left.size());
  std::vector<std::size_t> degree(right.size());
  for (std::size_t i = 0; i < left.size(); ++i) {
    if (observed_only && !left[i].observed) continue;
    for (std::size_t j = 0; j < right.size(); ++j) {
      if (left[i].label != right[j].label || (observed_only && !right[j].observed)) continue;
      const double d = std::hypot(left[i].x - right[j].x, left[i].y - right[j].y);
      // Integer costs prevent roundoff on zero-cost alternating cycles.
      if (d <= 2.) {
        edges[i].push_back({j, std::llround(d * 1.e9)});
        ++degree[j];
      }
    }
  }

  std::vector<std::size_t> owner(right.size(), none), active;
  for (std::size_t i = 0; i < edges.size(); ++i) {
    if (edges[i].empty()) continue;
    const auto j = edges[i].front().column;
    if (edges[i].size() == 1 && degree[j] == 1) owner[j] = i;
    else active.push_back(i);
  }
  if (active.empty()) return owner;

  std::vector<std::size_t> mate(left.size(), none), via(right.size());
  std::vector<Cost> row(left.size()), column(right.size()), assigned(right.size());
  std::vector<bool> queued(left.size());
  std::queue<std::size_t> pending;
  for (;;) {
    std::fill(row.begin(), row.end(), infinity);
    std::fill(column.begin(), column.end(), infinity);
    for (auto i : active) {
      if (mate[i] != none) continue;
      row[i] = 0;
      queued[i] = true;
      pending.push(i);
    }
    auto end = none;
    while (!pending.empty()) {
      const auto i = pending.front();
      pending.pop();
      queued[i] = false;
      for (const auto& [j, cost] : edges[i]) {
        if (mate[i] == j || row[i] + cost >= column[j]) continue;
        column[j] = row[i] + cost;
        via[j] = i;
        const auto next = owner[j];
        if (next == none) {
          if (end == none || column[j] < column[end]) end = j;
        } else {
          // The reverse edge refunds the old assignment to this column.
          row[next] = column[j] - assigned[j];
          if (!queued[next]) { pending.push(next); queued[next] = true; }
        }
      }
    }
    if (end == none) return owner;
    while (end != none) {
      const auto i = via[end];
      owner[end] = i;
      assigned[end] = column[end] - row[i];
      end = std::exchange(mate[i], end);
    }
  }
}

inline FrameBoxDifference CompareFrameBoxes(const std::vector<FrameBoxCenter>& a,
                                            const std::vector<FrameBoxCenter>& b,
                                            bool observed_only = false)
{
  // Solve in the same direction after Swap models, including exact distance
  // ties. Use geometry and class only; IDs have no meaning across runs.
  const auto less = [](const FrameBoxCenter& x, const FrameBoxCenter& y) {
    return std::tie(x.label, x.x, x.y, x.observed) < std::tie(y.label, y.x, y.y, y.observed);
  };
  const bool swap = b.size() < a.size() ||
    (b.size() == a.size() && std::lexicographical_compare(b.begin(), b.end(), a.begin(), a.end(), less));
  constexpr auto none = FrameBoxDifference::unmatched;
  FrameBoxDifference result;
  auto owners = MatchFrameBoxes(swap ? b : a, swap ? a : b, observed_only);
  std::vector<std::size_t> reverse(swap ? b.size() : a.size(), none);
  for (std::size_t j = 0; j < owners.size(); ++j)
    if (owners[j] != none) reverse[owners[j]] = j;
  if (swap) owners.swap(reverse);
  for (std::size_t i = 0; i < a.size(); ++i)
    if (reverse[i] == none && (!observed_only || a[i].observed)) result.only_a.push_back(i);
  for (std::size_t j = 0; j < b.size(); ++j)
    if (owners[j] == none && (!observed_only || b[j].observed)) result.only_b.push_back(j);
  result.owner = std::move(owners);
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

  std::size_t closest{};
  double closest_m{std::numeric_limits<double>::infinity()};

  void Include(std::size_t position, const FrameBoxCenter& box)
  {
    last = position;
    const double distance = std::hypot(box.x, box.y);
    if (distance < closest_m) {
      closest_m = distance;
      closest = position;
    }
  }

  bool Within(double range_m) const { return range_m <= 0. || closest_m <= range_m; }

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
    Add(position, a, b, CompareFrameBoxes(a, b));
  }

  void Add(std::size_t position, const std::vector<FrameBoxCenter>& a,
           const std::vector<FrameBoxCenter>& b, const FrameBoxDifference& diff)
  {
    Tracks current;
    const auto append = [&](bool only_a, const FrameBoxCenter& box) {
      if (!box.track.empty()) {
        // One event per run, class and track, even if the ID occurs twice.
        const auto [it, inserted] = current.try_emplace(Key{only_a, box.label, box.track}, intervals_.size());
        if (!inserted) {
          intervals_[it->second].Include(position, box);
          return;
        }
        const auto previous = previous_.find(it->first);
        if (previous != previous_.end() && position && intervals_[previous->second].last == position - 1) {
          it->second = previous->second;
          intervals_[it->second].Include(position, box);
          return;
        }
      }
      intervals_.push_back({position, position, only_a, std::string(box.label), std::string(box.track)});
      intervals_.back().Include(position, box);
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
