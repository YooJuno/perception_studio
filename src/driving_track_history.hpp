#pragma once

#include <algorithm>
#include <cstddef>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace perception {
enum class TrackSample { Fused, Lidar, Predicted, Missing };

struct TrackInterval {
  std::size_t first, last;
  TrackSample sample;
};

struct DrivingTrackHistory {
  std::vector<TrackInterval> intervals;
  std::vector<std::size_t> gaps;
  std::optional<std::size_t> last_observed;

  void Append(std::size_t frame, TrackSample sample)
  {
    if (!intervals.empty()) {
      const auto last = intervals.back().last;
      if (frame <= last) throw std::runtime_error("Track frames are out of order.");
      if (frame - last > 1) intervals.push_back({last + 1, frame - 1, TrackSample::Missing});
    }
    // Coasted and interpolated boxes do not break a continuous gap in
    // observations. A trailing prediction is not a gap until a new hit.
    if (Measured(sample)) {
      if (last_observed && frame - *last_observed > 1) gaps.push_back(*last_observed + 1);
      last_observed = frame;
    }
    if (intervals.empty() || intervals.back().sample != sample) intervals.push_back({frame, frame, sample});
    else intervals.back().last = frame;
  }

  static bool Measured(TrackSample sample)
  {
    return sample == TrackSample::Fused || sample == TrackSample::Lidar;
  }

  auto AtOrAfter(std::size_t cursor) const
  {
    return std::lower_bound(intervals.begin(), intervals.end(), cursor,
        [](const TrackInterval& part, std::size_t frame) { return part.last < frame; });
  }

  bool Observed(std::size_t cursor) const
  {
    const auto at = AtOrAfter(cursor);
    return at != intervals.end() && at->first <= cursor && Measured(at->sample);
  }

  std::optional<std::size_t> Observation(std::size_t cursor, bool forward) const
  {
    auto at = AtOrAfter(cursor);
    if (forward) {
      for (; at != intervals.end(); ++at) {
        if (Measured(at->sample) && at->last > cursor)
          return at->first > cursor ? at->first : cursor + 1;
      }
    } else {
      if (at != intervals.end() && at->first < cursor && Measured(at->sample)) return cursor - 1;
      while (at != intervals.begin()) {
        --at;
        if (Measured(at->sample)) return at->last;
      }
    }
    return {};
  }

  std::optional<std::size_t> Gap(std::size_t cursor, bool forward) const
  {
    if (forward) {
      const auto next = std::upper_bound(gaps.begin(), gaps.end(), cursor);
      if (next != gaps.end()) return *next;
    } else {
      const auto prev = std::lower_bound(gaps.begin(), gaps.end(), cursor);
      if (prev != gaps.begin()) return *(prev - 1);
    }
    return {};
  }
};

using DrivingTrackIndex = std::map<std::string, DrivingTrackHistory>;
}
