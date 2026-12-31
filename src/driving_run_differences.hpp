#pragma once

#include "driving_frame_compare.hpp"
#include "driving_perception_results.hpp"

#include <atomic>
#include <chrono>
#include <future>
#include <set>

namespace perception {

// Use the same measurement policy as driving_perception.pedestrian_label_gaps.
inline bool ObservedBox(const DrivingObject& object)
{
  return !object.coasting && !object.interpolated && !object.backfilled;
}

inline std::vector<FrameBoxCenter> DrivingBoxCenters(const DrivingFrameResult& frame)
{
  std::vector<FrameBoxCenter> boxes;
  boxes.reserve(frame.objects.size());
  for (const auto& obj : frame.objects)
    boxes.push_back({obj.box.label, obj.ego_xy[0], obj.ego_xy[1], obj.box.id, ObservedBox(obj)});
  return boxes;
}

// Model A/B are independent runs. Read only their verified sensor-frame results,
// never dataset annotations or the active playback worker's output.
struct RunDifferences {
  struct Work {
    std::atomic<bool> cancel{};
    std::atomic<std::size_t> done{};
  };
  struct Results {
    std::vector<DifferenceInterval> tracks, observations;
    std::set<std::string> classes;
  };
  // Keep the original frames available for other panels. Copy at most once
  // per frame and side, and only if there are boxes that need to be hidden.
  struct ObservedFrame {
    std::optional<std::size_t> index;
    std::optional<DrivingFrameResult> filtered;

    const DrivingFrameResult* View(const DrivingFrameResult* input, std::size_t frame)
    {
      if (!input) return nullptr;
      if (index != frame) {
        filtered.reset();
        if (!std::all_of(input->objects.begin(), input->objects.end(), ObservedBox)) {
          auto& copy = filtered.emplace(*input);
          auto& boxes = copy.objects;
          boxes.erase(std::remove_if(boxes.begin(), boxes.end(),
            [](const auto& object) { return !ObservedBox(object); }), boxes.end());
        }
        index = frame;
      }
      return filtered ? &*filtered : input;
    }
  };
  ObservedFrame observed_a, observed_b;
  std::optional<std::size_t> paired_position;
  FrameBoxDifference full_matches;

  // Explain a detection-only difference using the actual one-to-one assignment
  // with tracks enabled. A nearby box may have been matched to a different object.
  const DrivingObject* Partner(std::size_t position, const DrivingFrameResult& a, const DrivingFrameResult& b,
                               bool side_a, std::size_t index)
  {
    if (!observed_only) return nullptr;
    if (paired_position != position) {
      full_matches = CompareFrameBoxes(DrivingBoxCenters(a), DrivingBoxCenters(b));
      paired_position = position;
    }
    const auto partner = full_matches.Partner(side_a, index);
    return partner ? &(side_a ? b : a).objects.at(*partner) : nullptr;
  }

  std::filesystem::path first, second;
  std::shared_ptr<Work> work;
  std::future<Results> reading;
  std::optional<Results> results;
  std::optional<std::size_t> selected;
  std::string label, error;
  int side{}, duration{}, range_m{};
  bool observed_only{};
  std::vector<std::size_t> visible;
  bool reveal{}, isolate{}, context{true};
  std::optional<DifferenceClip> clip;

  const std::vector<DifferenceInterval>& Intervals() const
  {
    return observed_only ? results->observations : results->tracks;
  }

  void Clear()
  {
    if (work) work->cancel = true;
    results.reset();
    observed_a = {};
    observed_b = {};
    paired_position.reset();
    selected.reset();
    clip.reset();
    visible.clear();
    label.clear();
    error.clear();
    side = duration = range_m = 0;
    reveal = isolate = false;
    first.clear();
    second.clear();
  }

  void Start(const DrivingSceneData& scene, const std::filesystem::path& a, const std::filesystem::path& b)
  {
    if (reading.valid()) return;
    Clear();
    if (a.empty() || b.empty() || a == b) throw std::runtime_error("Choose two different completed runs.");
    first = a;
    second = b;
    work = std::make_shared<Work>();
    reading = std::async(std::launch::async, [recording = scene.recording, positions = scene.frames, a, b, job = work] {
      DifferenceIntervals tracks, observations;
      Results output;
      for (std::size_t pos = 0; pos < positions.size(); ++pos) {
        if (job->cancel) return Results{};
        const auto index = positions[pos];
        const auto& frame = recording->frames.at(index);
        const auto left = ReadDrivingFrameResult(a, frame, index, false);
        const auto right = ReadDrivingFrameResult(b, frame, index, false);
        if (!left || !right) throw std::runtime_error("Missing model result at frame " + std::to_string(pos + 1));
        const auto boxes_a = DrivingBoxCenters(*left);
        const auto boxes_b = DrivingBoxCenters(*right);
        const auto matched = CompareFrameBoxes(boxes_a, boxes_b);
        tracks.Add(pos, boxes_a, boxes_b, matched);
        // A prediction can consume the only valid match. Exclude it before assignment.
        const auto predicted = [](const auto& box) { return !box.observed; };
        if (std::any_of(boxes_a.begin(), boxes_a.end(), predicted) ||
            std::any_of(boxes_b.begin(), boxes_b.end(), predicted))
          observations.Add(pos, boxes_a, boxes_b, CompareFrameBoxes(boxes_a, boxes_b, true));
        else
          observations.Add(pos, boxes_a, boxes_b, matched);
        job->done = pos + 1;
      }
      output.tracks = tracks.Take();
      output.observations = observations.Take();
      for (auto* intervals : {&output.tracks, &output.observations}) {
        for (auto& item : *intervals) {
          output.classes.insert(item.label);
          const auto& start = recording->frames.at(positions[item.first]);
          const auto& end = recording->frames.at(positions[item.last]);
          if (start.timestamp_ns && end.timestamp_ns && start.timestamp_domain == end.timestamp_domain &&
              *end.timestamp_ns > *start.timestamp_ns)
            item.seconds = double(*end.timestamp_ns - *start.timestamp_ns) * 1.e-9;
        }
      }
      return output;
    });
  }

  void Filter()
  {
    visible.clear();
    const auto& intervals = Intervals();
    for (std::size_t i = 0; i < intervals.size(); ++i) {
      const auto& interval = intervals[i];
      if (!label.empty() && label != interval.label) continue;
      if (side && (side == 1) != interval.only_a) continue;
      if (!interval.MatchesDuration(duration) || !interval.Within(range_m)) continue;
      visible.push_back(i);
    }
    if (selected && !std::binary_search(visible.begin(), visible.end(), *selected)) {
      selected.reset();
      clip.reset();
    }
  }

  void Poll()
  {
    if (!reading.valid() || reading.wait_for(std::chrono::seconds(0)) != std::future_status::ready) return;
    try {
      auto output = reading.get();
      if (!work->cancel) {
        results = std::move(output);
        Filter();
      }
    } catch (const std::exception& problem) {
      if (!work->cancel) error = problem.what();
    }
    work.reset();
  }
};

}  // namespace perception
