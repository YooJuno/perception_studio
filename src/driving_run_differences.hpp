#pragma once

#include "driving_frame_compare.hpp"
#include "driving_perception_results.hpp"

#include <atomic>
#include <chrono>
#include <future>
#include <set>

namespace perception {

inline std::vector<FrameBoxCenter> DrivingBoxCenters(const DrivingFrameResult& frame)
{
  std::vector<FrameBoxCenter> boxes;
  boxes.reserve(frame.objects.size());
  for (const auto& obj : frame.objects)
    boxes.push_back({obj.box.label, obj.ego_xy[0], obj.ego_xy[1], obj.box.id});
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
    std::vector<DifferenceInterval> intervals;
    std::set<std::string> classes;
  };
  std::filesystem::path first, second;
  std::shared_ptr<Work> work;
  std::future<Results> reading;
  std::optional<Results> results;
  std::optional<std::size_t> selected;
  std::string label, error;
  int side{}, duration{};
  std::vector<std::size_t> visible;
  bool reveal{}, isolate{}, context{true};
  std::optional<DifferenceClip> clip;

  void Clear()
  {
    if (work) work->cancel = true;
    results.reset();
    selected.reset();
    clip.reset();
    visible.clear();
    label.clear();
    error.clear();
    side = duration = 0;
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
      DifferenceIntervals groups;
      Results output;
      for (std::size_t pos = 0; pos < positions.size(); ++pos) {
        if (job->cancel) return Results{};
        const auto index = positions[pos];
        const auto& frame = recording->frames.at(index);
        const auto left = ReadDrivingFrameResult(a, frame, index, false);
        const auto right = ReadDrivingFrameResult(b, frame, index, false);
        if (!left || !right) throw std::runtime_error("Missing model result at frame " + std::to_string(pos + 1));
        groups.Add(pos, DrivingBoxCenters(*left), DrivingBoxCenters(*right));
        job->done = pos + 1;
      }
      output.intervals = groups.Take();
      for (auto& item : output.intervals) {
        output.classes.insert(item.label);
        const auto& start = recording->frames.at(positions[item.first]);
        const auto& end = recording->frames.at(positions[item.last]);
        if (start.timestamp_ns && end.timestamp_ns && start.timestamp_domain == end.timestamp_domain &&
            *end.timestamp_ns > *start.timestamp_ns)
          item.seconds = double(*end.timestamp_ns - *start.timestamp_ns) * 1.e-9;
      }
      return output;
    });
  }

  void Filter()
  {
    visible.clear();
    for (std::size_t i = 0; i < results->intervals.size(); ++i) {
      const auto& interval = results->intervals[i];
      if (!label.empty() && label != interval.label) continue;
      if (side && (side == 1) != interval.only_a) continue;
      if (!interval.MatchesDuration(duration)) continue;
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
