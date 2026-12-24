#include "perception/ego_path.hpp"

#include <stdexcept>

namespace {
perception::SessionFrame Capture(std::int64_t stamp, double x, double y)
{
  perception::SessionFrame frame;
  frame.scene = "drive";
  frame.timestamp_ns = frame.ego_timestamp_ns = stamp;
  frame.timestamp_domain = frame.ego_timestamp_domain = "sensor";
  frame.world_from_ego = std::array<double,16>{1, 0, 0, x, 0, 1, 0, y, 0, 0, 1, 0, 0, 0, 0, 1};
  return frame;
}
}

int main()
{
  perception::PreparedSession recording;
  recording.frames = {Capture(1'000'000'000, 0, 0), Capture(1'250'000'000, 1, 0), Capture(1'500'000'000, 2, 0)};
  const auto prefix = perception::SampleEgoHistory(recording, 2);
  if (prefix.size() != 13 || prefix.back().seconds != 0.f || !prefix.back().connected ||
      prefix.back().xy != std::array<float,2>{0, 0} || prefix.at(10).xy != std::array<float,2>{-2, 0})
    throw std::runtime_error("Expected a three-second history ending at the current capture.");

  recording.frames.push_back(Capture(1'750'000'000, 2, 20));
  recording.frames.push_back(Capture(2'000'000'000, 2, 40));
  // Also reject a later row carrying a duplicate timestamp.
  recording.frames.push_back(Capture(1'500'000'000, 80, 90));
  const auto replay = perception::SampleEgoHistory(recording, 2);
  if (replay.size() != prefix.size()) throw std::runtime_error("Later captures changed the history window.");
  for (std::size_t i = 0; i < prefix.size(); ++i) {
    if (replay[i].seconds != prefix[i].seconds || replay[i].xy != prefix[i].xy || replay[i].connected != prefix[i].connected)
      throw std::runtime_error("Later captures changed the displayed ego history.");
  }
  return 0;
}
