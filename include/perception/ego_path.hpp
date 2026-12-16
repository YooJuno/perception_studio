#pragma once

#include "perception/session.hpp"

namespace perception {
struct EgoPathSample {
  float seconds;
  std::optional<std::array<float,2>> xy;
  bool connected;
};

std::vector<EgoPathSample> SampleRecordedEgoPath(const PreparedSession& session, std::size_t frame);
bool HasCaptureEgoPose(const SessionFrame& frame);
}
