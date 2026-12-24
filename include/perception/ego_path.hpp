#pragma once

#include "perception/session.hpp"

namespace perception {
struct EgoPathSample {
  float seconds;
  std::optional<std::array<float,2>> xy;
  bool connected;
};

enum class RecordedPathWindow { AroundCapture, HistoryOnly };
std::vector<EgoPathSample> SampleRecordedEgoPath(const PreparedSession& session, std::size_t frame,
                                               RecordedPathWindow window = RecordedPathWindow::AroundCapture);
bool HasCaptureEgoPose(const SessionFrame& frame);
}
