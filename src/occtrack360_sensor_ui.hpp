#pragma once

#include <filesystem>
#include <cstdint>
#include <vector>

namespace perception {
struct OccTrack360CameraFrame {
  int ordinal;
  int scan;
  bool lidar;
};
void DrawOccTrack360Sensors(const std::filesystem::path& home, int drive, int& frame,
                            const std::vector<OccTrack360CameraFrame>& frames, std::uint32_t track, bool show_launcher = true);
void PollOccTrack360Sensors();
void ReleaseOccTrack360Sensors();
}
