#pragma once

#include <filesystem>
#include <optional>
#include <string>

namespace perception {
struct OccTrack360OdometrySelection {
  std::filesystem::path manifest;
  std::string scan;
};

void PollOccTrack360Odometry();
std::optional<OccTrack360OdometrySelection> DrawOccTrack360Odometry(const std::filesystem::path& home, bool busy);
void ReleaseOccTrack360Odometry();
}
