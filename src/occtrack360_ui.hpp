#pragma once

#include "occtrack360_odometry_ui.hpp"

#include <filesystem>

namespace perception {
void OpenOccTrack360();
std::optional<OccTrack360OdometrySelection> DrawOccTrack360(const std::filesystem::path& home, bool busy = false);
void ReleaseOccTrack360();
}
