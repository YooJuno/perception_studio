#pragma once

#include <filesystem>
#include <cstdint>

namespace perception {
void DrawOccTrack360Sensors(const std::filesystem::path& home, int drive, int frame, std::uint32_t track);
void PollOccTrack360Sensors();
void ReleaseOccTrack360Sensors();
}
