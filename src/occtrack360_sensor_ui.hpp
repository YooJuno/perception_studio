#pragma once

#include <filesystem>

namespace perception {
void DrawOccTrack360Sensors(const std::filesystem::path& home, int frame);
void PollOccTrack360Sensors();
void ReleaseOccTrack360Sensors();
}
