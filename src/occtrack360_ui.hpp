#pragma once

#include <filesystem>

namespace perception {
void OpenOccTrack360();
void DrawOccTrack360(const std::filesystem::path& home);
void ReleaseOccTrack360();
}
