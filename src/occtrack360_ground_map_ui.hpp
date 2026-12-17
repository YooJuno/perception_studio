#pragma once
#include <filesystem>

namespace perception {
void DrawOccTrack360GroundMap(const std::filesystem::path& home, const std::filesystem::path& staticMap, bool show_launcher = true);
void ReleaseOccTrack360GroundMap();
}
