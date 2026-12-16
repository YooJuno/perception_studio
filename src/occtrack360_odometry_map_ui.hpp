#pragma once

#include <filesystem>

namespace perception {
void DrawOccTrack360OdometryMap(const std::filesystem::path& map, const std::filesystem::path& track, float height);
void ReleaseOccTrack360OdometryMap();
}
