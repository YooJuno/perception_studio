#pragma once

#include <filesystem>

namespace perception {
void PollOccTrack360ImageExport();
void DrawOccTrack360ImageExport(const std::filesystem::path& home, int drive, int frame);
void ReleaseOccTrack360ImageExport();
}
