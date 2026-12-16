#pragma once

#include <filesystem>
#include <vector>

namespace perception {
void PollOccTrack360PointExport();
void DrawOccTrack360PointExport(const std::filesystem::path& home, const std::filesystem::path& source,
                                int frame, int frameCount, const std::vector<int>& rawFrames,
                                const std::vector<int>& pairs);
void ReleaseOccTrack360PointExport();
}
