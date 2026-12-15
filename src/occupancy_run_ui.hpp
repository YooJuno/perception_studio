#pragma once

#include <filesystem>
#include <optional>

namespace perception {
void SetupOccupancyRun();
bool OccupancySetupVisible();
void HideOccupancySetup();
bool OccupancyRunBusy();
void ReleaseOccupancyPicker();
std::optional<std::filesystem::path> PollOccupancyRun();
std::optional<std::filesystem::path> DrawOccupancyRun(const std::filesystem::path& datasets, bool has_report);
}
