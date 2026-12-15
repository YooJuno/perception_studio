#pragma once

#include <filesystem>
#include <memory>

namespace perception {
struct PreparedSession;
void OpenOccupancyForecast(const std::filesystem::path& input);
void DrawOccupancyForecastMenu(bool available);
void DrawOccupancyForecast(const std::shared_ptr<const PreparedSession>& session, const std::filesystem::path& output);
void ReleaseOccupancyForecastImages();
}
