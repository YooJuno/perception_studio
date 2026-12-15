#pragma once
#include <array>
#include <filesystem>
#include <nlohmann/json_fwd.hpp>

namespace perception::surround
{
void Poll();
const std::array<float, 4> &Geometry();
void VehicleSettings();
void DrawTabs(const std::filesystem::path &home, const nlohmann::json &tracking, int &frame, int &camera);
void Cancel();
void Release();
} // namespace perception::surround
