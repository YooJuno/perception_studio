#pragma once
#include <filesystem>
#include <nlohmann/json_fwd.hpp>

namespace perception::surround
{
void Poll();
void DrawTabs(const std::filesystem::path &home, const nlohmann::json &tracking, int &frame, int &camera);
void Cancel();
void Release();
} // namespace perception::surround
