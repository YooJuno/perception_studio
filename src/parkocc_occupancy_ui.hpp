#pragma once

#include <filesystem>
#include <nlohmann/json_fwd.hpp>

namespace perception::surround {
void DrawParkOccOccupancy(const nlohmann::json& report, const std::filesystem::path& folder);
void ReleaseParkOccOccupancy();
}
