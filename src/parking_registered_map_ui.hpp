#pragma once

#include <filesystem>
#include <nlohmann/json_fwd.hpp>

namespace perception::surround {
void DrawRegisteredParkOccMap(const nlohmann::json& report, const std::filesystem::path& folder);
void ReleaseRegisteredParkOccMap();
}
