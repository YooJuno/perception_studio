#pragma once

#include <nlohmann/json_fwd.hpp>

namespace perception {
void DrawOccTrack360EgoPath(const nlohmann::json& motion, float width, float height);
}
