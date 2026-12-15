#pragma once

#include <nlohmann/json_fwd.hpp>

namespace perception::surround {
const nlohmann::json* Maneuver(const nlohmann::json& row);
bool ManeuverScores(const nlohmann::json& report, int& frame);
void DrawManeuver(const nlohmann::json& sample, float side, float wheelbase);
}
