#pragma once

#include "perception/industrial.hpp"

namespace perception::industrial {
inline constexpr double kDefaultViewPositionM = .02;
inline constexpr double kDefaultViewRotationDeg = 15.;

Json CheckPoseConsistency(const std::vector<std::filesystem::path>& reports, double max_position_m,
                          double max_rotation_deg);
void DrawPoseConsistency(const Json& report);
}
