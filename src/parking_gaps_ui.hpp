#pragma once
#include <nlohmann/json_fwd.hpp>

namespace perception::surround
{
void ParkingGapsView(const nlohmann::json &report);
}
