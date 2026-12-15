#pragma once
#include <nlohmann/json_fwd.hpp>

namespace perception::surround
{
void CompareProfiles(const nlohmann::json &single, const nlohmann::json &parallel);
}
