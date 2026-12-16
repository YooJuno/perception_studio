#pragma once

#include <functional>
#include <nlohmann/json_fwd.hpp>

namespace perception::surround {
using OverlapPhoto = std::function<void(int frame, int camera, const nlohmann::json& label,
                                       const nlohmann::json* detection, int slot, float width, float height)>;
void OverlapView(const nlohmann::json& result, const nlohmann::json& frames, int& selected, const OverlapPhoto& photo);
}
