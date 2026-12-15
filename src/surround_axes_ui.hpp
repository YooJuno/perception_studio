#pragma once
#include <functional>
#include <nlohmann/json_fwd.hpp>

namespace perception::surround
{
using AxisCamera = std::function<void(int, int, int, float, float)>;
void AxesView(const nlohmann::json &report, int &index, const AxisCamera &photo);
}
