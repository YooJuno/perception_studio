#pragma once
#include <nlohmann/json_fwd.hpp>

namespace perception::surround
{
const nlohmann::json* DrawNearFieldScores(const nlohmann::json& report, bool busy, int& direction);

struct LabelScores {
  const nlohmann::json *Draw(const nlohmann::json &report, bool busy);
  bool Errors(const nlohmann::json &views, int &camera);
  int group{1};
  bool errors{}, focus{};
};
}
