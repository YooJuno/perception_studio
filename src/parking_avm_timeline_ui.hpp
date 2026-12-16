#pragma once

#include <nlohmann/json_fwd.hpp>
#include <optional>
#include <string>

namespace perception::surround {
struct AvmTimelinePick {
  int frame, pair;
  std::string digest;
  std::optional<bool> groundOnly;
};

std::optional<AvmTimelinePick> DrawAvmTimeline(const nlohmann::json& scan, int& selected, bool busy);
}
