#pragma once

#include "perception/session.hpp"

#include <nlohmann/json_fwd.hpp>

namespace perception {
struct AlpamayoPlan {
  std::vector<std::array<double, 3>> waypoints;
  std::string explanation;
};

nlohmann::json PrepareAlpamayoInput(const PreparedSession& session, std::size_t index);
AlpamayoPlan ReadAlpamayoPlan(const std::filesystem::path& file, const SessionFrame& anchor);
}
