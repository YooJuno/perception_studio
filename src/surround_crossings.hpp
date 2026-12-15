#pragma once

#include <nlohmann/json.hpp>
#include <array>
#include <stdexcept>

namespace perception::surround {
inline void ValidateCrossings(const nlohmann::json& stats, const nlohmann::json& frames)
{
  const auto& events = stats.at("events");
  if (!events.is_array() || events.size() != stats.at("total").get<std::size_t>())
    throw std::runtime_error("Invalid crossing count.");
  int missing = 0, changed = 0;
  for (const auto& item : events) {
    const int i = item.at("before").get<int>(), j = item.at("index").get<int>();
    if (i < 0 || i >= int(frames.size()) || j != i + 1 || j >= int(frames.size()) ||
        frames.at(i).at("scene") != frames.at(j).at("scene") || item.at("camera") == item.at("old_camera"))
      throw std::runtime_error("Invalid crossing interval.");
    for (const bool prior : {true, false}) {
      const auto& id = item.at(prior ? "old_id" : "id");
      const auto& uv = item.at(prior ? "old_uv" : "uv");
      if ((!id.is_null() && (!id.is_number_integer() || id.get<int>() < 0)) ||
          item.at(prior ? "old_camera" : "camera").get<std::size_t>() >= 6 || !uv.is_array() || uv.size() != 2)
        throw std::runtime_error("Invalid crossing endpoint.");
      for (const float v : uv.get<std::array<float,2>>())
        if (!(v >= 0 && v <= 1)) throw std::runtime_error("Projection outside image.");
    }
    const bool absent = item.at("old_id").is_null() || item.at("id").is_null();
    const bool switched = !absent && item.at("old_id") != item.at("id");
    if (item.at("switched") != switched) throw std::runtime_error("Inconsistent crossing ID.");
    missing += absent;
    changed += switched;
  }
  if (stats.at("missing") != missing || stats.at("switched") != changed ||
      stats.at("retained") != int(events.size()) - missing - changed)
    throw std::runtime_error("Inconsistent crossing scores.");
}

// Each model sorts failures first. Keep the same annotated target selected when switching rows.
inline int FindCrossing(const nlohmann::json& events, const nlohmann::json& selected)
{
  for (int i = 0; i < int(events.size()); ++i) {
    const auto& event = events.at(i);
    if (event.at("index") == selected.at("index") && event.at("camera") == selected.at("camera") &&
        event.at("uv") == selected.at("uv") && event.at("old_uv") == selected.at("old_uv")) return i;
  }
  return -1;
}
}
