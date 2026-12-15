#pragma once

#include <nlohmann/json.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace perception::workcell {
using nlohmann::json;
using Boxes = std::vector<std::array<float, 6>>;

inline Boxes Read(const json& report)
{
  if (!report.contains("workcell")) return {};
  const auto& cell = report.at("workcell");
  const auto& boxes = cell.at("boxes_m");
  if (cell.at("frame") != "robot_base" || !boxes.is_array() || boxes.empty() || boxes.size() > 4 ||
      cell.at("tool_size_m") != json::array({.08, .12, report.at("fixture").at(4)}))
    throw std::runtime_error("Invalid virtual equipment setup");
  Boxes result;
  for (const auto& item : boxes) {
    if (!item.is_array() || item.size() != 6) throw std::runtime_error("Invalid equipment box");
    const auto box = item.get<Boxes::value_type>();
    for (int i = 0; i < 6; ++i)
      if (!std::isfinite(box[i]) || std::abs(box[i]) > 3.f || (i >= 3 && box[i] < .01f))
        throw std::runtime_error("Invalid equipment dimensions");
    result.push_back(box);
  }
  return result;
}

inline bool Swept(const json& report)
{
  if (!report.contains("equipment_sweep")) return false;
  const auto& protocol = report.at("equipment_sweep");
  if (!report.contains("workcell") || protocol.at("method") != "joint_linear_projection_v1" ||
      protocol.at("max_depth") != 12 || protocol.at("max_nodes") != 1023 || protocol.at("tolerance_m") != 1e-7)
    throw std::runtime_error("Unexpected equipment sweep settings");
  return true;
}

inline void Validate(const json& segment, const Boxes& boxes, bool swept = false)
{
  const auto& reasons = segment.at("reasons");
  if (!reasons.is_array() || (std::find(reasons.begin(), reasons.end(), "equipment") != reasons.end()) != segment.contains("contact"))
    throw std::runtime_error("Missing equipment contact information");
  if (!segment.contains("contact")) return;
  const auto& hit = segment.at("contact");
  if (segment.at("status") != "blocked" || !hit.at("box").is_number_unsigned() || hit.at("box") >= boxes.size() ||
      !hit.at("link").is_string() || !hit.at("links_m").is_array() || hit.at("links_m").size() != 8 ||
      !hit.at("joints_deg").is_array() || hit.at("joints_deg").size() != 6)
    throw std::runtime_error("Invalid equipment contact");
  for (double q : hit.at("joints_deg").get<std::array<double, 6>>())
    if (!std::isfinite(q)) throw std::runtime_error("Invalid contact joints");
  if (hit.contains("outlines_m")) {
    const auto& outlines = hit.at("outlines_m");
    if (!outlines.is_array() || outlines.size() != 2) throw std::runtime_error("Invalid contact projections");
    for (const auto& polygon : outlines) {
      if (!polygon.is_array() || polygon.size() < 3 || polygon.size() > 32)
        throw std::runtime_error("Invalid contact outline");
      for (const auto& point : polygon) {
        if (!point.is_array() || point.size() != 2) throw std::runtime_error("Invalid outline vertex");
        for (double x : point.get<std::array<double, 2>>())
          if (!std::isfinite(x) || std::abs(x) > 8.) throw std::runtime_error("Invalid outline coordinate");
      }
    }
  }
  if (hit.contains("interval")) {
    const auto& interval = hit.at("interval");
    const auto t = interval.at("fraction").get<double>();
    if (!swept || !(t > 0. && t < 1.) || interval.at("start_deg").size() != 6 || interval.at("end_deg").size() != 6)
      throw std::runtime_error("Invalid equipment sweep interval");
    for (int i = 0; i < 6; ++i) {
      const double a = interval.at("start_deg").at(i).get<double>();
      const double b = interval.at("end_deg").at(i).get<double>();
      if (!std::isfinite(a) || !std::isfinite(b) || std::abs(a - b) > 12.00001 ||
          std::abs(a + t * (b - a) - hit.at("joints_deg").at(i).get<double>()) > 1e-6)
        throw std::runtime_error("Invalid interpolated equipment contact");
    }
  }
  const auto check = [](const json& point) {
    if (!point.is_array() || point.size() != 3) throw std::runtime_error("Invalid contact point");
    for (double x : point.get<std::array<double, 3>>())
      if (!std::isfinite(x) || std::abs(x) > 8.) throw std::runtime_error("Invalid contact coordinate");
  };
  check(hit.at("point_m"));
  for (const auto& point : hit.at("links_m")) check(point);
}

inline const json* Contact(const json& path)
{
  if (path.contains("contact")) return &path.at("contact");
  if (path.contains("retreat") && path.at("retreat").contains("contact")) return &path.at("retreat").at("contact");
  return nullptr;
}
}  // namespace perception::workcell
