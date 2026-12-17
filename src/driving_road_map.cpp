#include "driving_road_map.hpp"

#include <nlohmann/json.hpp>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <set>
#include <stdexcept>

namespace perception {
namespace {
using Json = nlohmann::json;
using Point = std::array<double, 2>;

Point ReadPoint(const Json& row)
{
  Point p{row.at("x").get<double>(), row.at("y").get<double>()};
  for (const double value : p)
    if (!std::isfinite(value) || std::abs(value) > 1.e6) throw std::runtime_error("Invalid map coordinate.");
  return p;
}

double Distance(const Point& a, const Point& b)
{
  return std::hypot(a[0] - b[0], a[1] - b[1]);
}

void AddSegment(DrivingRoadMap& map, RoadLayer layer, const Point& from, const Point& to)
{
  const double length = Distance(from, to);
  if (length < .001) return;
  if (length > 20'000.) throw std::runtime_error("A road boundary segment is outside the map.");
  const auto count = static_cast<int>(std::ceil(length / DrivingRoadMap::CellMeters));
  const Point step{(to[0] - from[0]) / count, (to[1] - from[1]) / count};
  auto begin = from;
  for (int i = 1; i <= count; ++i) {
    const Point end{from[0] + i * step[0], from[1] + i * step[1]};
    const auto cell = [&](std::size_t axis) {
      return static_cast<int>(std::floor((begin[axis] + end[axis]) * .5 / DrivingRoadMap::CellMeters));
    };
    map.cells[{cell(0), cell(1)}].push_back({begin, end, layer});
    begin = end;
  }
}

template <typename Resolve>
void AddPath(DrivingRoadMap& map, RoadLayer layer, const Json& path, Resolve resolve, bool closed = false)
{
  if (!path.is_array() || path.size() < 2) return;
  auto previous = resolve(path.front());
  for (std::size_t i = 1; i < path.size(); ++i) {
    const auto current = resolve(path.at(i));
    AddSegment(map, layer, previous, current);
    previous = current;
  }
  if (closed) AddSegment(map, layer, previous, resolve(path.front()));
}

void ReadArgoverse(DrivingRoadMap& map, const Json& document)
{
  for (const auto& lane : document.at("lane_segments")) {
    AddPath(map, RoadLayer::LaneDivider, lane.at("left_lane_boundary"), ReadPoint);
    AddPath(map, RoadLayer::LaneDivider, lane.at("right_lane_boundary"), ReadPoint);
  }
  for (const auto& area : document.at("drivable_areas"))
    AddPath(map, RoadLayer::DrivableBoundary, area.at("area_boundary"), ReadPoint, true);
  for (const auto& crossing : document.at("pedestrian_crossings")) {
    const auto& side = crossing.at("edge1");
    auto other = crossing.at("edge2");
    if (side.size() < 2 || other.size() < 2) continue;
    if (Distance(ReadPoint(side.back()), ReadPoint(other.back())) < Distance(ReadPoint(side.back()), ReadPoint(other.front())))
      std::reverse(other.begin(), other.end());
    AddPath(map, RoadLayer::Crossing, side, ReadPoint);
    AddPath(map, RoadLayer::Crossing, other, ReadPoint);
    AddSegment(map, RoadLayer::Crossing, ReadPoint(side.back()), ReadPoint(other.front()));
    AddSegment(map, RoadLayer::Crossing, ReadPoint(other.back()), ReadPoint(side.front()));
  }
}

void ReadNuScenes(DrivingRoadMap& map, const Json& document)
{
  if (document.at("version") != "1.3") throw std::runtime_error("Expected the nuScenes 1.3 road map.");
  std::map<std::string, Point> nodes;
  std::map<std::string, const Json*> lines, polygons;
  for (const auto& row : document.at("node")) nodes.emplace(row.at("token").get<std::string>(), ReadPoint(row));
  for (const auto& row : document.at("line")) lines.emplace(row.at("token").get<std::string>(), &row.at("node_tokens"));
  for (const auto& row : document.at("polygon")) polygons.emplace(row.at("token").get<std::string>(), &row);
  const auto resolve = [&](const Json& token) { return nodes.at(token.get_ref<const std::string&>()); };
  for (const auto& row : document.at("lane_divider"))
    AddPath(map, RoadLayer::LaneDivider, *lines.at(row.at("line_token").get_ref<const std::string&>()), resolve);
  for (const auto& row : document.at("road_divider"))
    AddPath(map, RoadLayer::RoadDivider, *lines.at(row.at("line_token").get_ref<const std::string&>()), resolve);
  const auto add_polygon = [&](const Json& token, RoadLayer layer) {
    const auto& polygon = *polygons.at(token.get_ref<const std::string&>());
    AddPath(map, layer, polygon.at("exterior_node_tokens"), resolve, true);
    if (polygon.contains("holes")) for (const auto& hole : polygon.at("holes"))
      AddPath(map, layer, hole.at("node_tokens"), resolve, true);
  };
  for (const auto& row : document.at("ped_crossing")) add_polygon(row.at("polygon_token"), RoadLayer::Crossing);
  std::set<std::string> areas;
  for (const auto& area : document.at("drivable_area")) for (const auto& token : area.at("polygon_tokens"))
    if (areas.insert(token.get<std::string>()).second) add_polygon(token, RoadLayer::DrivableBoundary);
}
}

DrivingRoadMap ReadDrivingRoadMap(const std::filesystem::path& file)
{
  std::error_code status;
  const auto size = std::filesystem::file_size(file, status);
  if (status || size == 0 || size > 32 * 1024 * 1024) throw std::runtime_error("The road map file is missing or too large.");
  std::ifstream stream(file);
  const auto document = Json::parse(stream);
  DrivingRoadMap map;
  if (document.contains("lane_segments")) ReadArgoverse(map, document);
  else ReadNuScenes(map, document);
  if (map.cells.empty()) throw std::runtime_error("The road map has no usable geometry.");
  return map;
}
}
