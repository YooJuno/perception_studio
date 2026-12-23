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

void AddSegment(DrivingRoadMap& map, RoadLayer layer, const Point& from, const Point& to,
                bool crossing_stripe = false)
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
    map.cells[{cell(0), cell(1)}].push_back({begin, end, layer, crossing_stripe});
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

void AddCrossing(DrivingRoadMap& map, const std::vector<std::vector<Point>>& rings, Point axis)
{
  if (rings.front().size() < 3) return;
  for (const auto& ring : rings)
    for (std::size_t i = 0; i < ring.size(); ++i)
      AddSegment(map, RoadLayer::Crossing, ring[i], ring[(i+1)%ring.size()]);
  const double length = std::hypot(axis[0], axis[1]);
  if (length < .01) return;
  axis = {axis[0]/length, axis[1]/length};
  const auto& origin = rings.front().front();
  const auto local = [&](const Point& p) -> Point {
    const double x = p[0]-origin[0], y = p[1]-origin[1];
    return {x*axis[0] + y*axis[1], y*axis[0] - x*axis[1]};
  };
  std::vector<std::vector<Point>> projected;
  double start = 0., end = 0.;
  for (const auto& ring : rings) {
    auto& points = projected.emplace_back();
    for (const auto& p : ring) {
      const auto q = local(p);
      if (projected.size() == 1) {
        start = std::min(start, q[0]);
        end = std::max(end, q[0]);
      }
      points.push_back(q);
    }
  }
  // Use the map footprint for display. Even-odd intersections preserve concavities and holes.
  const auto count = static_cast<int>(std::clamp(std::floor((end-start)/.85), 1., 64.));
  const double step = (end-start)/count;
  if (step < .10) return;
  std::vector<double> cuts;
  for (int i = 0; i < count; ++i) {
    const double u = start + (i+.5)*step;
    cuts.clear();
    for (const auto& ring : projected) for (std::size_t j = 0; j < ring.size(); ++j) {
      const auto& a = ring[j];
      const auto& b = ring[(j+1)%ring.size()];
      if ((a[0] <= u) == (b[0] <= u)) continue;
      cuts.push_back(a[1] + (b[1]-a[1])*(u-a[0])/(b[0]-a[0]));
    }
    std::sort(cuts.begin(), cuts.end());
    const auto world = [&](double v) -> Point {
      return {origin[0] + axis[0]*u - axis[1]*v, origin[1] + axis[1]*u + axis[0]*v};
    };
    for (std::size_t j = 1; j < cuts.size(); j += 2)
      if (cuts[j]-cuts[j-1] > .14)
        AddSegment(map, RoadLayer::Crossing, world(cuts[j-1]+.06), world(cuts[j]-.06), true);
  }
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
    std::vector<Point> side, other;
    for (const auto& p : crossing.at("edge1")) side.push_back(ReadPoint(p));
    for (const auto& p : crossing.at("edge2")) other.push_back(ReadPoint(p));
    if (side.size() < 2 || other.size() < 2) continue;
    if (Distance(side.back(), other.back()) < Distance(side.back(), other.front()))
      std::reverse(other.begin(), other.end());
    const Point axis{side.back()[0]-side.front()[0], side.back()[1]-side.front()[1]};
    side.insert(side.end(), other.begin(), other.end());
    AddCrossing(map, {std::move(side)}, axis);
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
  for (const auto& row : document.at("ped_crossing")) {
    const auto& polygon = *polygons.at(row.at("polygon_token").get_ref<const std::string&>());
    std::vector<std::vector<Point>> rings(1);
    for (const auto& token : polygon.at("exterior_node_tokens")) rings.front().push_back(resolve(token));
    if (polygon.contains("holes")) for (const auto& hole : polygon.at("holes")) {
      auto& ring = rings.emplace_back();
      for (const auto& token : hole.at("node_tokens")) ring.push_back(resolve(token));
    }
    Point axis{};
    double longest = 0.;
    const auto& outer = rings.front();
    for (std::size_t i = 0; i < outer.size(); ++i) {
      const auto& a = outer[i];
      const auto& b = outer[(i+1)%outer.size()];
      if (const auto length = Distance(a, b); length > longest) {
        axis = {b[0]-a[0], b[1]-a[1]};
        longest = length;
      }
    }
    AddCrossing(map, rings, axis);
  }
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
