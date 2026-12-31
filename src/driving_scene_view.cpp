#include "driving_scene_view.hpp"

#include "perception/alpamayo_plan.hpp"
#include "driving_calibration.hpp"
#include "driving_perception_results.hpp"
#include "perception/ego_path.hpp"
#include "driving_road_review.hpp"
#include "scene.hpp"

#include <Eigen/Geometry>
#include <imgui.h>
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <initializer_list>
#include <string>

namespace perception {
namespace {
using Vec = Eigen::Vector3d;
using Matrix = Eigen::Matrix<double, 4, 4, Eigen::RowMajor>;

constexpr ImU32 Caption = IM_COL32(171, 193, 207, 255);
constexpr ImU32 Cyan = IM_COL32(86, 223, 207, 255);
constexpr ImU32 Violet = IM_COL32(219, 155, 245, 245);
constexpr ImU32 Amber = IM_COL32(255, 185, 85, 255);
constexpr ImU32 CaseTrack = IM_COL32(130, 192, 255, 255);
constexpr ImU32 CaseReference = IM_COL32(255, 201, 89, 255);
using Perspective = DrivingPerspective;
constexpr double Near = Perspective::Near;

ImU32 Shaded(ImU32 color, float light)
{
  auto value = ImGui::ColorConvertU32ToFloat4(color);
  value.x = std::min(value.x * light, 1.f);
  value.y = std::min(value.y * light, 1.f);
  value.z = std::min(value.z * light, 1.f);
  return ImGui::ColorConvertFloat4ToU32(value);
}

enum class Form { Car, Van, Truck, Bus, Trailer, Construction, Person, Cycle, Cone, Other };

Form Shape(std::string label)
{
  std::transform(label.begin(), label.end(), label.begin(), [](unsigned char c) { return char(std::tolower(c)); });
  if (label == "person" || label.find("pedestrian") != std::string::npos) return Form::Person;
  if (label.find("cycl") != std::string::npos || label.find("rider") != std::string::npos) return Form::Cycle;
  if (label.rfind("vehicle.", 0) == 0) label.erase(0, 8);
  if (label == "car" || label == "regular_vehicle") return Form::Car;
  if (label == "van" || label == "ambulance" || label == "emergency.ambulance") return Form::Van;
  if (label == "trailer" || label == "vehicular_trailer") return Form::Trailer;
  if (label == "construction" || label == "construction_vehicle") return Form::Construction;
  if (label == "construction_cone" || label == "traffic_cone" || label == "movable_object.trafficcone")
    return Form::Cone;
  if (label == "bus" || label.rfind("bus.", 0) == 0 || label == "articulated_bus" || label == "school_bus")
    return Form::Bus;
  if (label == "truck" || label == "box_truck" || label == "truck_cab" || label == "pickup_truck")
    return Form::Truck;
  return Form::Other;
}

ImU32 ActorColor(Form form)
{
  switch (form) {
    case Form::Person: return IM_COL32(238, 178, 117, 255);
    case Form::Cycle: return IM_COL32(130, 208, 187, 255);
    case Form::Van: return IM_COL32(176, 201, 219, 255);
    case Form::Truck: return IM_COL32(187, 177, 165, 255);
    case Form::Bus: return IM_COL32(137, 181, 216, 255);
    case Form::Trailer: return IM_COL32(159, 172, 187, 255);
    case Form::Construction: return IM_COL32(226, 166, 84, 255);
    case Form::Cone: return IM_COL32(255, 144, 61, 255);
    default: return IM_COL32(173, 188, 201, 255);
  }
}

struct Actor {
  Vec center, size;
  double yaw;
  Form shape;
  ImU32 color;
  const ReviewBox* box{};
  const DrivingObject* prediction{};
  const RoadCone* cone{};
};

std::optional<Actor> ToActor(const ReviewBox& box, const Matrix& ego, const DrivingObject* prediction)
{
  Vec center = (ego * Eigen::Vector4d(box.center[0], box.center[1], box.center[2], 1.)).head<3>();
  if (prediction) {
    center.x() = prediction->ego_xy[0];
    center.y() = prediction->ego_xy[1];
  }
  const Vec size = Eigen::Map<const Vec>(box.size.data());
  // Keep the local scene bounded even for very large dataset barriers.
  if (!center.allFinite() || !size.allFinite() || size.minCoeff() <= 0. || size.maxCoeff() > 35. ||
      center.x() < -25. || center.x() > 80. || std::abs(center.y()) > 55. || std::abs(center.z()) > 18.) return {};
  const auto q = ReviewBoxOrientation(box);
  const Vec heading = ego.topLeftCorner<3, 3>() * (Eigen::Quaterniond(q[3], q[0], q[1], q[2]) * Vec::UnitX());
  const auto form = Shape(box.label);
  return Actor{center, size, prediction ? prediction->heading : std::atan2(heading.y(), heading.x()), form,
               prediction && (prediction->coasting || prediction->interpolated || prediction->backfilled)
                  ? IM_COL32(104, 125, 147, 255) : ActorColor(form), &box, prediction};
}

std::array<Vec, 4> Ring(const Actor& actor, double rear, double front, double half_width, double height)
{
  const auto c = std::cos(actor.yaw), s = std::sin(actor.yaw);
  const auto place = [&](double x, double y) {
    return Vec(actor.center.x() + x * c - y * s, actor.center.y() + x * s + y * c,
               actor.center.z() + height * actor.size.z());
  };
  return {place(front, half_width), place(rear, half_width), place(rear, -half_width), place(front, -half_width)};
}

struct Face {
  std::array<ImVec2, 5> points;
  int count{};
  double depth{};
  ImU32 color{};
  std::size_t actor{};
};

template <std::size_t Vertices>
std::optional<Face> ProjectFace(const Perspective& view, const std::array<Vec, Vertices>& world,
                                ImU32 color, std::size_t actor)
{
  const Vec normal = (world[1] - world[0]).cross(world[2] - world[0]);
  if (normal.dot(view.eye - world[0]) <= 0.) return {};
  std::array<Vec, Vertices> camera;
  std::transform(world.begin(), world.end(), camera.begin(), [&](const Vec& p) { return view.Camera(p); });
  Face face{};
  face.color = color;
  face.actor = actor;
  const auto add = [&](const Vec& point) {
    face.points[face.count++] = view.Screen(point);
    face.depth += point.z();
  };
  for (std::size_t i = 0; i < camera.size(); ++i) {
    const auto& a = camera[i];
    const auto& b = camera[(i + 1) % camera.size()];
    if (a.z() >= Near) add(a);
    if ((a.z() < Near) != (b.z() < Near)) add(Perspective::Intersect(a, b));
  }
  if (face.count < 3) return {};
  face.depth /= face.count;
  // ImGui expects clockwise screen-space polygons for antialiased fills.
  double signed_area = 0.;
  for (int i = 0; i < face.count; ++i) {
    const auto a = face.points[i], b = face.points[(i + 1) % face.count];
    signed_area += double(a.x) * b.y - double(a.y) * b.x;
  }
  if (signed_area < 0.)
    std::reverse(face.points.begin(), face.points.begin() + face.count);
  return face;
}

void FaceAt(std::vector<Face>& faces, const Perspective& view, const std::array<Vec, 4>& world,
            ImU32 color, std::size_t actor)
{
  if (const auto face = ProjectFace(view, world, color, actor)) faces.push_back(*face);
}

void Prism(std::vector<Face>& faces, const Perspective& view, const std::array<Vec, 4>& base,
           const std::array<Vec, 4>& top, ImU32 color, std::size_t actor, ImU32 sides = 0)
{
  FaceAt(faces, view, top, color, actor);
  constexpr std::array lights{.66f, .50f, .74f, .83f};
  for (std::size_t i = 0; i < base.size(); ++i) {
    const auto j = (i + 1) % base.size();
    FaceAt(faces, view, {base[i], base[j], top[j], top[i]}, Shaded(sides ? sides : color, lights[i]), actor);
  }
}

void Wheels(std::vector<Face>& faces, const Perspective& view, const Actor& actor, std::size_t index,
            std::initializer_list<double> axles)
{
  const double c = std::cos(actor.yaw), s = std::sin(actor.yaw);
  const Vec forward(c, s, 0.), left(-s, c, 0.);
  const double radius = std::min(actor.shape == Form::Car ? .38 : .46, actor.size.z() * .21);
  const double tire_width = std::min(.25, actor.size.y() * .16);
  constexpr int sides = 10;
  for (double x : axles) for (double side : {-1., 1.}) {
    const Vec center = actor.center + x * actor.size.x() * forward +
                       side * (.47 * actor.size.y()) * left + Vec(0., 0., -.48 * actor.size.z() + radius);
    const Vec beam = side * tire_width * left;
    const auto point = [&](int i) {
      const double angle = side * (6.283185307179586 * i / sides);
      return Vec(center + radius * (std::cos(angle) * forward + std::sin(angle) * Vec::UnitZ()));
    };
    for (int i = 0; i < sides; ++i) {
      const auto a = point(i), b = point(i + 1);
      const Vec at = a + beam * .5, bt = b + beam * .5;
      FaceAt(faces, view, {a - beam * .5, at, bt, b - beam * .5}, IM_COL32(21, 31, 42, 255), index);
      const std::array<Vec, 3> hub{center + beam * .5, bt, at};
      if (const auto face = ProjectFace(view, hub, IM_COL32(28, 40, 54, 255), index)) faces.push_back(*face);
    }
  }
}

void Mesh(std::vector<Face>& faces, const Perspective& view, const Actor& actor, std::size_t index)
{
  const auto length = actor.size.x() * .5, width = actor.size.y() * .5;
  const auto ring = [&](double back, double front, double half_width, double height) {
    return Ring(actor, length * back, length * front, width * half_width, height);
  };
  const ImU32 glass = IM_COL32(69, 95, 111, 255);
  if (actor.shape == Form::Cone) {
    Prism(faces, view, ring(-1., 1., 1., -.50), ring(-1., 1., 1., -.41), IM_COL32(68, 76, 83, 255), index);
    Prism(faces, view, ring(-.76, .76, .76, -.41), ring(-.51, .51, .51, -.04), actor.color, index);
    Prism(faces, view, ring(-.51, .51, .51, -.04), ring(-.39, .39, .39, .14), IM_COL32(248, 238, 215, 255), index);
    Prism(faces, view, ring(-.39, .39, .39, .14), ring(-.12, .12, .12, .50), actor.color, index);
    return;
  }
  if (actor.shape == Form::Car) {
    Wheels(faces, view, actor, index, {-.30, .29});
    Prism(faces, view, ring(-.89, .91, .94, -.29), ring(-1., .99, 1., -.01), actor.color, index);
    Prism(faces, view, ring(-1., .99, 1., -.01), ring(-.94, .88, .94, .085), Shaded(actor.color, 1.05f), index);
    Prism(faces, view, ring(-.69, .57, .79, .085), ring(-.52, .23, .71, .48),
          actor.box ? Shaded(actor.color, .96f) : IM_COL32(113, 245, 225, 255), index, glass);
    FaceAt(faces, view, ring(.79, .86, .76, .09), IM_COL32(230, 239, 246, 255), index);
    FaceAt(faces, view, ring(-.92, -.85, .76, .09), IM_COL32(210, 91, 96, 255), index);
    return;
  }
  if (actor.shape == Form::Van) {
    Wheels(faces, view, actor, index, {-.31, .31});
    Prism(faces, view, ring(-.98, .98, .95, -.28), ring(-1., 1., 1., .00), actor.color, index);
    Prism(faces, view, ring(-.97, .77, .94, .00), ring(-.93, .49, .90, .43), actor.color, index);
    const auto sill = ring(.742, .742, .85, .055), header = ring(.521, .521, .77, .392);
    FaceAt(faces, view, {sill[3], sill[0], header[0], header[3]}, glass, index);
    return;
  }
  if (actor.shape == Form::Truck || actor.shape == Form::Trailer) {
    const bool truck = actor.shape == Form::Truck;
    if (truck) Wheels(faces, view, actor, index, {-.34, .34});
    else Wheels(faces, view, actor, index, {-.34, -.23});
    Prism(faces, view, ring(-.98, .96, .88, -.36), ring(-1., 1., .93, -.22), Shaded(actor.color, .63f), index);
    const double cargo_front = truck ? .34 : .96;
    Prism(faces, view, ring(-1., cargo_front, 1., -.22), ring(-.98, cargo_front, .98, .50), actor.color, index);
    if (truck) {
      Prism(faces, view, ring(.40, 1., .96, -.26), ring(.42, .98, .96, .08), actor.color, index);
      Prism(faces, view, ring(.43, .97, .91, .08), ring(.47, .84, .86, .37), actor.color, index, glass);
    }
    return;
  }
  if (actor.shape == Form::Bus) {
    Wheels(faces, view, actor, index, {-.35, .34});
    Prism(faces, view, ring(-.94, .94, .94, -.33), ring(-1., 1., 1., .05), actor.color, index);
    Prism(faces, view, ring(-1., 1., 1., .05), ring(-.98, .96, .98, .40), actor.color, index, glass);
    Prism(faces, view, ring(-.98, .96, .98, .40), ring(-.95, .92, .91, .50), actor.color, index);
    return;
  }
  if (actor.shape == Form::Construction) {
    Prism(faces, view, ring(-.95, .95, .96, -.48), ring(-1., .99, 1., -.19), Shaded(actor.color, .48f), index);
    Prism(faces, view, ring(-.92, .85, .88, -.19), ring(-.90, .81, .87, .12), actor.color, index);
    Prism(faces, view, ring(.13, .72, .66, .12), ring(.18, .66, .62, .50), actor.color, index, glass);
    return;
  }
  if (actor.shape == Form::Person) {
    Prism(faces, view, ring(-.48, .48, .56, -.48), ring(-.50, .50, .55, -.02), Shaded(actor.color, .68f), index);
    Prism(faces, view, ring(-.52, .52, .70, -.03), ring(-.64, .64, .91, .30), actor.color, index);
    Prism(faces, view, ring(-.39, .39, .48, .30), ring(-.37, .37, .46, .50), Shaded(actor.color, 1.20f), index);
    return;
  }
  if (actor.shape == Form::Cycle) {
    Prism(faces, view, ring(-1., 1., .26, -.43), ring(-.90, .90, .38, -.20), Shaded(actor.color, .65f), index);
    Prism(faces, view, ring(-.43, .44, .60, -.20), ring(-.33, .38, .47, .40), actor.color, index);
    return;
  }
  Prism(faces, view, ring(-1., 1., 1., -.48), ring(-.96, .97, .96, .50), actor.color, index);
}

void Outline(ImDrawList& draw, const Perspective& view, const Actor& actor, ImU32 color, float weight)
{
  const double x = actor.size.x() * .5, y = actor.size.y() * .5;
  const auto base = Ring(actor, -x, x, y, -.5);
  const auto roof = Ring(actor, -x, x, y, .5);
  for (std::size_t i = 0; i < base.size(); ++i) {
    const auto j = (i + 1) % base.size();
    view.Line(draw, base[i], base[j], color, weight);
    view.Line(draw, roof[i], roof[j], color, weight);
    view.Line(draw, base[i], roof[i], color, weight);
  }
}

bool Inside(const Face& face, ImVec2 mouse)
{
  for (int i = 0; i < face.count; ++i) {
    const auto p = face.points[i], q = face.points[(i + 1) % face.count];
    if ((q.x-p.x)*(mouse.y-p.y) < (q.y-p.y)*(mouse.x-p.x)) return false;
  }
  return true;
}

void DrawSurface(ImDrawList& draw, const Perspective& view, const RoadObservation& road, double ground)
{
  const auto draw_rows = [&](const auto& strips, ImU32 color) {
    for (const auto& [x, right, left] : strips) {
      const std::array<Vec, 4> strip{Vec(x, right, ground), Vec(x + .25, right, ground),
                                     Vec(x + .25, left, ground), Vec(x, left, ground)};
      if (const auto face = ProjectFace(view, strip, color, 0))
        draw.AddConvexPolyFilled(face->points.data(), face->count, color);
    }
  };
  // Neighbouring cells share an edge. Anti-aliasing each edge leaves dark seams.
  const auto flags = draw.Flags;
  draw.Flags &= ~ImDrawListFlags_AntiAliasedFill;
  draw_rows(road.surface, IM_COL32(64, 112, 140, 172));
  if (road.show_paint) draw_rows(road.paint_strips, IM_COL32(193, 227, 250, 230));
  draw.Flags = flags;
}

void DrawMarkings(ImDrawList& draw, const Perspective& view, const RoadObservation& road, double ground)
{
  const auto world = [ground](const auto& xy) { return Vec(xy[0], xy[1], ground + .025); };
  constexpr auto stripe = IM_COL32(195, 211, 222, 185);
  for (const auto& bar : road.crossing_bars) {
    std::array<Vec, 4> corners;
    std::transform(bar.begin(), bar.end(), corners.begin(), world);
    if (const auto face = ProjectFace(view, corners, stripe, 0))
      draw.AddConvexPolyFilled(face->points.data(), face->count, stripe);
  }
  constexpr auto lane = IM_COL32(222, 235, 245, 240);
  std::vector<ImVec2> points;
  for (const auto& curve : road.lane_curves) {
    points.clear();
    for (const auto& xy : curve) {
      const auto p = view.Camera(world(xy));
      if (p.z() < Near) break;
      points.push_back(view.Screen(p));
    }
    if (points.size() == curve.size()) {
      draw.AddPolyline(points.data(), int(points.size()), lane, 0, 2.5f);
    } else {
      // When orbiting through a marking, clip the partial segments at the near plane.
      for (std::size_t i = 1; i < curve.size(); ++i)
        view.Line(draw, world(curve[i-1]), world(curve[i]), lane, 2.5f);
    }
  }
}

void RoadTraces(ImDrawList& draw, const Perspective& view, const RoadObservation& road, double ground)
{
  if (road.show_paint) for (const auto& trace : road.traces)
    for (std::size_t i = 1; i < trace.samples.size(); ++i) {
      const auto& a = trace.samples[i-1];
      const auto& b = trace.samples[i];
      view.Line(draw, Vec(a[0], a[1], ground + .035), Vec(b[0], b[1], ground + .035), IM_COL32(128, 193, 251, 240), 2.3f);
    }
}

constexpr ImU32 LampColors[]{IM_COL32(255, 95, 102, 255), IM_COL32(255, 199, 81, 255),
                            IM_COL32(90, 243, 154, 255), IM_COL32(188, 202, 214, 255)};

int LampIndex(std::string_view state)
{
  if (state == "red") return 0;
  if (state == "yellow") return 1;
  return state == "green" ? 2 : 3;
}

void SignalIcon(ImDrawList& draw, ImVec2 center, int lit)
{
  const ImVec2 from{center.x-9.f, center.y-17.f}, to{center.x+9.f, center.y+17.f};
  draw.AddRectFilled(from, to, IM_COL32(12, 20, 28, 255), 5.f);
  draw.AddRect(from, to, IM_COL32(192, 214, 228, 205), 5.f);
  for (int lamp = 0; lamp < 3; ++lamp) {
    const ImVec2 point{center.x, center.y + (lamp-1)*9.f};
    draw.AddCircleFilled(point, 3.15f, lit == lamp ? LampColors[lamp] : IM_COL32(69, 86, 100, 255));
  }
  if (lit == 3) draw.AddText({center.x-3.5f, center.y-6.5f}, LampColors[lit], "?");
}

void SignIcon(ImDrawList& draw, ImVec2 center, const RoadObject& hit, std::array<int, 2> image_size,
              const studio::render::Texture* image)
{
  const auto [left, top, right, bottom] = hit.bounds;
  const auto [w, h] = image_size;
  const auto scale = 37. / std::max(right-left, bottom-top);
  const ImVec2 half{std::max(8.f, float((right-left)*scale*.5)), std::max(8.f, float((bottom-top)*scale*.5))};
  const ImVec2 from{center.x-half.x, center.y-half.y}, to{center.x+half.x, center.y+half.y};
  draw.AddRectFilled({from.x-2.f, from.y-2.f}, {to.x+2.f, to.y+2.f}, IM_COL32(13, 24, 36, 255), 4.f);
  if (image && image->handle && w > 0 && h > 0) {
    draw.AddImageRounded(ImTextureID(image->handle), from, to, {float(left/w), float(top/h)},
                         {float(right/w), float(bottom/h)}, IM_COL32_WHITE, 2.f);
  } else {
    draw.AddRectFilled(from, to, IM_COL32(219, 230, 237, 255), 2.f);
    draw.AddText({center.x-3.5f, center.y-6.5f}, IM_COL32(36, 59, 76, 255), "?");
  }
  draw.AddRect(from, to, IM_COL32(224, 237, 249, 255), 2.f);
}

// Return the right edge of the camera-only badge so the orbit hint never overlaps it.
float RoadObjects(ImDrawList& draw, const Perspective& view, const RoadObservation& road, ImVec2 low, ImVec2 high,
                 const studio::render::Texture* camera_image, double ground)
{
  std::array<int, 4> camera_signals{};
  int camera_signs = 0;
  std::vector<ImVec2> icons;
  std::vector<std::pair<ImVec2, const std::string*>> readings;
  for (const auto& hit : road.objects) {
    if (hit.Signal() ? !road.show_signals : !road.show_signs) continue;
    if (!hit.cluster && hit.track.range <= 0.) {
      if (hit.Signal()) ++camera_signals[LampIndex(hit.state)];
      else ++camera_signs;
      continue;
    }
    const auto& position = hit.cluster ? hit.position : hit.track.point;
    const auto p = view.Camera(Eigen::Map<const Vec>(position.data()));
    if (p.z() < Near) continue;
    const auto screen = view.Screen(p);
    if (screen.x < low.x || screen.x > high.x || screen.y < low.y || screen.y > high.y) continue;
    // Keep closely spaced thumbnails readable. Leaders retain the measured
    // anchor even if the crop has to move up in screen space.
    ImVec2 icon = screen;
    const auto overlaps = [&](ImVec2 other) {
      return std::abs(other.x - icon.x) < 40.f && std::abs(other.y - icon.y) < 40.f;
    };
    while (icon.y > low.y + 62.f && std::any_of(icons.begin(), icons.end(), overlaps)) icon.y -= 42.f;
    icons.push_back(icon);
    const auto stem = IM_COL32(184, 209, 228, 155);
    view.Line(draw, Vec(position[0], position[1], ground), Eigen::Map<const Vec>(position.data()), stem, 1.3f);
    if (icon.y != screen.y) draw.AddLine(screen, icon, stem, 1.3f);
    if (hit.Signal()) SignalIcon(draw, icon, LampIndex(hit.state));
    else {
      SignIcon(draw, icon, hit, road.image_size, camera_image);
      if (!hit.live_reading.empty()) readings.emplace_back(icon, &hit.live_reading);
    }
    if (hit.cluster && ImGui::IsItemHovered() &&
        ImGui::IsMouseHoveringRect({icon.x - 19.f, icon.y - 19.f}, {icon.x + 19.f, icon.y + 19.f})) {
      const char* label = hit.Signal() ? "Traffic light" :
                          hit.live_reading.empty() ? "Traffic sign" : hit.live_reading.c_str();
      ImGui::SetTooltip("%s · %.1f m\n%zu LiDAR returns · %.0f%% camera score", label, hit.range, hit.cluster, 100. * hit.score);
    }
  }
  // Suppress crowded captions without moving the measured signs or covering a lamp.
  for (const auto& [at, text] : readings) {
    const ImVec2 size = ImGui::CalcTextSize(text->c_str());
    const float half = .5f * size.x + 6.f;
    if (size.x > 190.f || at.x-half < low.x || at.x+half > high.x || at.y-size.y < low.y+66.f) continue;
    if (std::any_of(icons.begin(), icons.end(), [&](const ImVec2& other) {
          return other.y < at.y && other.y > at.y-size.y-53.f && std::abs(other.x-at.x) < half+21.f;
        })) continue;
    if (std::any_of(readings.begin(), readings.end(), [&](const auto& other) {
          return other.second != text && std::abs(other.first.y-at.y) < size.y+8.f &&
                 std::abs(other.first.x-at.x) < half+6.f+.5f*ImGui::CalcTextSize(other.second->c_str()).x;
        })) continue;
    const ImVec2 start{at.x-half, at.y-size.y-30.f};
    draw.AddRectFilled(start, {at.x+half, at.y-24.f}, IM_COL32(10, 19, 30, 237), 4.f);
    draw.AddText({start.x+6.f, start.y+3.f}, IM_COL32(226, 236, 250, 255), text->c_str());
  }
  const auto camera_cones = road.show_cones ? std::count_if(road.cones.begin(), road.cones.end(),
      [](const RoadCone& cone) { return !cone.support; }) : 0;
  if (!camera_signs && !camera_cones &&
      std::none_of(camera_signals.begin(), camera_signals.end(), [](int n) { return n > 0; })) return low.x;
  const ImVec2 label{low.x+14.f, low.y+13.f};
  const char* title = "Camera only";
  const float width = ImGui::CalcTextSize(title).x;
  float end = label.x+width+12.f;
  for (const int count : camera_signals) if (count) end += 34.f;
  std::string objects;
  if (camera_signs) objects = std::to_string(camera_signs) + (camera_signs == 1 ? " sign" : " signs");
  if (camera_signs && camera_cones) objects += "  ·  ";
  if (camera_cones) objects += std::to_string(camera_cones) + (camera_cones == 1 ? " cone" : " cones");
  if (!objects.empty()) end += ImGui::CalcTextSize(objects.c_str()).x+6.f;
  draw.AddRectFilled({label.x-7.f, label.y-5.f}, {end+4.f, label.y+ImGui::GetFontSize()+5.f},
                     IM_COL32(11, 20, 30, 239), 5.f);
  draw.AddText(label, Caption, title);
  float x = label.x+width+12.f;
  for (int lamp = 0; lamp < 4; ++lamp) if (camera_signals[lamp]) {
    const auto count = std::to_string(camera_signals[lamp]);
    if (lamp == 3) draw.AddCircle({x+4.f, label.y+ImGui::GetFontSize()*.5f}, 3.5f, LampColors[lamp]);
    else draw.AddCircleFilled({x+4.f, label.y+ImGui::GetFontSize()*.5f}, 3.5f, LampColors[lamp]);
    draw.AddText({x+12.f, label.y}, Caption, count.c_str());
    x += 34.f;
  }
  if (!objects.empty()) draw.AddText({x, label.y}, Caption, objects.c_str());
  return end + 4.f;
}

const char* Evidence(const Actor& actor)
{
  if (!actor.prediction) return "Dataset label";
  const auto& object = *actor.prediction;
  if (object.interpolated) return "Interpolated track";
  if (object.coasting) return "Track prediction";
  if (object.backfilled) return "Backfilled detection";
  return object.evidence.empty() ? "LiDAR" : "Camera + LiDAR";
}
}

void DrivingSceneView::Reset()
{
  orbit_.Reset();
  selected_reference_.clear();
}

void DrivingSceneView::Draw(const SessionFrame& frame, const DrivingFrameResult* prediction,
                            std::string& selected, const std::vector<ReviewBox>* reference, const DrivingFrameResult* comparison,
                            const RoadObservation* road,
                            const studio::render::Texture* camera_image, double ground, const AlpamayoPlan* plan,
                            const DetectionCaseFocus* focus, bool show_road_mask, bool editing_labels)
{
  const bool has_ego = HasCaptureEgoPose(frame);
  const bool ego_geometry = has_ego && frame.world_from_lidar.has_value();
  if (!ego_geometry) ground = 0.;
  Matrix transform = Matrix::Identity();
  if (ego_geometry) {
    const auto ego = DrivingEgoFromLidar(frame);
    transform = Eigen::Map<const Matrix>(ego.data());
  } else if (frame.detector_from_lidar) transform = Eigen::Map<const Matrix>(frame.detector_from_lidar->data());
  ImGui::AlignTextToFramePadding();
  if (editing_labels) {
    ImGui::TextUnformatted("Label candidates");
    ImGui::SetItemTooltip("3D boxes being edited in Scene. Only approved boxes go into the export.");
  } else if (comparison && comparison->pinned) {
    ImGui::TextUnformatted("A outlined  ·  B solid");
    ImGui::SetItemTooltip("A is the pinned result. B is the new inference on the same frame.");
  } else if (comparison && !prediction && focus && !focus->comparison_track.empty()) {
    ImGui::TextUnformatted("Saved detections · B");
  } else if (prediction && prediction->pinned) {
    ImGui::TextUnformatted("Pinned detections · A");
    ImGui::SetItemTooltip("Model output kept from this frame for comparison.");
  } else if (prediction) {
    ImGui::TextUnformatted(prediction->current_playback ? "Model detections" : "Saved detections");
    ImGui::SetItemTooltip("%s", prediction->current_playback ? "Computed from this playback." : "From a saved analysis.");
  } else {
    ImGui::TextUnformatted(reference ? "Dataset labels" : "No 3D results");
    ImGui::SetItemTooltip("%s", reference ? "Official annotations for this frame." : "Run a detector in Analysis → Models.");
  }
  if (!has_ego) {
    SameLineIfFits("Sensor-centered");
    ImGui::TextDisabled("Sensor-centered");
    ImGui::SetItemTooltip("This capture has no synchronized ego pose.");
  }
  const bool live_road = road && road->live;
  if (live_road && show_road_mask && !road->surface.empty()) {
    SameLineIfFits("Road mask");
    ImGui::TextColored(ImGui::ColorConvertU32ToFloat4(IM_COL32(128, 193, 251, 255)), "Road mask");
    ImGui::SetItemTooltip("Current front image and local ground returns. Light strips show paint candidates.");
  } else if (!live_road && road && road->show_paint && !road->traces.empty()) {
    SameLineIfFits("Saved lane observations");
    ImGui::TextColored(ImGui::ColorConvertU32ToFloat4(IM_COL32(128, 193, 251, 255)), "Saved lane observations");
  }
  if (plan && has_ego) {
    SameLineIfFits("Alpamayo path");
    ImGui::TextColored(ImGui::ColorConvertU32ToFloat4(Amber), "Alpamayo path");
    if (ImGui::IsItemHovered() && ImGui::BeginTooltip()) {
      ImGui::TextUnformatted("6.4 s plan computed from this frame");
      if (!plan->explanation.empty()) {
        ImGui::PushTextWrapPos(ImGui::GetCursorPosX() + ImGui::GetFontSize() * 32.f);
        ImGui::TextUnformatted(plan->explanation.c_str());
        ImGui::PopTextWrapPos();
      }
      ImGui::EndTooltip();
    }
  }
  if (orbit_.Changed()) {
    SameLineIfFits("Reset view");
    if (ImGui::SmallButton("Reset view")) orbit_.Reset();
  }

  const auto area = ImGui::GetContentRegionAvail();
  if (area.x <= 2.f || area.y <= 2.f) return;
  ImGui::InvisibleButton("##DrivingScene3D", area, Perspective::Buttons);
  const bool hovered = ImGui::IsItemHovered();
  const auto& io = ImGui::GetIO();
  const auto drag = ImGui::GetMouseDragDelta(ImGuiMouseButton_Left);
  const bool picked = hovered && ImGui::IsItemDeactivated() && ImGui::IsMouseReleased(ImGuiMouseButton_Left) &&
                      !io.KeyShift && drag.x == 0.f && drag.y == 0.f;
  const auto low = ImGui::GetItemRectMin(), high = ImGui::GetItemRectMax();
  const auto distance = std::hypot(25.,9.);
  const auto elevation = std::atan2(9.,25.);
  orbit_.Update(hovered, ImGui::IsItemActive(), elevation, distance, Perspective::Focal(low,high));
  const Perspective view(low, high, orbit_, Vec(15.,0.,ground), distance, elevation, .42f);
  auto& draw = *ImGui::GetWindowDrawList();
  draw.PushClipRect(low, high, true);
  draw.AddRectFilledMultiColor(low, high, IM_COL32(15, 26, 39, 255), IM_COL32(15, 26, 39, 255),
                               IM_COL32(33, 51, 69, 255), IM_COL32(33, 51, 69, 255));
  constexpr auto grid = IM_COL32(117, 146, 172, 26);
  for (int x = -10; x <= 80; x += 10) view.Line(draw, Vec(x, -60., ground), Vec(x, 60., ground), grid);
  for (int y = -60; y <= 60; y += 10) view.Line(draw, Vec(-10., y, ground), Vec(80., y, ground), grid);
  if (plan && has_ego) {
    const double height = ground + .10;
    Vec start(0., 0., height);
    for (const auto& point : plan->waypoints) {
      const Vec end(point[0], point[1], height + point[2]);
      view.Line(draw, start, end, Amber, 3.f);
      start = end;
    }
  }
  if (live_road) {
    if (show_road_mask) DrawSurface(draw, view, *road, ground);
    else DrawMarkings(draw, view, *road, ground);
  } else if (road) RoadTraces(draw, view, *road, ground);

  std::vector<Actor> actors;
  if (has_ego) {
    const Vec tip(4., 0., ground + .07);
    view.Line(draw, Vec(2.55, 0., tip.z()), tip, Cyan, 2.f);
    view.Line(draw, Vec(3.55, .28, tip.z()), tip, Cyan, 2.f);
    view.Line(draw, Vec(3.55, -.28, tip.z()), tip, Cyan, 2.f);
    actors.push_back({Vec(0., 0., ground + .77), Vec(4.55, 1.86, 1.54), 0., Form::Car, IM_COL32(62, 202, 182, 255)});
  }
  if (prediction) {
    for (const auto& object : prediction->objects)
      if (!object.surface_review) if (auto actor = ToActor(object.box, transform, &object)) actors.push_back(*actor);
  } else if (reference && !focus) {
    for (const auto& box : *reference)
      if (auto actor = ToActor(box, transform, nullptr)) actors.push_back(*actor);
  }
  if (road && road->show_cones) for (const auto& cone : road->cones) {
    if (!cone.support) continue;
    const auto& [x, y, z] = cone.base;
    const auto color = ActorColor(Form::Cone);
    actors.push_back({Vec(x, y, z+.34), Vec(.49, .49, .68), 0., Form::Cone,
                      cone.ground ? Shaded(color, .80f) : color,
                      nullptr, nullptr, &cone});
  }
  std::vector<Face> faces;
  faces.reserve(actors.size() * 8);
  for (std::size_t i = 0; i < actors.size(); ++i) Mesh(faces, view, actors[i], i);
  std::stable_sort(faces.begin(), faces.end(), [](const Face& a, const Face& b) { return a.depth > b.depth; });
  const Actor* under_cursor = nullptr;
  for (const auto& face : faces) {
    draw.AddConvexPolyFilled(face.points.data(), face.count, face.color);
    if (hovered && Inside(face, io.MousePos)) under_cursor = &actors[face.actor];
  }
  if ((prediction || focus) && reference) for (const auto& box : *reference) {
    const bool case_box = focus && box.id == focus->reference;
    if (const auto actor = ToActor(box, transform, nullptr))
      Outline(draw, view, *actor, case_box ? CaseReference : IM_COL32(221, 229, 239, 115), case_box ? 4.8f : 1.f);
  }
  if (comparison) for (const auto& object : comparison->objects) {
    if (object.surface_review) continue;
    const bool focused = focus && focus->MatchesComparison(object.box);
    if (const auto actor = ToActor(object.box, transform, &object))
      Outline(draw, view, *actor, focused ? IM_COL32(250,112,201,255) : Violet, focused ? 2.8f : 1.2f);
  }
  const float badge_end = road ? RoadObjects(draw, view, *road, low, high, camera_image, ground) : low.x;
  if (picked && !focus) {
    if (under_cursor && under_cursor->box) {
      if (under_cursor->prediction) selected = under_cursor->box->id;
      else selected_reference_ = under_cursor->box->id;
    } else {
      selected.clear();
      selected_reference_.clear();
    }
  }
  const auto active = std::find_if(actors.begin(), actors.end(), [&](const Actor& actor) {
    if (focus) return actor.box && actor.prediction && actor.box->id == focus->track;
    return actor.box && (actor.prediction ? actor.box->id == selected : actor.box->id == selected_reference_);
  });
  if (active != actors.end()) {
    Outline(draw, view, *active, focus ? CaseTrack : Cyan, focus ? 2.8f : 1.6f);
    if (!active->prediction || !active->prediction->heading_uncertain) {
      const Vec forward(std::cos(active->yaw), std::sin(active->yaw), 0.);
      const Vec left(-forward.y(), forward.x(), 0.);
      const Vec arrow_start = active->center + Vec(0., 0., active->size.z() * .60);
      const Vec arrow_end = arrow_start + forward * (active->size.x() * .5 + .6);
      view.Line(draw, arrow_start, arrow_end, Cyan, 2.f);
      view.Line(draw, arrow_end, arrow_end - .38*forward + .18*left, Cyan, 2.f);
      view.Line(draw, arrow_end, arrow_end - .38*forward - .18*left, Cyan, 2.f);
    }
    char text[96];
    const auto range = active->center.head<2>().norm();
    std::snprintf(text, sizeof(text), "%s  ·  %.1f m", active->box->label.c_str(), range);
    const ImVec2 anchor{low.x + 15.f, high.y - 29.f};
    draw.AddText(anchor, Caption, text);
  }
  if (under_cursor && under_cursor->box && ImGui::BeginTooltip()) {
    ImGui::TextUnformatted(under_cursor->box->label.c_str());
    if (under_cursor->prediction) ImGui::TextDisabled("#%s", under_cursor->box->id.c_str());
    ImGui::TextDisabled("%s · %.1f m", Evidence(*under_cursor), under_cursor->center.head<2>().norm());
    ImGui::EndTooltip();
  }
  if (under_cursor && under_cursor->cone && ImGui::BeginTooltip()) {
    const auto& cone = *under_cursor->cone;
    ImGui::Text("Traffic cone  ·  %.1f m", cone.range);
    ImGui::TextDisabled(cone.ground ? "Ground estimate  ·  %zu LiDAR returns" : "Cone cluster  ·  %zu LiDAR returns",
                        cone.support);
    ImGui::EndTooltip();
  }
  if (hovered && !orbit_.Changed() && !under_cursor) {
    const char* controls = "Drag to rotate  ·  Right-drag to pan  ·  Scroll to zoom";
    const float width = ImGui::CalcTextSize(controls).x;
    if (width + 24.f < high.x - badge_end)
      draw.AddText({high.x - width - 12.f, low.y + 11.f}, Caption, controls);
  }
  draw.PopClipRect();
}
}
