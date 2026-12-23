#include "driving_scene_view.hpp"

#include "driving_calibration.hpp"
#include "driving_perception_results.hpp"
#include "driving_road_map.hpp"
#include "driving_road_review.hpp"

#include <Eigen/Geometry>
#include <imgui.h>
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <string>

namespace perception {
namespace {
using Vec = Eigen::Vector3d;
using Matrix = Eigen::Matrix<double, 4, 4, Eigen::RowMajor>;

constexpr ImU32 Caption = IM_COL32(171, 193, 207, 255);
constexpr ImU32 Cyan = IM_COL32(86, 223, 207, 255);
constexpr ImU32 Violet = IM_COL32(219, 155, 245, 245);
constexpr double Near = .7;

class Perspective {
public:
  Perspective(ImVec2 low, ImVec2 high, double zoom)
      : eye(-10. * zoom, 0., 9. * zoom), center{(low.x + high.x) * .5f, low.y + (high.y - low.y) * .42f},
        focal(std::min((high.y - low.y) * .94f, (high.x - low.x) * .87f)) {}

  Vec Camera(const Vec& point) const
  {
    const auto delta = point - eye;
    return {-delta.y(), up.dot(delta), forward.dot(delta)};
  }

  ImVec2 Screen(const Vec& camera) const
  {
    return {center.x + focal * float(camera.x() / camera.z()), center.y - focal * float(camera.y() / camera.z())};
  }

  void Line(ImDrawList& draw, const Vec& a, const Vec& b, ImU32 color, float weight = 1.f) const
  {
    auto p = Camera(a), q = Camera(b);
    if (p.z() < Near && q.z() < Near) return;
    if (p.z() < Near) p = Intersect(p, q);
    if (q.z() < Near) q = Intersect(q, p);
    draw.AddLine(Screen(p), Screen(q), color, weight);
  }

  static Vec Intersect(const Vec& a, const Vec& b)
  {
    return a + (b - a) * ((Near - a.z()) / (b.z() - a.z()));
  }

  const Vec eye;

private:
  const Vec forward = Vec(25., 0., -9.).normalized(), up = Vec(9., 0., 25.).normalized();
  ImVec2 center;
  float focal;
};

ImU32 Shaded(ImU32 color, float light)
{
  auto value = ImGui::ColorConvertU32ToFloat4(color);
  value.x = std::min(value.x * light, 1.f);
  value.y = std::min(value.y * light, 1.f);
  value.z = std::min(value.z * light, 1.f);
  return ImGui::ColorConvertFloat4ToU32(value);
}

enum class Form { Car, Vehicle, Person, Cycle, Other };

Form Shape(std::string label, double length)
{
  std::transform(label.begin(), label.end(), label.begin(), [](unsigned char c) { return char(std::tolower(c)); });
  if (label == "person" || label.find("pedestrian") != std::string::npos) return Form::Person;
  if (label.find("cycl") != std::string::npos || label.find("rider") != std::string::npos) return Form::Cycle;
  if (label == "car" || label.find("regular_vehicle") != std::string::npos || label == "vehicle.car") return Form::Car;
  if (length > 3. || label.find("vehicle") != std::string::npos || label.find("bus") != std::string::npos) return Form::Vehicle;
  return Form::Other;
}

struct Actor {
  Vec center, size;
  double yaw;
  Form shape;
  ImU32 color;
  const ReviewBox* box{};
  const DrivingObject* prediction{};
};

std::optional<Actor> ToActor(const ReviewBox& box, const Matrix& ego, const DrivingObject* prediction)
{
  const Vec center = (ego * Eigen::Vector4d(box.center[0], box.center[1], box.center[2], 1.)).head<3>();
  const Vec size = Eigen::Map<const Vec>(box.size.data());
  // Keep the local scene bounded even for very large dataset barriers.
  if (!center.allFinite() || !size.allFinite() || size.minCoeff() <= 0. || size.maxCoeff() > 35. ||
      center.x() < -25. || center.x() > 80. || std::abs(center.y()) > 55. || std::abs(center.z()) > 18.) return {};
  const auto q = ReviewBoxOrientation(box);
  const Vec heading = ego.topLeftCorner<3, 3>() * (Eigen::Quaterniond(q[3], q[0], q[1], q[2]) * Vec::UnitX());
  const auto form = Shape(box.label, size.x());
  const auto color = form == Form::Person ? IM_COL32(238, 178, 117, 255) :
      form == Form::Cycle ? IM_COL32(130, 208, 187, 255) : IM_COL32(173, 188, 201, 255);
  return Actor{center, size, std::atan2(heading.y(), heading.x()), form,
               prediction && (prediction->coasting || prediction->interpolated || prediction->backfilled)
                  ? IM_COL32(104, 125, 147, 255) : color, &box, prediction};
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

void CarWheels(std::vector<Face>& faces, const Perspective& view, const Actor& actor, std::size_t index)
{
  const double c = std::cos(actor.yaw), s = std::sin(actor.yaw);
  const Vec forward(c, s, 0.), left(-s, c, 0.);
  const double radius = std::min(.38, actor.size.z() * .21);
  const double tire_width = std::min(.25, actor.size.y() * .16);
  constexpr int sides = 10;
  for (double x : {-.30, .29}) for (double side : {-1., 1.}) {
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
  if (actor.shape == Form::Car) {
    CarWheels(faces, view, actor, index);
    Prism(faces, view, ring(-.89, .91, .94, -.29), ring(-1., .99, 1., -.01), actor.color, index);
    Prism(faces, view, ring(-1., .99, 1., -.01), ring(-.94, .88, .94, .085), Shaded(actor.color, 1.05f), index);
    Prism(faces, view, ring(-.69, .57, .79, .085), ring(-.52, .23, .71, .48),
          actor.box ? Shaded(actor.color, .96f) : IM_COL32(113, 245, 225, 255), index,
          IM_COL32(69, 95, 111, 255));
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

void MapLines(ImDrawList& draw, const Perspective& view, const DrivingRoadMap& map,
              const std::array<double, 16>& world)
{
  const double x = world[3], y = world[7], norm = std::hypot(world[0], world[4]);
  if (norm < 1.e-8 || std::abs(x) > 1.e6 || std::abs(y) > 1.e6) return;
  const double fx = world[0] / norm, fy = world[4] / norm;
  const auto cell = [](double q) { return static_cast<int>(std::floor(q / DrivingRoadMap::CellMeters)); };
  const auto local = [&](const std::array<double, 2>& p) {
    const double dx = p[0]-x, dy = p[1]-y;
    return Vec(fx*dx + fy*dy, fx*dy - fy*dx, .015);
  };
  for (int bx = cell(x-82.); bx <= cell(x+82.); ++bx)
    for (int by = cell(y-82.); by <= cell(y+82.); ++by) {
      const auto found = map.cells.find({bx, by});
      if (found == map.cells.end()) continue;
      for (const auto& segment : found->second) {
        const auto a = local(segment.from), b = local(segment.to);
        if (a.head<2>().norm() > 95. && b.head<2>().norm() > 95.) continue;
        switch (segment.layer) {
          case RoadLayer::LaneDivider: view.Line(draw, a, b, IM_COL32(199, 211, 224, 200), 1.8f); break;
          case RoadLayer::RoadDivider: view.Line(draw, a, b, IM_COL32(239, 182, 102, 220), 2.f); break;
          case RoadLayer::Crossing: view.Line(draw, a, b, IM_COL32(154, 189, 221, 235), 2.5f); break;
          case RoadLayer::DrivableBoundary: view.Line(draw, a, b, IM_COL32(101, 130, 157, 180), 1.7f); break;
        }
      }
    }
}

void RoadLabels(ImDrawList& draw, const Perspective& view, const RoadObservation& road)
{
  if (road.show_paint) for (const auto& trace : road.traces)
    for (std::size_t i = 1; i < trace.samples.size(); ++i) {
      const auto& a = trace.samples[i-1];
      const auto& b = trace.samples[i];
      view.Line(draw, Vec(a[0], a[1], .035), Vec(b[0], b[1], .035), IM_COL32(128, 193, 251, 240), 2.3f);
    }
  for (const auto& hit : road.objects) {
    if (!hit.cluster || (hit.Signal() ? !road.show_signals : !road.show_signs)) continue;
    const auto p = view.Camera(Eigen::Map<const Vec>(hit.position.data()));
    if (p.z() < Near) continue;
    const auto screen = view.Screen(p);
    const auto color = hit.state == "red" ? IM_COL32(251, 111, 112, 255) :
                       hit.state == "green" ? IM_COL32(107, 226, 152, 255) :
                       hit.state == "yellow" ? IM_COL32(248, 201, 100, 255) : IM_COL32(161, 182, 223, 255);
    draw.AddRectFilled({screen.x-5, screen.y-7}, {screen.x+5, screen.y+7}, IM_COL32(12, 20, 31, 255), 3.f);
    draw.AddCircleFilled(screen, 3.f, color);
  }
}

const char* Evidence(const Actor& actor)
{
  if (!actor.prediction) return "Dataset label";
  const auto& object = *actor.prediction;
  if (object.coasting) return "Track prediction";
  if (object.interpolated) return "Interpolated track";
  if (object.backfilled) return "Backfilled detection";
  return object.evidence.empty() ? "LiDAR" : "Camera + LiDAR";
}
}

void DrivingSceneView::Reset()
{
  path_frame_.reset();
  path_.clear();
  selected_reference_.clear();
}

void DrivingSceneView::Draw(const PreparedSession& session, std::size_t position, const DrivingFrameResult* prediction,
                            std::string& selected, const std::vector<ReviewBox>* reference, const DrivingFrameResult* comparison,
                            const DrivingRoadMap* map, std::string_view map_status, const RoadObservation* road)
{
  const auto& frame = session.frames.at(position);
  const bool has_ego = HasCaptureEgoPose(frame);
  const bool ego_geometry = has_ego && frame.world_from_lidar.has_value();
  Matrix transform = Matrix::Identity();
  if (ego_geometry) {
    const auto ego = DrivingEgoFromLidar(frame);
    transform = Eigen::Map<const Matrix>(ego.data());
  } else if (frame.detector_from_lidar) transform = Eigen::Map<const Matrix>(frame.detector_from_lidar->data());
  if (path_frame_ != position) {
    path_frame_ = position;
    path_ = has_ego ? SampleRecordedEgoPath(session, position) : std::vector<EgoPathSample>{};
  }

  ImGui::AlignTextToFramePadding();
  ImGui::TextUnformatted(prediction ? "Model detections" : reference ? "Dataset labels" : "No 3D detections");
  ImGui::SetItemTooltip("%s", prediction ? "Current perception output for this frame." :
                       reference ? "Official dataset objects for this frame." : "Run perception to load detected objects.");
  if (!has_ego) {
    SameLineIfFits("Sensor-centered");
    ImGui::TextDisabled("Sensor-centered");
    ImGui::SetItemTooltip("This capture has no synchronized ego pose.");
  }
  const bool mapped = map && has_ego;
  if (mapped || !map_status.empty()) {
    const auto text = mapped ? std::string_view("HD map") : map_status;
    SameLineIfFits(text.data());
    ImGui::TextDisabled("%.*s", int(text.size()), text.data());
  }
  if (road && road->show_paint && !road->traces.empty()) {
    SameLineIfFits("Lane observations");
    ImGui::TextColored(ImGui::ColorConvertU32ToFloat4(IM_COL32(128, 193, 251, 255)), "Lane observations");
  }
  SameLineIfFits("Recorded path");
  ImGui::BeginDisabled(!has_ego);
  ImGui::Checkbox("Recorded path", &show_path_);
  ImGui::EndDisabled();
  ImGui::SetItemTooltip("The recorded ego trajectory for the next three seconds.");
  if (zoom_ != 1.f) {
    SameLineIfFits("Reset zoom");
    if (ImGui::SmallButton("Reset zoom")) zoom_ = 1.f;
  }

  const auto area = ImGui::GetContentRegionAvail();
  if (area.x <= 2.f || area.y <= 2.f) return;
  ImGui::InvisibleButton("##DrivingScene3D", area);
  const bool hovered = ImGui::IsItemHovered();
  const auto& io = ImGui::GetIO();
  if (hovered && io.MouseWheel != 0.f) zoom_ = std::clamp(zoom_ * std::pow(.88f, io.MouseWheel), .72f, 2.2f);
  const auto low = ImGui::GetItemRectMin(), high = ImGui::GetItemRectMax();
  const Perspective view(low, high, zoom_);
  auto& draw = *ImGui::GetWindowDrawList();
  draw.PushClipRect(low, high, true);
  draw.AddRectFilledMultiColor(low, high, IM_COL32(15, 26, 39, 255), IM_COL32(15, 26, 39, 255),
                               IM_COL32(33, 51, 69, 255), IM_COL32(33, 51, 69, 255));
  for (int x = -10; x <= 80; x += 5)
    view.Line(draw, Vec(x, -60., 0.), Vec(x, 60., 0.), IM_COL32(117, 146, 172, 27));
  for (int y = -60; y <= 60; y += 5)
    view.Line(draw, Vec(-10., y, 0.), Vec(80., y, 0.), IM_COL32(117, 146, 172, 27));
  if (mapped) MapLines(draw, view, *map, *frame.world_from_ego);
  if (show_path_) for (std::size_t i = 1; i < path_.size(); ++i) {
    const auto& a = path_[i-1];
    const auto& b = path_[i];
    if (a.seconds < 0.f || !a.xy || !b.xy || !b.connected) continue;
    const Vec start((*a.xy)[0], (*a.xy)[1], .045), end((*b.xy)[0], (*b.xy)[1], .045);
    if ((end-start).head<2>().norm() < .035) continue;
    const Vec side = Vec(start.y()-end.y(), end.x()-start.x(), 0.).normalized() * .34;
    const std::array<Vec, 4> strip{start+side, start-side, end-side, end+side};
    if (const auto ribbon = ProjectFace(view, strip, IM_COL32(49, 197, 176, 68), 0))
      draw.AddConvexPolyFilled(ribbon->points.data(), ribbon->count, ribbon->color);
    view.Line(draw, start, end, Cyan, 2.5f);
  }
  if (road) RoadLabels(draw, view, *road);

  std::vector<Actor> actors;
  if (has_ego) actors.push_back({Vec(0., 0., .77), Vec(4.55, 1.86, 1.54), 0., Form::Car, IM_COL32(62, 202, 182, 255)});
  if (prediction) {
    for (const auto& object : prediction->objects)
      if (!object.surface_review) if (auto actor = ToActor(object.box, transform, &object)) actors.push_back(*actor);
  } else if (reference) {
    for (const auto& box : *reference)
      if (auto actor = ToActor(box, transform, nullptr)) actors.push_back(*actor);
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
  if (prediction && reference) for (const auto& box : *reference)
    if (const auto actor = ToActor(box, transform, nullptr)) Outline(draw, view, *actor, IM_COL32(221, 229, 239, 115), 1.f);
  if (comparison) for (const auto& object : comparison->objects)
    if (!object.surface_review) if (const auto actor = ToActor(object.box, transform, &object)) Outline(draw, view, *actor, Violet, 1.2f);
  if (hovered && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
    if (under_cursor && under_cursor->box) {
      if (under_cursor->prediction) selected = under_cursor->box->id;
      else selected_reference_ = under_cursor->box->id;
    } else {
      selected.clear();
      selected_reference_.clear();
    }
  }
  const auto active = std::find_if(actors.begin(), actors.end(), [&](const Actor& actor) {
    return actor.box && (actor.prediction ? actor.box->id == selected : actor.box->id == selected_reference_);
  });
  if (active != actors.end()) {
    Outline(draw, view, *active, Cyan, 1.6f);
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
  draw.PopClipRect();
}
}
