#include "occtrack360_odometry_map_ui.hpp"

#include "label_scene_viewport.hpp"
#include "perception/workspace.hpp"
#include "scene.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <imgui.h>
#include <lidar_viewer/data_io.hpp>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

namespace perception {
namespace {
namespace fs = std::filesystem;
namespace render = studio::render;
fs::path loaded;
render::Scene scene;
render::Camera view, fit;
bool fitPending{};
std::unique_ptr<render::Renderer> renderer;

std::vector<studio::Vec3> ReadTrack(const fs::path& file)
{
  std::ifstream input(file);
  std::vector<studio::Vec3> points;
  double stamp{},qx{},qy{},qz{},qw{};
  studio::Vec3 point;
  while (input >> stamp >> point.x >> point.y >> point.z >> qx >> qy >> qz >> qw) {
    if (!(std::isfinite(point.x) && std::isfinite(point.y) && std::isfinite(point.z)))
      throw std::runtime_error("Invalid odometry trajectory point");
    points.push_back(point);
  }
  if (!input.eof() || points.size() < 2) throw std::runtime_error("The mapped trajectory is missing or incomplete");
  return points;
}

void LoadMap(const fs::path& map, const fs::path& track)
{
  const bool sameRun = !loaded.empty() && loaded.parent_path().parent_path() == map.parent_path().parent_path();
  const auto cloud = LoadFramePoints({map,InputFormat::Pcd});
  if (cloud.points.empty()) throw std::runtime_error("The registered LiDAR map is empty");
  const auto path = ReadTrack(track);
  // The trajectory and its PCD are exported in the same odometry frame.
  auto lower = path.front(), upper = path.front();
  std::vector<render::Vertex> vertices;
  vertices.reserve(cloud.points.size());
  const auto nominalHeight = path.front().z;
  for (const auto& point : cloud.points) {
    if (!(std::isfinite(point.x) && std::isfinite(point.y) && std::isfinite(point.z))) continue;
    const auto xyz = studio::Vec3{point.x,point.y,point.z};
    lower = {std::min(lower.x,xyz.x),std::min(lower.y,xyz.y),std::min(lower.z,xyz.z)};
    upper = {std::max(upper.x,xyz.x),std::max(upper.y,xyz.y),std::max(upper.z,xyz.z)};
    const float height = std::clamp(static_cast<float>((xyz.z-nominalHeight+2.)/8.),0.f,1.f);
    vertices.push_back(render::V(xyz,{.32f+.48f*height,.58f+.34f*height,.77f+.22f*height,1.f}));
  }
  if (vertices.empty()) throw std::runtime_error("No finite points in the registered LiDAR map");
  scene.points = std::move(vertices);
  scene.lines.clear();
  for (std::size_t index = 1; index < path.size(); ++index)
    render::Line(scene,path[index-1],path[index],{1.f,.75f,.26f,1.f});
  ++scene.revision;
  const auto center = render::Scale(render::Add(lower,upper),.5);
  fit = {center,1.15f,.77f,60.f,false};
  if (!sameRun) {
    view = fit;
    fitPending = true;
  }
  loaded = map;
}

void FitView(ImVec2 area)
{
  if (area.x <= 0 || area.y <= 0) return;
  const auto [forward,right,up] = render::CameraBasis(view);
  const auto dot = [](studio::Vec3 a, studio::Vec3 b) { return a.x*b.x+a.y*b.y+a.z*b.z; };
  const double halfHeight = view.top ? render::TopViewHalfHeightScale : std::tan(render::CameraHalfFov);
  const double halfWidth = halfHeight*area.x/area.y;
  double distance = 2.;
  for (const auto& vertex : scene.points) {
    const auto position = render::Sub({vertex.x,vertex.y,vertex.z},fit.target);
    const auto extent = std::max(std::abs(dot(position,right))/halfWidth,std::abs(dot(position,up))/halfHeight);
    const auto depth = dot(position,forward);
    if (view.top) distance = std::max({distance,extent,1.-depth});
    else distance = std::max(distance,extent-depth);
  }
  view.target = fit.target;
  view.distance = static_cast<float>(distance*1.12);
  fit.distance = view.distance;
  fitPending = false;
}
}

void DrawOccTrack360OdometryMap(const fs::path& map, const fs::path& track, float height)
{
  if (map != loaded) LoadMap(map,track);
  SameLineIfFits("Top view");
  if (ImGui::Checkbox("Top view",&view.top)) fitPending = true;
  SameLineIfFits("Fit map");
  if (ImGui::SmallButton("Fit map")) fitPending = true;
  if (!renderer) renderer = render::CreateOpenGLRenderer();
  const ImVec2 area{ImGui::GetContentRegionAvail().x,height};
  if (fitPending) FitView(area);
  DrawLabelSceneViewport(*renderer,scene,view,area,std::max(240.f,fit.distance*1.5f));
  ImGui::TextDisabled("%zu registered points",scene.points.size());
}

void ReleaseOccTrack360OdometryMap()
{
  renderer.reset();
  scene = {};
  loaded.clear();
}
}
