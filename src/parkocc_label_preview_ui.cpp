#include "parkocc_label_preview_ui.hpp"

#include "perception/workspace.hpp"
#include "scene.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <imgui.h>
#include <lidar_viewer/data_io.hpp>
#include <memory>

namespace perception::surround {
namespace {
namespace render = studio::render;
namespace fs = std::filesystem;

constexpr const char* classes[]{"All classes", "Car", "Wall", "Road", "Parking", "Person", "Unlabelled"};
constexpr std::array<render::Color, 7> colors{{{}, {.96f,.69f,.31f,1}, {.48f,.60f,.84f,1}, {.50f,.45f,.41f,1},
                                             {.52f,.73f,.46f,1}, {.97f,.96f,.63f,1}, {.28f,.34f,.40f,1}}};
constexpr render::Camera initial{{0.,0.,-1.},.80f,.68f,23.f,false};
render::Camera camera = initial;
render::Scene scene;
std::unique_ptr<render::Renderer> renderer;
FrameData cloud;
fs::path currentFolder, currentCloud;
bool voxels{};
int selected{}, filtered{-1};

void PrepareScene(const fs::path& file)
{
  if (currentCloud != file) {
    cloud = LoadFramePoints({file, InputFormat::Numpy});
    currentCloud = file;
    filtered = -1;
  }
  if (filtered == selected) return;
  scene.points.clear();
  scene.lines.clear();
  scene.points.reserve(cloud.points.size());
  for (const auto& point : cloud.points) {
    if (!(point.intensity >= 1.f && point.intensity <= 5.f) && point.intensity != 255.f) continue;
    const int index = point.intensity == 255.f ? 6 : static_cast<int>(point.intensity);
    if (selected && index != selected) continue;
    scene.points.push_back(render::V({point.x,point.y,point.z},colors[index]));
  }
  render::Line(scene, {0,0,0}, {1.2,0,0}, {.96f,.36f,.32f,1});
  render::Line(scene, {0,0,0}, {0,1.2,0}, {.35f,.88f,.64f,1});
  render::Line(scene, {0,0,0}, {0,0,1.2}, {.34f,.62f,.98f,1});
  ++scene.revision;
  filtered = selected;
}

void DrawViewport(ImVec2 area)
{
  if (area.x <= 0 || area.y <= 0) return;
  const auto origin = ImGui::GetCursorScreenPos();
  ImGui::InvisibleButton("##ParkOcc label scene",area,ImGuiButtonFlags_MouseButtonLeft |
                         ImGuiButtonFlags_MouseButtonRight | ImGuiButtonFlags_MouseButtonMiddle);
  ImGui::SetItemKeyOwner(ImGuiKey_MouseWheelY);
  const auto& input = ImGui::GetIO();
  if (ImGui::IsItemActive()) {
    const bool left = ImGui::IsMouseDragging(ImGuiMouseButton_Left,0.f);
    const bool pan = ImGui::IsMouseDragging(ImGuiMouseButton_Right,0.f) ||
                     ImGui::IsMouseDragging(ImGuiMouseButton_Middle,0.f) || (left && (camera.top || input.KeyShift));
    if (pan) {
      render::PanCamera(camera,input.MouseDelta.x,input.MouseDelta.y,area.y);
      ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeAll);
    } else if (left) {
      camera.yaw -= input.MouseDelta.x*.006f;
      camera.pitch = std::clamp(camera.pitch+input.MouseDelta.y*.006f,.08f,1.5f);
    }
  }
  if (ImGui::IsItemHovered() && input.MouseWheel != 0.f)
    camera.distance = std::clamp(camera.distance*std::pow(.9f,input.MouseWheel),1.5f,140.f);
  if (!ImGui::IsItemVisible()) return;
  if (!renderer) renderer = render::CreateOpenGLRenderer();
  const auto texture = renderer->Draw(scene,camera,int(area.x*input.DisplayFramebufferScale.x),
                                     int(area.y*input.DisplayFramebufferScale.y));
  ImGui::GetWindowDrawList()->AddImage(ImTextureID(texture.handle),origin,{origin.x+area.x,origin.y+area.y},{0,1},{1,0});
}
}

void DrawParkOccLabelPreview(const fs::path& folder)
{
  constexpr auto title = "ParkOcc 3D labels";
  SameLineIfFits("3D labels…");
  if (ImGui::Button("3D labels…")) ImGui::OpenPopup(title);
  const auto viewport = ImGui::GetMainViewport();
  ImGui::SetNextWindowPos(viewport->GetCenter(),ImGuiCond_Appearing,{.5f,.5f});
  ImGui::SetNextWindowSize({std::min(viewport->WorkSize.x-28,900.f),0},ImGuiCond_Appearing);
  if (!ImGui::BeginPopupModal(title,nullptr,ImGuiWindowFlags_AlwaysAutoResize)) return;
  if (currentFolder != folder) {
    currentFolder = folder;
    camera = initial;
    selected = 0;
  }
  if (ImGui::RadioButton("LiDAR returns",!voxels)) voxels = false;
  SameLineIfFits("Published voxels");
  if (ImGui::RadioButton("Published voxels",voxels)) voxels = true;
  SameLineIfFits("000000000000000");
  ImGui::SetNextItemWidth(126.f);
  ImGui::Combo("##Visible labels",&selected,classes,IM_ARRAYSIZE(classes));
  SameLineIfFits("Top view");
  ImGui::Checkbox("Top view",&camera.top);
  SameLineIfFits("Reset view");
  if (ImGui::SmallButton("Reset view")) camera = initial;
  try {
    PrepareScene(folder / (voxels ? "occupancy-voxels.npy" : "labelled-returns.npy"));
    DrawViewport({ImGui::GetContentRegionAvail().x,viewport->WorkSize.y*.58f});
    if (!selected) {
      for (int index = 1; index < (voxels ? 6 : 7); ++index) {
        if (index > 1) SameLineIfFits(classes[index]);
        const auto& color = colors[index];
        ImGui::TextColored({color.r,color.g,color.b,color.a},"%s",classes[index]);
      }
    }
    ImGui::TextDisabled("%zu %s  ·  20 × 20 m around the LiDAR", scene.points.size(), voxels ? "voxels" : "returns");
  } catch (const std::exception& problem) { ImGui::TextWrapped("%s",problem.what()); }
  if (ImGui::Button("Close")) ImGui::CloseCurrentPopup();
  ImGui::EndPopup();
}

void ReleaseParkOccLabelPreview()
{
  renderer.reset();
  scene = {};
  cloud = {};
  currentCloud.clear();
  currentFolder.clear();
  filtered = -1;
}
}
