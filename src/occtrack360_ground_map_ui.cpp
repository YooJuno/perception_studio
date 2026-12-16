#include "occtrack360_ground_map_ui.hpp"

#include "fusion_report_job.hpp"
#include "industrial_image.hpp"
#include "perception/workspace.hpp"
#include "scene.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <imgui.h>
#include <lidar_viewer/file_dialog.hpp>
#include <memory>
#include <nlohmann/json.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <stdexcept>

namespace perception {
namespace {
namespace fs = std::filesystem;
using Json = nlohmann::json;
FusionReportJob job;
lidar_viewer::FileDialog picker;
std::unique_ptr<studio::render::Renderer> renderer;
studio::render::Texture image;
fs::path targetMap, shownMap, result, exported;
std::array<float,2> heights{{.2f,1.65f}}, displayedHeights{};
std::array<std::size_t,3> counts{};
std::string error;
bool buildOnOpen{};
float zoom=1.f;
ImVec2 pan{};

void Start(const fs::path& home)
{
  try {
    job.StartOccTrack360GroundMap(targetMap,home / "occtrack360/ground-map-runs",heights);
    exported.clear();
    error.clear();
  } catch (const std::exception& problem) { error = problem.what(); }
  buildOnOpen = false;
}

void Load(const fs::path& file)
{
  std::ifstream input(file);
  const auto report = Json::parse(input);
  if (report.at("type") != "OccTrack360GroundMap" || report.at("schema_version") != 1 ||
      !fs::equivalent(targetMap,fs::u8path(report.at("source_static_map").get<std::string>())))
    return;
  const auto src = industrial::ReadImage(file.parent_path() / "map.png",cv::IMREAD_GRAYSCALE);
  if (src.empty()) throw std::runtime_error("The 2D map image could not be opened");
  cv::Mat rgba;
  cv::cvtColor(src,rgba,cv::COLOR_GRAY2RGBA);
  if (!renderer) renderer = studio::render::CreateOpenGLRenderer();
  image = renderer->UploadImage({rgba.datastart,rgba.dataend},rgba.cols,rgba.rows);
  const auto& cells = report.at("cells");
  counts = {cells.at("free").get<std::size_t>(),cells.at("occupied").get<std::size_t>(),cells.at("unknown").get<std::size_t>()};
  displayedHeights = report.at("obstacle_height_m").get<std::array<float,2>>();
  zoom = 1.f;
  pan = {};
  result = file.parent_path();
  shownMap = targetMap;
}

fs::path Export(const fs::path& parent)
{
  fs::path folder;
  for (int number = 1; number <= 1000; ++number) {
    const auto name = number == 1 ? "OccTrack360 2D map" : "OccTrack360 2D map ("+std::to_string(number)+")";
    folder = parent / name;
    if (fs::create_directory(folder)) break;
    folder.clear();
  }
  if (folder.empty()) throw std::runtime_error("There are too many map exports in that folder");
  constexpr const char* files[]{"map.yaml","map.pgm","report.json"};
  try {
    for (const auto* name : files) fs::copy_file(result / name,folder / name);
  } catch (...) {
    std::error_code ignored;
    for (const auto* name : files) fs::remove(folder / name,ignored);
    fs::remove(folder,ignored);
    throw;
  }
  return folder;
}

void DrawImage(float height)
{
  const ImVec2 size{ImGui::GetContentRegionAvail().x,height};
  if (size.x <= 0 || size.y <= 0) return;
  ImGui::InvisibleButton("##OccTrack360 2D image",size,ImGuiButtonFlags_MouseButtonLeft | ImGuiButtonFlags_MouseButtonRight);
  ImGui::SetItemKeyOwner(ImGuiKey_MouseWheelY);
  const auto low = ImGui::GetItemRectMin(), high = ImGui::GetItemRectMax();
  const ImVec2 center{.5f*(low.x+high.x),.5f*(low.y+high.y)};
  const auto& io = ImGui::GetIO();
  if (ImGui::IsItemActive()) {
    pan.x += io.MouseDelta.x;
    pan.y += io.MouseDelta.y;
  }
  if (ImGui::IsItemHovered() && io.MouseWheel != 0.f) {
    const float next = std::clamp(zoom*std::pow(1.15f,io.MouseWheel),1.f,16.f);
    const float offset = 1.f-next/zoom;
    pan.x += offset*(io.MousePos.x-center.x-pan.x);
    pan.y += offset*(io.MousePos.y-center.y-pan.y);
    zoom = next;
  }
  const float scale = zoom*std::min(size.x/image.width,size.y/image.height);
  const ImVec2 from{center.x+pan.x-.5f*scale*image.width,center.y+pan.y-.5f*scale*image.height};
  const ImVec2 to{from.x+scale*image.width,from.y+scale*image.height};
  auto* draw = ImGui::GetWindowDrawList();
  draw->AddRectFilled(low,high,IM_COL32(20,25,32,255));
  draw->PushClipRect(low,high,true);
  draw->AddImage(ImTextureID(image.handle),from,to);
  draw->PopClipRect();
}
}

void DrawOccTrack360GroundMap(const fs::path& home, const fs::path& staticMap)
{
  try {
    if (const auto file = job.Poll()) Load(*file);
    if (const auto selection = picker.Poll()) {
      if (!selection->error.empty()) throw std::runtime_error(selection->error);
      if (!selection->path.empty()) exported = Export(selection->path);
    }
  } catch (const std::exception& problem) { error = problem.what(); }
  constexpr auto title = "OccTrack360 2D occupancy map";
  SameLineIfFits("2D map…");
  if (ImGui::Button("2D map…")) {
    if (targetMap != staticMap) {
      job.Cancel();
      targetMap = staticMap;
      buildOnOpen = targetMap != shownMap;
      exported.clear();
      error.clear();
    }
    ImGui::OpenPopup(title);
  }
  const auto viewport = ImGui::GetMainViewport();
  ImGui::SetNextWindowPos(viewport->GetCenter(),ImGuiCond_Always,{.5f,.5f});
  const float width = std::min(viewport->WorkSize.x-26,920.f);
  ImGui::SetNextWindowSizeConstraints({width,0.f},{width,viewport->WorkSize.y-26});
  if (!ImGui::BeginPopupModal(title,nullptr,ImGuiWindowFlags_AlwaysAutoResize)) return;
  if (buildOnOpen && !job.Active()) Start(home);
  ImGui::BeginDisabled(job.Active());
  ImGui::SetNextItemWidth(200.f);
  ImGui::DragFloatRange2("Obstacle height above road (m)",&heights[0],&heights[1],.02f,0.f,6.f,"%.2f",nullptr,ImGuiSliderFlags_AlwaysClamp);
  SameLineIfFits("Build map");
  if (ImGui::Button("Build map")) Start(home);
  ImGui::EndDisabled();
  if (job.Active()) ImGui::TextDisabled("Building the 2D map…");
  if (shownMap == targetMap && image.handle) {
    const bool heightChanged = heights != displayedHeights;
    DrawImage(viewport->WorkSize.y*.58f);
    ImGui::TextDisabled("White · %zu road   Black · %zu obstacle   Gray · %zu unknown",counts[0],counts[1],counts[2]);
    if (heightChanged && !job.Active())
      ImGui::TextDisabled("Preview uses %.2f–%.2f m. Build map to apply the new heights.",displayedHeights[0],displayedHeights[1]);
    ImGui::BeginDisabled(job.Active() || picker.Active() || heightChanged);
    if (ImGui::Button("Save map…")) {
      try { picker.OpenDirectory(result.parent_path()); }
      catch (const std::exception& problem) { error = problem.what(); }
    }
    ImGui::EndDisabled();
    if (zoom != 1.f || pan.x != 0.f || pan.y != 0.f) {
      SameLineIfFits("Reset view");
      if (ImGui::SmallButton("Reset view")) { pan={}; zoom=1.f; }
    }
    if (!exported.empty()) ImGui::TextWrapped("Saved to %s",exported.u8string().c_str());
  }
  if (!error.empty()) ImGui::TextWrapped("%s",error.c_str());
  if (ImGui::Button("Close")) {
    picker.Cancel();
    ImGui::CloseCurrentPopup();
  }
  ImGui::EndPopup();
}

void ReleaseOccTrack360GroundMap()
{
  job.Cancel();
  picker.Cancel();
  renderer.reset();
  image = {};
  shownMap.clear();
  targetMap.clear();
  result.clear();
}
}
