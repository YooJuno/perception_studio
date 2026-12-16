#include "occtrack360_ground_map_ui.hpp"

#include "fusion_report_job.hpp"
#include "image_viewport.hpp"
#include "industrial_image.hpp"
#include "perception/workspace.hpp"
#include "scene.hpp"

#include <algorithm>
#include <array>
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
ImageViewport mapView;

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
  mapView.Reset();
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
    mapView.Draw(image,{ImGui::GetContentRegionAvail().x,viewport->WorkSize.y*.58f});
    ImGui::TextDisabled("White · %zu road   Black · %zu obstacle   Gray · %zu unknown",counts[0],counts[1],counts[2]);
    if (heightChanged && !job.Active())
      ImGui::TextDisabled("Preview uses %.2f–%.2f m. Build map to apply the new heights.",displayedHeights[0],displayedHeights[1]);
    ImGui::BeginDisabled(job.Active() || picker.Active() || heightChanged);
    if (ImGui::Button("Save map…")) {
      try { picker.OpenDirectory(result.parent_path()); }
      catch (const std::exception& problem) { error = problem.what(); }
    }
    ImGui::EndDisabled();
    if (mapView.IsZoomed()) {
      SameLineIfFits("Reset view");
      if (ImGui::SmallButton("Reset view")) mapView.Reset();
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
