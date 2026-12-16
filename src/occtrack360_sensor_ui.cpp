#include "occtrack360_sensor_ui.hpp"

#include "fusion_report_job.hpp"
#include "image_viewport.hpp"
#include "occtrack360_ego_path_view.hpp"
#include "occtrack360_image_export_ui.hpp"
#include "industrial_image.hpp"
#include "perception/workspace.hpp"
#include "scene.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <imgui.h>
#include <memory>
#include <nlohmann/json.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <optional>
#include <stdexcept>

namespace perception {
namespace {
namespace fs = std::filesystem;
using Json = nlohmann::json;
FusionReportJob job;
Json report;
fs::path resultFolder, shown;
std::string error;
int camera{}, requested{}, requestedDrive{};
std::uint32_t requestedTrack{};
enum class Layer { Image, Lidar, Track, TrackReturns, ProjectedLabels };
Layer layer = Layer::Lidar;
std::optional<Layer> preferredLayer;
std::string preferredCamera;
bool pairsOnly{}, pendingLoad{}, showEgoPath{};
std::unique_ptr<studio::render::Renderer> renderer;
studio::render::Texture image;
ImageViewport cameraView;

const char* CameraTitle(const std::string& name)
{
  if (name == "front") return "Front";
  if (name == "left") return "Left fisheye";
  if (name == "right") return "Right fisheye";
  throw std::runtime_error("Unknown OccTrack360 camera");
}

void Start(const fs::path& home)
{
  pendingLoad = false;
  try {
    job.StartOccTrack360Sensors(home,requestedDrive,requested,requestedTrack);
    error.clear();
  } catch (const std::exception& problem) { error = problem.what(); }
}

bool MatchedReport()
{
  return !report.is_null() && report.at("drive") == requestedDrive &&
         report.at("source_frame") == requested && report.at("track_id") == requestedTrack;
}

bool HasProjectedLabels(const Json& view)
{
  const auto pixels = view.find("projected_label_pixels");
  return pixels != view.end() && pixels->is_number_integer();
}

struct CameraNeighbours {
  const OccTrack360CameraFrame* before{};
  const OccTrack360CameraFrame* after{};
  const OccTrack360CameraFrame* nearest{};
};

CameraNeighbours Neighbours(const std::vector<OccTrack360CameraFrame>& frames, int ordinal)
{
  CameraNeighbours result;
  for (const auto& frame : frames) {
    if (pairsOnly && !frame.lidar) continue;
    if (frame.ordinal < ordinal) result.before = &frame;
    if (frame.ordinal > ordinal && !result.after) result.after = &frame;
    if (!result.nearest || std::abs(frame.ordinal-ordinal) < std::abs(result.nearest->ordinal-ordinal))
      result.nearest = &frame;
  }
  return result;
}

void SelectFrame(const OccTrack360CameraFrame& selected, int drive, std::uint32_t track, int& ordinal, bool keepView=true)
{
  if (keepView && MatchedReport()) {
    if (preferredCamera.empty()) preferredCamera = report.at("views").at(camera).at("name").get<std::string>();
    if (!preferredLayer && layer != Layer::Image) preferredLayer = layer;
  }
  ordinal = selected.ordinal;
  requested = selected.scan;
  requestedDrive = drive;
  requestedTrack = track;
  pendingLoad = !MatchedReport();
  error.clear();
}

void DrawImage(const fs::path& path, float width, float viewportHeight,
               const std::optional<std::array<float,4>>& focus)
{
  if (shown != path) {
    const auto src = industrial::ReadImage(path, cv::IMREAD_COLOR);
    if (src.empty()) throw std::runtime_error("Cannot open the OccTrack360 camera image");
    cv::Mat rgba;
    cv::cvtColor(src,rgba,cv::COLOR_BGR2RGBA);
    if (!renderer) renderer = studio::render::CreateOpenGLRenderer();
    image = renderer->UploadImage({rgba.datastart,rgba.dataend},rgba.cols,rgba.rows);
    shown = path;
  }
  const float height = std::min(viewportHeight*.63f,width*image.height/image.width);
  if (focus) cameraView.Focus(image,{width,height},*focus);
  cameraView.Draw(image,{width,height});
  ImGui::SetItemTooltip("Scroll to zoom, drag to pan, and double-click to reset.");
}
}

void PollOccTrack360Sensors()
{
  PollOccTrack360ImageExport();
  try {
    if (const auto file = job.Poll()) {
      std::ifstream input(*file);
      auto parsed = Json::parse(input);
      if (parsed.at("type") != "OccTrack360Sensors" || parsed.at("schema_version") != 2 ||
          !parsed.at("views").is_array() || parsed.at("views").empty())
        throw std::runtime_error("Invalid OccTrack360 sensor report");
      if (parsed.at("drive") != requestedDrive || parsed.at("source_frame") != requested ||
          parsed.at("track_id") != requestedTrack) return;
      report = std::move(parsed);
      resultFolder = file->parent_path();
      camera = 0;
      cameraView.Reset();
      int mostLabels = 0;
      int mostReturns = 0;
      int returnedCamera = 0;
      const auto& views = report.at("views");
      for (std::size_t index = 0; index < views.size(); ++index) {
        const int count = views[index].at("selected_label_pixels").get<int>();
        if (count > mostLabels) {
          mostLabels = count;
          camera = static_cast<int>(index);
        }
        const int returns = views[index].at("selected_return_pixels").get<int>();
        if (returns > mostReturns) {
          mostReturns = returns;
          returnedCamera = static_cast<int>(index);
        }
      }
      layer = Layer::Image;
      if (report.at("lidar_points").get<int>() > 0) layer = Layer::Lidar;
      if (mostLabels > 0) layer = Layer::Track;
      if (mostReturns > 0) {
        layer = Layer::TrackReturns;
        camera = returnedCamera;
      }
      for (std::size_t index = 0; index < views.size(); ++index) {
        if (views[index].at("name") == preferredCamera) camera = static_cast<int>(index);
      }
      const bool hasLidar = report.at("lidar_points").get<int>() > 0;
      if (preferredLayer) {
        const bool available = *preferredLayer == Layer::Image ||
                               (*preferredLayer == Layer::Lidar && hasLidar) ||
                               (*preferredLayer == Layer::Track && requestedTrack != 0) ||
                               (*preferredLayer == Layer::TrackReturns && hasLidar && requestedTrack != 0) ||
                               (*preferredLayer == Layer::ProjectedLabels && HasProjectedLabels(views.at(camera)));
        if (available) layer = *preferredLayer;
      }
      error.clear();
    }
  } catch (const std::exception& problem) { error = problem.what(); }
}

void DrawOccTrack360Sensors(const fs::path& home, int drive, int& frame,
                            const std::vector<OccTrack360CameraFrame>& frames, std::uint32_t track)
{
  constexpr auto title = "OccTrack360 camera and LiDAR";
  const bool hasPairs = std::any_of(frames.begin(),frames.end(),[](const auto& item) { return item.lidar; });
  if (!hasPairs) pairsOnly = false;
  const auto neighbours = Neighbours(frames,frame);
  if (ImGui::Button("Camera + LiDAR…") && neighbours.nearest) {
    preferredLayer.reset();
    preferredCamera.clear();
    SelectFrame(*neighbours.nearest,drive,track,frame,false);
    ImGui::OpenPopup(title);
  }
  const auto viewport = ImGui::GetMainViewport();
  ImGui::SetNextWindowPos(viewport->GetCenter(),ImGuiCond_Always,{.5f,.5f});
  const auto width = std::min(viewport->WorkSize.x-26,940.f);
  ImGui::SetNextWindowSizeConstraints({width,0},{width,viewport->WorkSize.y-26});
  if (!ImGui::BeginPopupModal(title,nullptr,ImGuiWindowFlags_AlwaysAutoResize)) return;
  if (pendingLoad && !job.Active()) Start(home);
  ImGui::BeginDisabled(job.Active());
  ImGui::BeginDisabled(!neighbours.before);
  if (ImGui::SmallButton("Previous") && neighbours.before) SelectFrame(*neighbours.before,drive,track,frame);
  ImGui::EndDisabled();
  ImGui::SameLine();
  ImGui::BeginDisabled(!neighbours.after);
  if (ImGui::SmallButton("Next") && neighbours.after) SelectFrame(*neighbours.after,drive,track,frame);
  ImGui::EndDisabled();
  SameLineIfFits("LiDAR pairs only");
  ImGui::BeginDisabled(!hasPairs);
  if (ImGui::Checkbox("LiDAR pairs only",&pairsOnly)) {
    const auto paired = Neighbours(frames,frame);
    if (paired.nearest) SelectFrame(*paired.nearest,drive,track,frame);
    else pairsOnly = false;
  }
  ImGui::EndDisabled();
  ImGui::EndDisabled();
  if (pendingLoad && !job.Active()) Start(home);
  ImGui::Text("Drive %02d · Scan %06d",requestedDrive,requested);
  const bool matched = MatchedReport();
  if (matched) {
    SameLineIfFits("Camera capture 0000000000");
    ImGui::TextDisabled("Camera capture %010d", report.at("capture_frame").get<int>());
  }
  if (job.Active()) {
    ImGui::TextUnformatted("Loading the recorded camera and LiDAR…");
    SameLineIfFits("Cancel");
    if (ImGui::Button("Cancel")) job.Cancel();
  } else if (!matched && ImGui::Button("Load sensor frame")) Start(home);
  if (matched) {
    try {
      const auto& views = report.at("views");
      for (std::size_t index = 0; index < views.size(); ++index) {
        const auto name = views[index].at("name").get<std::string>();
        if (index) SameLineIfFits(CameraTitle(name));
        if (ImGui::RadioButton(CameraTitle(name),camera == int(index)) && camera != int(index)) {
          camera = int(index);
          preferredCamera = name;
          cameraView.Reset();
        }
      }
      const bool hasLidar = report.at("lidar_points").get<int>() > 0;
      const bool hasTrack = requestedTrack != 0;
      const auto& selected = views.at(camera);
      const bool hasProjection = HasProjectedLabels(selected);
      if (layer == Layer::ProjectedLabels && !hasProjection) layer = Layer::Image;
      SameLineIfFits("0000000000000000000");
      ImGui::SetNextItemWidth(178.f);
      constexpr const char* modes[]{"Original image","LiDAR returns","Selected track label","Track LiDAR returns","Projected labels"};
      if (ImGui::BeginCombo("##OccTrack360 camera layer",modes[static_cast<int>(layer)])) {
        const std::array<bool,5> available{true,hasLidar,hasTrack,hasTrack && hasLidar,hasProjection};
        for (int index = 0; index < static_cast<int>(available.size()); ++index) {
          const auto next = static_cast<Layer>(index);
          if (available[index] && ImGui::Selectable(modes[index],layer == next)) {
            layer = next;
            preferredLayer = next;
          }
        }
        ImGui::EndCombo();
      }
      const auto name = selected.at("name").get<std::string>();
      std::optional<std::array<float,4>> focus;
      const auto bounds = selected.find(layer == Layer::TrackReturns ? "selected_return_bounds" : "selected_label_bounds");
      if ((layer == Layer::Track || layer == Layer::TrackReturns) && bounds != selected.end() && bounds->is_array()) {
        SameLineIfFits("Focus track");
        if (ImGui::SmallButton("Focus track")) focus = bounds->get<std::array<float,4>>();
      }
      constexpr const char* suffixes[]{"-image.jpg","-overlay.jpg","-track.jpg","-track-returns.jpg","-projected-labels.jpg"};
      const auto motion = report.find("ego_path");
      const bool hasMotion = motion != report.end() && motion->contains("samples");
      const float panelWidth = ImGui::GetContentRegionAvail().x;
      const float pathWidth = std::min(panelWidth,270.f);
      const bool sideBySide = showEgoPath && hasMotion && panelWidth >= 650.f;
      const float imageWidth = sideBySide ? panelWidth-pathWidth-ImGui::GetStyle().ItemSpacing.x : panelWidth;
      const auto drawPath = [&] {
        const float height = std::clamp(viewport->WorkSize.y*.29f,140.f,250.f);
        DrawOccTrack360EgoPath(*motion,pathWidth,height);
      };
      const auto drawCamera = [&] {
        DrawImage(resultFolder / (name + suffixes[static_cast<int>(layer)]),imageWidth,viewport->WorkSize.y,focus);
      };
      if (sideBySide) {
        ImGui::BeginGroup();
        drawCamera();
        ImGui::EndGroup();
        ImGui::SameLine();
        ImGui::BeginGroup();
        drawPath();
        ImGui::EndGroup();
      } else drawCamera();
      if (layer == Layer::Lidar)
        ImGui::TextDisabled("%d projected returns  ·  Up to %.0f m from the camera",
                            selected.at("projected").get<int>(),report.at("range_m").get<double>());
      else if (layer == Layer::Track)
        ImGui::TextDisabled("Track #%u  ·  %d projected label cells",requestedTrack,selected.at("selected_label_pixels").get<int>());
      else if (layer == Layer::TrackReturns)
        ImGui::TextDisabled("Track #%u  ·  %d projected returns inside its label",requestedTrack,selected.at("selected_return_pixels").get<int>());
      else if (layer == Layer::ProjectedLabels)
        ImGui::TextDisabled("%d pixels labelled from the published voxel volume",selected.at("projected_label_pixels").get<int>());
      else if (!hasLidar) ImGui::TextDisabled("Camera image available for this scan");
      if (cameraView.IsZoomed()) {
        SameLineIfFits("Reset view");
        if (ImGui::SmallButton("Reset view")) cameraView.Reset();
      }
      DrawOccTrack360ImageExport(home,requestedDrive,requested);
      if (hasMotion) {
        const char* label = showEgoPath ? "Hide ego path" : "Recorded ego path…";
        SameLineIfFits(label);
        if (ImGui::SmallButton(label)) showEgoPath = !showEgoPath;
      }
      if (showEgoPath && hasMotion && panelWidth < 650.f) drawPath();
      if (showEgoPath && !hasMotion)
        ImGui::TextDisabled("Recorded ego path unavailable for this scan");
    } catch (const std::exception& problem) { ImGui::TextWrapped("%s",problem.what()); }
  }
  if (!error.empty()) ImGui::TextWrapped("%s",error.c_str());
  if (ImGui::Button("Close")) {
    pendingLoad = false;
    ImGui::CloseCurrentPopup();
  }
  ImGui::EndPopup();
}

void ReleaseOccTrack360Sensors()
{
  job.Cancel();
  ReleaseOccTrack360ImageExport();
  pendingLoad = false;
  showEgoPath = false;
  image = {};
  shown.clear();
  renderer.reset();
}
}
