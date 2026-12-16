#include "occtrack360_sensor_ui.hpp"

#include "fusion_report_job.hpp"
#include "industrial_image.hpp"
#include "perception/workspace.hpp"
#include "scene.hpp"

#include <algorithm>
#include <fstream>
#include <imgui.h>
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
Json report;
fs::path resultFolder, shown;
std::string error;
int camera{}, requested{};
bool overlay = true;
std::unique_ptr<studio::render::Renderer> renderer;
studio::render::Texture image;

const char* CameraTitle(const std::string& name)
{
  if (name == "front") return "Front";
  if (name == "left") return "Left fisheye";
  if (name == "right") return "Right fisheye";
  throw std::runtime_error("Unknown OccTrack360 camera");
}

void Start(const fs::path& home)
{
  try {
    job.StartOccTrack360Sensors(home, requested);
    error.clear();
  } catch (const std::exception& problem) { error = problem.what(); }
}

void DrawImage(const fs::path& path, float viewportHeight)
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
  const auto available = ImGui::GetContentRegionAvail().x;
  const float scale = std::min(available/image.width,viewportHeight*.63f/image.height);
  if (scale > 0) {
    ImGui::SetCursorPosX(ImGui::GetCursorPosX()+(available-image.width*scale)*.5f);
    ImGui::Image(ImTextureID(image.handle),{scale*image.width,scale*image.height});
  }
}
}

void PollOccTrack360Sensors()
{
  try {
    if (const auto file = job.Poll()) {
      std::ifstream input(*file);
      auto parsed = Json::parse(input);
      if (parsed.at("type") != "OccTrack360Sensors" || parsed.at("schema_version") != 2 ||
          !parsed.at("views").is_array() || parsed.at("views").empty())
        throw std::runtime_error("Invalid OccTrack360 sensor report");
      report = std::move(parsed);
      resultFolder = file->parent_path();
      camera = 0;
      error.clear();
    }
  } catch (const std::exception& problem) { error = problem.what(); }
}

void DrawOccTrack360Sensors(const fs::path& home, int frame)
{
  constexpr auto title = "OccTrack360 camera and LiDAR";
  if (ImGui::Button("Camera + LiDAR…")) {
    requested = frame;
    ImGui::OpenPopup(title);
    if (!job.Active() && (report.is_null() || report.at("source_frame") != requested)) Start(home);
  }
  const auto viewport = ImGui::GetMainViewport();
  ImGui::SetNextWindowPos(viewport->GetCenter(),ImGuiCond_Always,{.5f,.5f});
  const auto width = std::min(viewport->WorkSize.x-26,940.f);
  ImGui::SetNextWindowSizeConstraints({width,0},{width,viewport->WorkSize.y-26});
  if (!ImGui::BeginPopupModal(title,nullptr,ImGuiWindowFlags_AlwaysAutoResize)) return;
  ImGui::Text("Drive 06 · Scan %06d",requested);
  const bool matched = !report.is_null() && report.at("source_frame") == requested;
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
        if (ImGui::RadioButton(CameraTitle(name),camera == int(index))) camera = int(index);
      }
      const bool hasLidar = report.at("lidar_points").get<int>() > 0;
      SameLineIfFits("LiDAR returns");
      ImGui::BeginDisabled(!hasLidar);
      ImGui::Checkbox("LiDAR returns",&overlay);
      ImGui::EndDisabled();
      const auto& selected = views.at(camera);
      const auto name = selected.at("name").get<std::string>();
      DrawImage(resultFolder / (name + (hasLidar && overlay ? "-overlay.jpg" : "-image.jpg")),viewport->WorkSize.y);
      if (hasLidar && overlay)
        ImGui::TextDisabled("%d projected returns  ·  Up to %.0f m from the camera",
                            selected.at("projected").get<int>(),report.at("range_m").get<double>());
      else if (!hasLidar) ImGui::TextDisabled("Camera image available for this scan");
    } catch (const std::exception& problem) { ImGui::TextWrapped("%s",problem.what()); }
  }
  if (!error.empty()) ImGui::TextWrapped("%s",error.c_str());
  if (ImGui::Button("Close")) ImGui::CloseCurrentPopup();
  ImGui::EndPopup();
}

void ReleaseOccTrack360Sensors()
{
  job.Cancel();
  image = {};
  shown.clear();
  renderer.reset();
}
}
