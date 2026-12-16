#include "parking_registered_map_ui.hpp"
#include "industrial_image.hpp"
#include "perception/workspace.hpp"
#include "scene.hpp"

#include <algorithm>
#include <array>
#include <imgui.h>
#include <memory>
#include <nlohmann/json.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <optional>
#include <stdexcept>

namespace perception::surround {
namespace {
namespace fs = std::filesystem;
using Json = nlohmann::json;
std::unique_ptr<studio::render::Renderer> renderer;
studio::render::Texture texture;
fs::path imageFolder;
}

void DrawRegisteredParkOccMap(const Json& report, const fs::path& folder)
{
  if (imageFolder != folder) {
    auto image = industrial::ReadImage(folder / "map.png",cv::IMREAD_COLOR);
    if (image.empty()) throw std::runtime_error("Registered map preview unavailable");
    cv::Mat rgba;
    cv::cvtColor(image,rgba,cv::COLOR_BGR2RGBA);
    if (!renderer) renderer = studio::render::CreateOpenGLRenderer();
    texture = renderer->UploadImage({rgba.datastart,rgba.dataend},rgba.cols,rgba.rows);
    imageFolder = folder;
  }
  const auto& frames = report.at("frames");
  const auto used = std::count_if(frames.begin(),frames.end(),[](const Json& frame) {
    return frame.value("points",0) > 0;
  });
  ImGui::TextWrapped("%zu/%zu frames   ·   Elevation %+.2f m +/- %.2f m   ·   %.0f cm/cell",
                     std::size_t(used),frames.size(),report.at("center_relative_m").get<double>(),
                     report.at("half_width_m").get<double>(),100*report.at("resolution_m").get<double>());
  const auto& cells = report.at("cells");
  ImGui::TextWrapped("White · %d floor   Black · %d obstacle   Gray · %d unknown",
                     cells.at("floor").get<int>(),cells.at("obstacle").get<int>(),cells.at("unknown").get<int>());
  if (ImGui::Button("Copy map folder")) ImGui::SetClipboardText(folder.u8string().c_str());
  static bool trace = true;
  SameLineIfFits("Recorded path");
  ImGui::Checkbox("Recorded path",&trace);
  const float available = ImGui::GetContentRegionAvail().x;
  const float height = ImGui::GetMainViewport()->WorkSize.y*.54f;
  const float scale = std::min(available/texture.width,height/texture.height);
  if (scale <= 0) return;
  const auto extent = ImVec2{texture.width*scale,texture.height*scale};
  ImGui::SetCursorPosX(ImGui::GetCursorPosX()+(available-extent.x)*.5f);
  ImGui::Image(ImTextureID(texture.handle),extent);
  if (!trace) return;
  const auto min = ImGui::GetItemRectMin(), max = ImGui::GetItemRectMax();
  auto* draw = ImGui::GetWindowDrawList();
  draw->PushClipRect(min,max,true);
  std::optional<ImVec2> previous;
  for (const auto& row : frames) {
    if (!row.contains("trajectory_px")) {
      previous.reset();
      continue;
    }
    const auto p = row.at("trajectory_px").get<std::array<float,2>>();
    const ImVec2 now{min.x+p[0]*scale,min.y+p[1]*scale};
    if (previous) draw->AddLine(*previous,now,IM_COL32(14,111,205,245),2.5f);
    draw->AddCircleFilled(now,2.5f,IM_COL32(14,111,205,245),12);
    previous = now;
  }
  draw->PopClipRect();
}

void ReleaseRegisteredParkOccMap()
{
  texture = {};
  imageFolder.clear();
  renderer.reset();
}
}
