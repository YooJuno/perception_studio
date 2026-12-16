#include "parking_avm_grid_ui.hpp"
#include "parking_avm_grid.hpp"
#include "perception/workspace.hpp"

#include <algorithm>
#include <cmath>
#include <imgui.h>
#include <lidar_viewer/file_dialog.hpp>
#include <nlohmann/json.hpp>
#include <optional>

namespace perception::surround {
namespace {
namespace fs = std::filesystem;
using Json = nlohmann::json;

struct GridImage {
  AvmGrid grid;
  std::vector<std::uint8_t> pixels;
  int minMm{}, maxMm{}, floor{}, obstacles{};
  void Update(int lo, int hi)
  {
    if (!pixels.empty() && lo == minMm && hi == maxMm) return;
    pixels = grid.Classify(lo,hi);
    floor = int(std::count(pixels.begin(),pixels.end(),kMapFloor));
    obstacles = int(std::count(pixels.begin(),pixels.end(),kMapObstacle));
    minMm = lo;
    maxMm = hi;
  }
};

struct Export {
  AvmGrid geometry;
  std::vector<std::uint8_t> pixels;
  int frame, minMm, maxMm;
  std::string digest;
};

lidar_viewer::FileDialog picker;
std::optional<Export> pending;
fs::path exported;
std::string error;

void DrawMap(const GridImage& data, float width, float height)
{
  const auto& grid = data.grid;
  const float scale = std::min(width/grid.width,height/grid.height);
  const auto size = ImVec2{scale*grid.width,scale*grid.height};
  ImGui::SetCursorPosX(ImGui::GetCursorPosX()+(width-size.x)*.5f);
  const auto start = ImGui::GetCursorScreenPos();
  ImGui::Dummy(size);
  auto* draw = ImGui::GetWindowDrawList();
  draw->AddRectFilled(start,{start.x+size.x,start.y+size.y},IM_COL32(205,205,205,255));
  for (int row = 0; row < grid.height; ++row) {
    const auto pixels = data.pixels.begin()+row*grid.width;
    int col = 0;
    while (col < grid.width) {
      const auto value = pixels[col];
      const int end = int(std::find_if(pixels+col+1,pixels+grid.width,
                                     [&](std::uint8_t v) { return v != value; })-pixels);
      if (value != kMapUnknown) {
        draw->AddRectFilled({start.x+col*scale,start.y+row*scale},
                            {start.x+end*scale,start.y+(row+1)*scale},IM_COL32(value,value,value,255));
      }
      col = end;
    }
  }
  const ImVec2 middle{start.x+size.x*.5f,start.y+size.y*.5f};
  const float meter = scale/float(grid.metersPerCell);
  draw->AddRect({middle.x-1.1f*meter,middle.y-2.7f*meter},
                {middle.x+1.1f*meter,middle.y+2.3f*meter},IM_COL32(22,80,137,240),0,0,1.5f);
  draw->AddTriangleFilled({middle.x,middle.y-1.4f*meter},{middle.x-.4f*meter,middle.y-.6f*meter},
                         {middle.x+.4f*meter,middle.y-.6f*meter},IM_COL32(22,80,137,240));
}
}

void PollAvmGridExport()
{
  try {
    if (auto selection = picker.Poll()) {
      error = selection->error;
      if (!selection->path.empty() && pending) {
        exported = ExportAvmGrid(selection->path,pending->geometry,pending->pixels,pending->frame,
                                 pending->minMm,pending->maxMm,pending->digest);
      }
      pending.reset();
    }
  } catch (const std::exception& problem) {
    error = problem.what();
    pending.reset();
  }
}

void CancelAvmGridExport()
{
  picker.Cancel();
  pending.reset();
}

void DrawAvmGrid(const Json& report, const fs::path& folder, AvmPhoto photo)
{
  static GridImage image;
  static fs::path previous;
  static float lower = .20f, upper = 1.65f;
  if (previous != folder) {
    image = {ReadAvmGrid(folder / "lidar-grid.json"),{},0,0,0,0};
    previous = folder;
  }
  ImGui::SetNextItemWidth(std::min(230.f,ImGui::GetContentRegionAvail().x*.56f));
  ImGui::DragFloatRange2("Obstacle height (m)",&lower,&upper,.01f,0.f,4.f,"Min %.2f","Max %.2f",
                         ImGuiSliderFlags_AlwaysClamp);
  const int minMm = int(std::lround(lower*1000)), maxMm = int(std::lround(upper*1000));
  image.Update(minMm,maxMm);
  SameLineIfFits("Export map…");
  ImGui::BeginDisabled(picker.Active());
  if (ImGui::Button("Export map…")) {
    error.clear();
    exported.clear();
    pending = Export{{image.grid.width,image.grid.height,image.grid.metersPerCell,{}},image.pixels,
                     report.at("geometry").at("recorded_frame").get<int>(),minMm,maxMm,
                     report.at("frame_source_sha256").get<std::string>()};
    try { picker.OpenDirectory(folder); }
    catch (const std::exception& problem) { pending.reset(); error = problem.what(); }
  }
  ImGui::EndDisabled();
  if (picker.Active()) {
    SameLineIfFits("Choose destination");
    ImGui::TextDisabled("Choose destination");
  } else if (!exported.empty()) {
    SameLineIfFits("Copy exported folder");
    if (ImGui::Button("Copy exported folder")) ImGui::SetClipboardText(exported.u8string().c_str());
  }
  if (!error.empty()) ImGui::TextWrapped("%s",error.c_str());
  ImGui::TextWrapped("White · %d floor cells   Black · %d obstacle cells   Gray · %zu unknown",
                     image.floor,image.obstacles,image.pixels.size()-image.floor-image.obstacles);
  const auto top = ImGui::GetCursorPos(), area = ImGui::GetContentRegionAvail();
  if (area.x < 80 || area.y < 55) return;
  const bool wide = area.x >= 760;
  const float width = wide ? (area.x-12.f)*.5f : area.x;
  const float height = area.y-ImGui::GetTextLineHeightWithSpacing()-4.f;
  ImGui::Text("LiDAR · %.0f cm/cell",100*image.grid.metersPerCell);
  DrawMap(image,width,height);
  if (wide) {
    ImGui::SetCursorPos({top.x+width+12.f,top.y});
    ImGui::TextUnformatted("Camera top view");
    ImGui::SetCursorPosX(top.x+width+12.f);
    photo(folder / "surround.png",0,width,height);
  }
}
}
