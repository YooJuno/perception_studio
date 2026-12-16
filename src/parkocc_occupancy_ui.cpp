#include "parkocc_occupancy_ui.hpp"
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
#include <stdexcept>

namespace perception::surround {
namespace {
namespace fs = std::filesystem;
using Json = nlohmann::json;
std::unique_ptr<studio::render::Renderer> renderer;
std::array<studio::render::Texture, 2> images;
fs::path shown;

struct Legend {
  const char* name;
  ImU32 color;
};
constexpr std::array<Legend, 5> labels{{{"Car", IM_COL32(245,175,78,255)}, {"Wall", IM_COL32(123,153,215,255)},
  {"Person", IM_COL32(247,245,161,255)}, {"Road", IM_COL32(128,115,104,255)}, {"Parking", IM_COL32(132,186,118,255)}}};
constexpr std::array<Legend, 3> support{{{"With nearby return", IM_COL32(83,200,197,255)},
  {"Without nearby return", IM_COL32(244,155,139,255)}, {"Outside label", IM_COL32(123,123,123,255)}}};

template <std::size_t Size>
void DrawLegend(const std::array<Legend, Size>& items)
{
  for (std::size_t index = 0; index < items.size(); ++index) {
    if (index) SameLineIfFits(items[index].name);
    ImGui::PushStyleColor(ImGuiCol_Text, items[index].color);
    ImGui::TextUnformatted(items[index].name);
    ImGui::PopStyleColor();
  }
}

void DrawPanel(int index, float extent)
{
  ImGui::Image(ImTextureID(images.at(index).handle), {extent, extent});
  const auto min = ImGui::GetItemRectMin();
  auto* draw = ImGui::GetWindowDrawList();
  const auto at = [=](float x, float y) { return ImVec2{min.x+(x+10)*extent/20, min.y+(y+10)*extent/20}; };
  constexpr auto outline = IM_COL32(214,222,234,230);
  draw->AddRect(at(-1.1f,-2.7f),at(1.1f,2.3f),outline,2.f);
  draw->AddTriangleFilled(at(0,-1.4f),at(-.4f,-.6f),at(.4f,-.6f),outline);
}

void CoverageCell(std::size_t supported, std::size_t total)
{
  if (!total) ImGui::TextDisabled("—");
  else ImGui::Text("%zu  (%.1f%%)", supported, 100. * supported / total);
}
}

void DrawParkOccOccupancy(const Json& report, const fs::path& folder)
{
  if (shown != folder) {
    if (!renderer) renderer = studio::render::CreateOpenGLRenderer();
    constexpr std::array<const char*, 2> names{"labels.png", "returns.png"};
    for (int index = 0; index < 2; ++index) {
      cv::Mat rgba;
      const auto src = industrial::ReadImage(folder / names[index], cv::IMREAD_COLOR);
      if (src.empty() || src.rows != 200 || src.cols != 200)
        throw std::runtime_error("The ParkOcc preview is unavailable. Calculate the frame again.");
      cv::cvtColor(src, rgba, cv::COLOR_BGR2RGBA);
      images[index] = renderer->UploadImage({rgba.datastart, rgba.dataend}, rgba.cols, rgba.rows, index);
    }
    shown = folder;
  }
  const float extent = std::min(ImGui::GetContentRegionAvail().x*.46f, ImGui::GetMainViewport()->WorkSize.y*.37f);
  if (extent > 0 && ImGui::BeginTable("Occupancy views", 2, ImGuiTableFlags_SizingStretchSame)) {
    ImGui::TableNextColumn();
    ImGui::TextUnformatted("Published labels");
    DrawPanel(0, extent);
    DrawLegend(labels);
    ImGui::TableNextColumn();
    ImGui::TextUnformatted("Single-sweep LiDAR coverage");
    DrawPanel(1, extent);
    DrawLegend(support);
    ImGui::EndTable();
  }
  const auto heights = report.at("obstacle_height_m").get<std::array<double, 2>>();
  ImGui::TextDisabled("Front up  ·  10 cm cells  ·  Obstacles %.2f–%.2f m above floor", heights[0], heights[1]);
  if (ImGui::BeginTable("Coverage by class", 4, ImGuiTableFlags_RowBg | ImGuiTableFlags_BordersInnerH)) {
    ImGui::TableSetupColumn("Class");
    ImGui::TableSetupColumn("Labelled cells");
    ImGui::TableSetupColumn("Same cell");
    ImGui::TableSetupColumn("Within 20 cm");
    ImGui::TableHeadersRow();
    const auto row = [](const char* name, const Json& counts) {
      const auto total = counts.at("annotated").get<std::size_t>();
      ImGui::TableNextRow();
      ImGui::TableNextColumn(); ImGui::TextUnformatted(name);
      ImGui::TableNextColumn(); ImGui::Text("%zu", total);
      ImGui::TableNextColumn(); CoverageCell(counts.at("same_cell").get<std::size_t>(), total);
      ImGui::TableNextColumn(); CoverageCell(counts.at("near").get<std::size_t>(), total);
    };
    for (const auto& entry : report.at("classes")) row(entry.at("name").get_ref<const std::string&>().c_str(), entry);
    row("Any obstacle", report.at("totals"));
    ImGui::EndTable();
  }
  if (ImGui::SmallButton("Copy report path")) ImGui::SetClipboardText((folder / "report.json").u8string().c_str());
}

void ReleaseParkOccOccupancy()
{
  images = {};
  shown.clear();
  renderer.reset();
}
}
