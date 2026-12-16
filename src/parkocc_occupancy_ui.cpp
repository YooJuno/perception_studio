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
std::array<fs::path, 2> shown;
enum class View { Returns, Rays, Adjacent };
View view = View::Returns;
fs::path previousReport;

struct Legend {
  const char* name;
  ImU32 color;
};
constexpr std::array<Legend, 5> labels{{{"Car", IM_COL32(245,175,78,255)}, {"Wall", IM_COL32(123,153,215,255)},
  {"Person", IM_COL32(247,245,161,255)}, {"Road", IM_COL32(128,115,104,255)}, {"Parking", IM_COL32(132,186,118,255)}}};
constexpr std::array<Legend, 3> support{{{"With nearby return", IM_COL32(83,200,197,255)},
  {"Without nearby return", IM_COL32(244,155,139,255)}, {"Outside label", IM_COL32(123,123,123,255)}}};
constexpr std::array<Legend, 3> rays{{{"Return in voxel", IM_COL32(83,200,197,255)},
  {"Crossed before return", IM_COL32(248,169,87,255)}, {"Untraced", IM_COL32(70,84,101,255)}}};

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

void LoadPanel(int index, const fs::path& image)
{
  if (shown[index] == image) return;
  const auto src = industrial::ReadImage(image, cv::IMREAD_COLOR);
  if (src.empty() || src.rows != 200 || src.cols != 200)
    throw std::runtime_error("The ParkOcc preview is unavailable. Calculate the frame again.");
  cv::Mat rgba;
  cv::cvtColor(src, rgba, cv::COLOR_BGR2RGBA);
  if (!renderer) renderer = studio::render::CreateOpenGLRenderer();
  images[index] = renderer->UploadImage({rgba.datastart, rgba.dataend}, rgba.cols, rgba.rows, index);
  shown[index] = image;
}

void CoverageCell(std::size_t supported, std::size_t total)
{
  if (!total) ImGui::TextDisabled("—");
  else ImGui::Text("%zu  (%.1f%%)", supported, 100. * supported / total);
}

void DrawScoreTable(const Json& report, bool ray)
{
  if (!ImGui::BeginTable("Occupancy evidence", ray ? 5 : 4, ImGuiTableFlags_RowBg | ImGuiTableFlags_BordersInnerH))
    return;
  ImGui::TableSetupColumn("Class");
  ImGui::TableSetupColumn(ray ? "Labelled voxels" : "Labelled cells");
  ImGui::TableSetupColumn(ray ? "Return" : "Same cell");
  ImGui::TableSetupColumn(ray ? "Crossed" : "Within 20 cm");
  if (ray) ImGui::TableSetupColumn("Untraced");
  ImGui::TableHeadersRow();
  const auto row = [ray](const char* name, const Json& counts) {
    const auto total = counts.at("annotated").get<std::size_t>();
    ImGui::TableNextRow();
    ImGui::TableNextColumn(); ImGui::TextUnformatted(name);
    ImGui::TableNextColumn(); ImGui::Text("%zu", total);
    ImGui::TableNextColumn(); CoverageCell(counts.at(ray ? "hit" : "same_cell").get<std::size_t>(), total);
    ImGui::TableNextColumn(); CoverageCell(counts.at(ray ? "crossed" : "near").get<std::size_t>(), total);
    if (ray) {
      ImGui::TableNextColumn(); CoverageCell(counts.at("untraced").get<std::size_t>(), total);
    }
  };
  for (const auto& entry : report.at(ray ? "rays" : "classes"))
    row(entry.at("name").get_ref<const std::string&>().c_str(), entry);
  if (!ray) row("Any obstacle", report.at("totals"));
  ImGui::EndTable();
}

void DrawAccumulationTable(const Json& report)
{
  const auto& baseline = report.at("rays");
  const auto& combined = report.at("accumulation").at("rays");
  if (!ImGui::BeginTable("Return coverage over multiple scans", 5, ImGuiTableFlags_RowBg | ImGuiTableFlags_BordersInnerH))
    return;
  ImGui::TableSetupColumn("Class");
  ImGui::TableSetupColumn("Labelled voxels");
  ImGui::TableSetupColumn("One sweep");
  ImGui::TableSetupColumn("With adjacent sweeps");
  ImGui::TableSetupColumn("New returns");
  ImGui::TableHeadersRow();
  for (std::size_t index = 0; index < baseline.size(); ++index) {
    const auto& before = baseline.at(index);
    const auto& after = combined.at(index);
    const auto total = after.at("annotated").get<std::size_t>();
    const auto first = before.at("hit").get<std::size_t>();
    const auto many = after.at("hit").get<std::size_t>();
    ImGui::TableNextRow();
    ImGui::TableNextColumn(); ImGui::TextUnformatted(after.at("name").get_ref<const std::string&>().c_str());
    ImGui::TableNextColumn(); ImGui::Text("%zu", total);
    ImGui::TableNextColumn(); CoverageCell(first, total);
    ImGui::TableNextColumn(); CoverageCell(many, total);
    ImGui::TableNextColumn(); ImGui::Text("%+lld", static_cast<long long>(many) - static_cast<long long>(first));
  }
  ImGui::EndTable();
}
}

void DrawParkOccOccupancy(const Json& report, const fs::path& folder)
{
  const bool hasAccumulation = report.contains("accumulation");
  if (previousReport != folder) {
    previousReport = folder;
    if (hasAccumulation) view = View::Adjacent;
    else if (view == View::Adjacent) view = View::Rays;
  }
  if (report.contains("rays")) {
    if (ImGui::RadioButton("Return coverage", view == View::Returns)) view = View::Returns;
    SameLineIfFits("3D ray evidence");
    if (ImGui::RadioButton("3D ray evidence", view == View::Rays)) view = View::Rays;
    ImGui::SetItemTooltip("Traces each measured LiDAR ray from the sensor to its return. The table counts original 3D label voxels.");
    if (hasAccumulation) {
      SameLineIfFits("Compare sweeps");
      if (ImGui::RadioButton("Compare sweeps", view == View::Adjacent)) view = View::Adjacent;
    }
  } else view = View::Returns;
  const bool adjacent = view == View::Adjacent;
  const bool ray = view == View::Rays;
  LoadPanel(0, folder / (adjacent ? "rays.png" : "labels.png"));
  LoadPanel(1, folder / (adjacent ? "accumulated.png" : ray ? "rays.png" : "returns.png"));
  const float extent = std::min(ImGui::GetContentRegionAvail().x*.46f, ImGui::GetMainViewport()->WorkSize.y*.37f);
  if (extent > 0 && ImGui::BeginTable("Occupancy views", 2, ImGuiTableFlags_SizingStretchSame)) {
    ImGui::TableNextColumn();
    ImGui::TextUnformatted(adjacent ? "Reference sweep" : "Published labels");
    DrawPanel(0, extent);
    if (adjacent) DrawLegend(rays);
    else DrawLegend(labels);
    ImGui::TableNextColumn();
    if (adjacent) {
      const auto& frames = report.at("accumulation").at("frames");
      const auto first = frames.front().at("timestamp_ns").get<std::int64_t>();
      const auto last = frames.back().at("timestamp_ns").get<std::int64_t>();
      ImGui::Text("%zu registered sweeps  ·  %.2f s", frames.size(), (last-first)/1e9);
    } else ImGui::TextUnformatted(ray ? "Ray evidence by column" : "Single-sweep LiDAR coverage");
    DrawPanel(1, extent);
    if (ray) DrawLegend(rays);
    else if (!adjacent) DrawLegend(support);
    ImGui::EndTable();
  }
  const auto heights = report.at("obstacle_height_m").get<std::array<double, 2>>();
  ImGui::TextDisabled("Front up  ·  10 cm cells  ·  Obstacles %.2f–%.2f m above floor", heights[0], heights[1]);
  if (adjacent) DrawAccumulationTable(report);
  else DrawScoreTable(report, ray);
  if (ImGui::SmallButton("Copy report path")) ImGui::SetClipboardText((folder / "report.json").u8string().c_str());
}

void ReleaseParkOccOccupancy()
{
  images = {};
  shown = {};
  previousReport.clear();
  view = View::Returns;
  renderer.reset();
}
}
