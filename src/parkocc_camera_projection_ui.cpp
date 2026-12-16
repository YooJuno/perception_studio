#include "parkocc_camera_projection_ui.hpp"
#include "industrial_image.hpp"
#include "perception/workspace.hpp"
#include "scene.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <imgui.h>
#include <lidar_viewer/file_dialog.hpp>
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
studio::render::Texture image;
fs::path shown;
lidar_viewer::FileDialog exportPicker;
fs::path exportSource, exported;
std::string exportError;
int camera{}, layer{1};
constexpr const char* names[]{"Front", "Rear", "Left", "Right"};
constexpr const char* modes[]{"Original image", "LiDAR returns", "Published masks", "Cross-camera differences", "Occlusion check"};
constexpr const char* files[]{"rgb", "depth", "masks", "differences", "occlusion"};

fs::path ExportPointBundle(const fs::path& source, const fs::path& destination)
{
  const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
  const auto folder = destination / fs::u8path(source.stem().u8string() + "-" + std::to_string(stamp));
  if (!fs::create_directory(folder)) throw std::runtime_error("Cannot create a new point-label export folder");
  try {
    const auto file = folder / source.filename();
    fs::copy_file(source, file);
    return file;
  } catch (...) {
    std::error_code cleanup;
    fs::remove_all(folder, cleanup);
    throw;
  }
}
}

void DrawParkOccCameraProjection(const Json& report, const fs::path& folder)
{
  ImGui::SetNextItemWidth(114.f);
  ImGui::Combo("##ParkOcc camera", &camera, names, IM_ARRAYSIZE(names));
  SameLineIfFits("00000000000000000000000000");
  ImGui::SetNextItemWidth(220.f);
  const bool occlusion = report.contains("occlusion_clearance_m");
  if (!occlusion && layer == 4) layer = 1;
  ImGui::Combo("##Camera overlay", &layer, modes, IM_ARRAYSIZE(modes)-(occlusion ? 0 : 1));
  const auto& view = report.at("cameras").at(camera);
  const auto name = view.at("name").get<std::string>();
  const auto path = folder / (name + "-" + files[layer] + ".jpg");
  if (shown != path) {
    const auto src = industrial::ReadImage(path, cv::IMREAD_COLOR);
    if (src.empty()) throw std::runtime_error("Camera image unavailable. Recalculate the projection.");
    cv::Mat rgba;
    cv::cvtColor(src, rgba, cv::COLOR_BGR2RGBA);
    if (!renderer) renderer = studio::render::CreateOpenGLRenderer();
    image = renderer->UploadImage({rgba.datastart, rgba.dataend}, rgba.cols, rgba.rows);
    shown = path;
  }
  const auto available = ImGui::GetContentRegionAvail().x;
  const auto scale = std::min(available/image.width, ImGui::GetMainViewport()->WorkSize.y*.58f/image.height);
  if (scale > 0) {
    ImGui::SetCursorPosX(ImGui::GetCursorPosX()+(available-image.width*scale)*.5f);
    ImGui::Image(ImTextureID(image.handle), {image.width*scale, image.height*scale});
  }
  ImGui::Text("%d projected returns  ·  %d on published mask IDs", view.at("projected").get<int>(),
              view.at("mask_returns").get<int>());
  if (layer == 1) {
    ImGui::TextDisabled("Range from camera  ·  0–%.0f m  ·  Nearest return per %d px cell",
                        report.at("depth_max_m").get<double>(), report.at("cell_px").get<int>());
  } else if (layer == 2) {
    constexpr std::array<ImU32, 8> palette{IM_COL32(236,189,85,255), IM_COL32(108,144,222,255),
      IM_COL32(163,181,103,255), IM_COL32(200,99,189,255), IM_COL32(105,182,218,255), IM_COL32(118,223,140,255),
      IM_COL32(244,122,80,255), IM_COL32(251,215,168,255)};
    for (std::size_t id = 1; id <= palette.size(); ++id) {
      const int count = view.at("mask_ids").at(id).get<int>();
      if (count == 0) continue;
      if (id > 1) SameLineIfFits("ID 0 (0000)");
      ImGui::TextColored(ImGui::ColorConvertU32ToFloat4(palette[id-1]), "ID %zu (%d)", id, count);
    }
  } else if (layer == 3) {
    ImGui::TextDisabled("%d of %d shared returns have different mask IDs in this camera",
                        view.at("different").get<int>(), view.at("shared").get<int>());
    ImGui::SetItemTooltip("Each marked return also projects into at least one other camera with a published mask ID.");
  } else if (layer == 4) {
    ImGui::TextColored({1.f,.57f,.29f,1.f}, "%d potentially hidden", view.at("potential_occlusions").get<int>());
    SameLineIfFits("Threshold 0.00 m");
    ImGui::TextDisabled("by a labelled obstacle at least %.2f m closer", report.at("occlusion_clearance_m").get<double>());
    ImGui::TextDisabled("All cameras after filtering  ·  %d differences among %d shared returns",
                        report.at("different_after_filter").get<int>(), report.at("shared_after_filter").get<int>());
  }
  if (report.contains("point_label_bundle")) {
    const auto& bundle = report.at("point_label_bundle");
    ImGui::BeginDisabled(exportPicker.Active());
    if (ImGui::Button("Export point labels…")) {
      exportError.clear();
      exported.clear();
      try {
        const auto filename = fs::u8path(bundle.at("file").get<std::string>());
        if (filename.filename() != filename || filename.extension() != ".npz" || !fs::is_regular_file(folder / filename))
          throw std::runtime_error("Point-label bundle unavailable. Calculate the frame again.");
        exportPicker.OpenDirectory(folder.parent_path());
        exportSource = folder / filename;
      } catch (const std::exception& problem) { exportError = problem.what(); }
    }
    ImGui::EndDisabled();
    ImGui::SetItemTooltip("%d of %d returns match published occupancy voxels. The NPZ includes camera mask IDs and calibration.",
                          bundle.at("occupancy_labelled").get<int>(), bundle.at("points").get<int>());
    if (!exported.empty()) {
      SameLineIfFits("Copy export path");
      if (ImGui::SmallButton("Copy export path")) ImGui::SetClipboardText(exported.u8string().c_str());
    }
    SameLineIfFits("Copy projection report path");
  }
  if (ImGui::SmallButton("Copy projection report path"))
    ImGui::SetClipboardText((folder / "report.json").u8string().c_str());
  if (!exportError.empty()) ImGui::TextWrapped("%s", exportError.c_str());
}

void PollParkOccPointExport()
{
  try {
    if (auto selection = exportPicker.Poll()) {
      exportError = selection->error;
      if (!selection->path.empty() && !exportSource.empty()) exported = ExportPointBundle(exportSource, selection->path);
      exportSource.clear();
    }
  } catch (const std::exception& problem) {
    exportError = problem.what();
    exportSource.clear();
  }
}

void CancelParkOccPointExport()
{
  exportPicker.Cancel();
  exportSource.clear();
}

void ReleaseParkOccCameraProjection()
{
  CancelParkOccPointExport();
  renderer.reset();
  image = {};
  shown.clear();
}
}
