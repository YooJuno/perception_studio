#include "occupancy_review_ui.hpp"
#include "perception/workspace.hpp"
#include "scene.hpp"

#include <imgui.h>
#include <lidar_viewer/file_dialog.hpp>
#include <nlohmann/json.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <array>
#include <cfloat>
#include <cmath>
#include <fstream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>

namespace perception {
namespace {
namespace fs = std::filesystem;
using Json = nlohmann::json;
lidar_viewer::FileDialog picker;
fs::path report_path;
fs::file_time_type modified{};
Json report;
std::size_t selected{};
bool show{}, camera{}, follow = true, dirty{};
double refreshed{};
ImVec2 previous_size{};
std::string error;
std::unique_ptr<studio::render::Renderer> renderer;
studio::render::Texture preview;

fs::path Asset(const Json& row, const char* key)
{
  const auto relative = fs::u8path(row.at(key).get<std::string>());
  if (relative.empty() || relative.is_absolute()) throw std::runtime_error("Expected a relative review image");
  const auto root = fs::weakly_canonical(report_path.parent_path());
  const auto path = fs::weakly_canonical(root / relative);
  const auto local = path.lexically_relative(root);
  if (local.empty() || *local.begin() == "..") throw std::runtime_error("Review image is outside its folder");
  return path;
}

void Reload()
{
  std::ifstream input(report_path);
  auto loaded = Json::parse(input);
  if (loaded.at("type") != "OccupancyReview" || loaded.at("schema_version") != 1 ||
      !loaded.at("frames").is_array() || loaded.at("frames").empty() ||
      loaded.at("frames").size() != loaded.at("samples").get<std::size_t>() ||
      loaded.at("samples").get<std::size_t>() > loaded.at("expected_samples").get<std::size_t>())
    throw std::runtime_error("Choose an exported Occupancy review with completed frames");
  for (const auto& row : loaded.at("frames")) {
    if (!row.at("miou").is_number() || !std::isfinite(row.at("miou").get<double>()) ||
        row.at("miou").get<double>() < 0. || row.at("miou").get<double>() > 1.)
      throw std::runtime_error("Invalid Occupancy frame score");
    Asset(row, "comparison");
    Asset(row, "cameras");
  }
  const auto old_count = report.empty() ? 0u : report.at("frames").size();
  if (follow && loaded.at("frames").size() > old_count) selected = loaded.at("frames").size() - 1;
  selected = std::min(selected, loaded.at("frames").size() - 1);
  dirty |= report.empty() || old_count != loaded.at("frames").size();
  report = std::move(loaded);
  modified = fs::last_write_time(report_path);
}

void Upload()
{
  const auto path = Asset(report.at("frames").at(selected), camera ? "cameras" : "comparison");
  std::ifstream input(path, std::ios::binary);
  const std::vector<unsigned char> bytes{std::istreambuf_iterator<char>(input), {}};
  const auto image = cv::imdecode(bytes, cv::IMREAD_COLOR);
  if (image.empty()) throw std::runtime_error("Cannot read the selected Occupancy review image");
  cv::Mat rgba;
  cv::cvtColor(image, rgba, cv::COLOR_BGR2RGBA);
  if (!renderer) renderer = studio::render::CreateOpenGLRenderer();
  preview = renderer->UploadImage({rgba.datastart, rgba.dataend}, rgba.cols, rgba.rows);
}

void Scores()
{
  const auto& row = report.at("frames").at(selected);
  ImGui::TextWrapped("IoU uses full camera-visible 3D voxels; free space excluded from mIoU.");
  if (!ImGui::BeginTable("##OccupancyClasses", 3, ImGuiTableFlags_RowBg | ImGuiTableFlags_BordersInnerH)) return;
  ImGui::TableSetupColumn("Class"); ImGui::TableSetupColumn("Selected frame"); ImGui::TableSetupColumn("Evaluated frames");
  ImGui::TableHeadersRow();
  for (const auto& category : report.at("classes")) {
    const auto name = category.at("name").get<std::string>();
    if (name == "free") continue;
    ImGui::TableNextRow(); ImGui::TableNextColumn();
    const auto& rgb = category.at("color_rgb");
    ImGui::ColorButton(("##" + name).c_str(), {rgb[0].get<float>() / 255.f, rgb[1].get<float>() / 255.f,
                         rgb[2].get<float>() / 255.f, 1.f}, ImGuiColorEditFlags_NoTooltip, {12.f, 12.f});
    ImGui::SameLine(); ImGui::TextUnformatted(name.c_str());
    for (const auto* values : std::array<const Json*, 2>{&row.at("class_iou"), &report.at("class_iou")}) {
      ImGui::TableNextColumn();
      if (values->contains(name) && values->at(name).is_number()) ImGui::Text("%.1f%%", values->at(name).get<double>() * 100.);
      else ImGui::TextDisabled("No observed union");
    }
  }
  ImGui::EndTable();
}

void Images(bool inputs)
{
  if (camera != inputs) { camera = inputs; dirty = true; }
  if (!camera) {
    const auto& row = report.at("frames").at(selected);
    for (const auto* key : {"correct", "extra", "missed", "wrong_class"}) {
      if (std::string(key) != "correct") ImGui::SameLine();
      const auto& rgb = report.at("error_colors").at(key);
      ImGui::TextColored({rgb[0].get<float>() / 255.f, rgb[1].get<float>() / 255.f, rgb[2].get<float>() / 255.f, 1.f},
                         "%s %zu", std::string(key) == "wrong_class" ? "wrong class" : key,
                         row.at("errors").at(key).get<std::size_t>());
    }
  }
  if (dirty) {
    dirty = false; preview = {};
    try { Upload(); } catch (const std::exception& problem) { error = problem.what(); }
  }
  if (preview.handle) {
    const auto available = ImGui::GetContentRegionAvail();
    const auto scale = std::min(available.x / preview.width, std::max(0.f, available.y) / preview.height);
    if (scale > 0.f) {
      ImGui::SetCursorPosX(ImGui::GetCursorPosX() + (available.x - preview.width * scale) * .5f);
      ImGui::Image(ImTextureID(preview.handle), {preview.width * scale, preview.height * scale});
    }
  }
}
}

void OpenOccupancyReview(const fs::path& path)
{
  report_path = fs::is_directory(path) ? path / "review.json" : path;
  report = {};
  selected = 0;
  follow = true;
  Reload();
  show = true;
  camera = false;
  dirty = true;
  error.clear();
}

void DrawOccupancyReviewMenu(bool busy)
{
  if (ImGui::MenuItem("Occupancy review…", nullptr, false, !busy)) show = true;
}

void DrawOccupancyReview()
{
  if (const auto result = picker.Poll()) {
    try {
      if (!result->error.empty()) throw std::runtime_error(result->error);
      if (!result->path.empty()) OpenOccupancyReview(result->path);
    } catch (const std::exception& problem) { error = problem.what(); }
  }
  if (!show) return;
  const auto* viewport = ImGui::GetMainViewport();
  const auto size = viewport->WorkSize;
  const bool resized = size.x != previous_size.x || size.y != previous_size.y;
  const ImVec2 limit{std::max(1.f, size.x - 24.f), std::max(1.f, size.y - 24.f)};
  ImGui::SetNextWindowSizeConstraints({0.f, 0.f}, limit);
  ImGui::SetNextWindowPos(viewport->GetWorkCenter(), resized ? ImGuiCond_Always : ImGuiCond_FirstUseEver, {.5f, .5f});
  ImGui::SetNextWindowSize({std::min(1240.f, limit.x), std::min(760.f, limit.y)}, resized ? ImGuiCond_Always : ImGuiCond_FirstUseEver);
  previous_size = size;
  if (ImGui::Begin("Occupancy review", &show)) {
    if (ImGui::Button("Open review folder") && !picker.Active()) {
      try { picker.OpenDirectory(report_path.empty() ? fs::current_path() : report_path.parent_path()); }
      catch (const std::exception& problem) { error = problem.what(); }
    }
    if (!report.empty()) {
      if (ImGui::GetTime() - refreshed > 2.) {
        refreshed = ImGui::GetTime();
        try { if (fs::last_write_time(report_path) != modified) { Reload(); error.clear(); } }
        catch (const std::exception& problem) { error = problem.what(); }
      }
      SameLineIfFits("Follow new frames"); ImGui::Checkbox("Follow new frames", &follow);
      const auto count = report.at("frames").size();
      const auto& row = report.at("frames").at(selected);
      ImGui::TextWrapped("%s | %s | %zu / %zu frames", report.at("model").get_ref<const std::string&>().c_str(),
                         report.at("status").get_ref<const std::string&>().c_str(), count,
                         report.at("expected_samples").get<std::size_t>());
      ImGui::Text("%smIoU: %.2f%% | Selected: %.2f%%", report.at("complete_split").get<bool>() ? "" : "Partial ",
                  report.at("miou").get<double>() * 100., row.at("miou").get<double>() * 100.);
      ImGui::BeginDisabled(selected == 0);
      if (ImGui::Button("Previous")) { --selected; follow = false; dirty = true; }
      ImGui::EndDisabled(); ImGui::SameLine(); ImGui::BeginDisabled(selected + 1 == count);
      if (ImGui::Button("Next")) { ++selected; follow = false; dirty = true; }
      ImGui::EndDisabled(); ImGui::SameLine(); ImGui::TextDisabled("%zu / %zu", selected + 1, count);
      ImGui::SameLine(); ImGui::SetNextItemWidth(-FLT_MIN);
      const auto label = row.at("scene").get<std::string>() + " / " + row.at("sample_token").get<std::string>();
      if (ImGui::BeginCombo("##OccupancyFrame", label.c_str())) {
        for (std::size_t i = 0; i < count; ++i) {
          const auto& frame = report.at("frames").at(i);
          const auto name = std::to_string(i + 1) + "  " + frame.at("scene").get<std::string>() + " / " + frame.at("sample_token").get<std::string>();
          if (ImGui::Selectable(name.c_str(), selected == i)) { selected = i; follow = false; dirty = true; }
        }
        ImGui::EndCombo();
      }
      if (ImGui::BeginTabBar("##OccupancyViews")) {
        if (ImGui::BeginTabItem("Prediction / labels")) { Images(false); ImGui::EndTabItem(); }
        if (ImGui::BeginTabItem("6 input cameras")) { Images(true); ImGui::EndTabItem(); }
        if (ImGui::BeginTabItem("Class scores")) { Scores(); ImGui::EndTabItem(); }
        ImGui::EndTabBar();
      }
    } else ImGui::TextWrapped("Open an exported Occupancy review to compare predictions, dataset labels and original camera inputs.");
    if (!error.empty()) ImGui::TextWrapped("%s", error.c_str());
  }
  ImGui::End();
}

void ReleaseOccupancyReviewImages()
{
  picker.Cancel(); preview = {}; renderer.reset(); dirty = true;
}
}
