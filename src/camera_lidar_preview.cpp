#include "camera_lidar_preview.hpp"
#include "industrial_image.hpp"
#include "perception/lidar_session.hpp"
#include "scene.hpp"

#include <Eigen/Core>
#include <imgui.h>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>

namespace perception {
namespace {
constexpr char Title[] = "Camera + LiDAR";

struct ProjectedPoint {
  float x{}, y{};
  double range{};
  double depth = std::numeric_limits<double>::infinity();
};

struct CameraLidarPreview {
  SessionFrame frame;
  std::optional<std::vector<KittiPoint>> scan;
  std::unique_ptr<studio::render::Renderer> renderer;
  studio::render::Texture texture;
  std::vector<ProjectedPoint> points;
  std::string error;
  ImVec2 viewport_size{};
  std::size_t camera{};
  bool open = true;
  bool load_camera = true;
  bool overlay = true;
};

std::optional<CameraLidarPreview> preview;

bool AvailableCamera(const SessionCamera& camera)
{
  std::error_code error;
  return camera.calibration == MetadataState::Available && camera.geometry &&
         camera.geometry->image_size[0] > 0 && camera.geometry->image_size[1] > 0 &&
         std::filesystem::is_regular_file(camera.image, error);
}

std::vector<ProjectedPoint> Project(const std::vector<KittiPoint>& scan, const SessionCameraGeometry& camera)
{
  const Eigen::Map<const Eigen::Matrix<double, 4, 4, Eigen::RowMajor>> extrinsics(camera.camera_from_lidar.data());
  const Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>> intrinsics(camera.intrinsics.data());
  const auto [width, height] = camera.image_size;
  const int columns = std::min(160, width);
  const int rows = std::min(90, height);
  std::vector<ProjectedPoint> points(static_cast<std::size_t>(columns) * rows);
  constexpr std::size_t max_samples = 200'000;
  const auto stride = std::max<std::size_t>(1, (scan.size() + max_samples - 1) / max_samples);
  for (std::size_t i = 0; i < scan.size(); i += stride) {
    const auto& p = scan[i];
    const Eigen::Vector3d lidar(p.x, p.y, p.z);
    // Prepared extrinsics already map the LiDAR scan coordinates into this camera exposure.
    const Eigen::Vector3d optical = extrinsics.topLeftCorner<3, 3>() * lidar + extrinsics.topRightCorner<3, 1>();
    if (!optical.allFinite() || optical.z() <= 0.) continue;
    const Eigen::Vector3d pixel = intrinsics * optical;
    const double x = pixel.x() / pixel.z(), y = pixel.y() / pixel.z();
    if (!(x >= 0. && x < width && y >= 0. && y < height)) continue;
    const auto column = std::min(columns - 1, static_cast<int>(x * columns / width));
    const auto row = std::min(rows - 1, static_cast<int>(y * rows / height));
    auto& nearest = points[static_cast<std::size_t>(row) * columns + column];
    // Use optical depth to keep just the nearest LiDAR return in each image tile.
    if (optical.z() < nearest.depth) {
      nearest = {static_cast<float>(x), static_cast<float>(y), lidar.norm(), optical.z()};
    }
  }
  points.erase(std::remove_if(points.begin(), points.end(), [](const auto& p) { return !std::isfinite(p.depth); }),
               points.end());
  return points;
}

void LoadCamera(CameraLidarPreview& state)
{
  state.texture = {};
  state.points.clear();
  state.error.clear();
  const auto& camera = state.frame.cameras[state.camera];
  const auto& geometry = *camera.geometry;
  try {
    auto image = industrial::ReadImage(camera.image, cv::IMREAD_COLOR | cv::IMREAD_IGNORE_ORIENTATION);
    if (image.cols != geometry.image_size[0] || image.rows != geometry.image_size[1]) {
      throw std::runtime_error("Camera image does not match its calibrated dimensions.");
    }
    const auto longest = std::max(image.cols, image.rows);
    if (longest > 1400) {
      const double scale = 1400. / longest;
      cv::resize(image, image, {}, scale, scale, cv::INTER_AREA);
    }
    cv::Mat rgba;
    cv::cvtColor(image, rgba, cv::COLOR_BGR2RGBA);
    if (!state.renderer) state.renderer = studio::render::CreateOpenGLRenderer();
    state.texture = state.renderer->UploadImage({rgba.datastart, rgba.dataend}, rgba.cols, rgba.rows);
    if (!state.scan) state.scan = LoadFramePoints(MakeLidarFrame(state.frame)).points;
    state.points = Project(*state.scan, geometry);
  } catch (const std::exception& problem) {
    state.error = problem.what();
  }
}

void DrawImage(const CameraLidarPreview& state)
{
  if (!state.texture.handle) return;
  const auto [width, height] = state.frame.cameras[state.camera].geometry->image_size;
  double first{}, span = 1.;
  if (state.overlay && !state.points.empty()) {
    const auto [near, far] = std::minmax_element(state.points.begin(), state.points.end(),
      [](const auto& a, const auto& b) { return a.range < b.range; });
    first = near->range;
    span = std::max(.001, far->range - first);
    ImGui::TextWrapped("LiDAR range %.1f to %.1f m, amber to cyan", first, far->range);
  } else if (state.overlay && state.error.empty()) {
    ImGui::TextWrapped("No LiDAR returns project into this camera image.");
  }

  const auto available = ImGui::GetContentRegionAvail();
  const float scale = std::min(available.x / width, available.y / height);
  if (scale <= 0.f) return;
  const ImVec2 size{width * scale, height * scale};
  ImGui::SetCursorPosX(ImGui::GetCursorPosX() + (available.x - size.x) * .5f);
  ImGui::Image(ImTextureID(state.texture.handle), size);
  if (!state.overlay) return;

  const auto origin = ImGui::GetItemRectMin();
  const float radius = std::clamp(size.x / 700.f, 1.f, 2.f);
  auto* draw = ImGui::GetWindowDrawList();
  draw->PushClipRect(origin, ImGui::GetItemRectMax(), true);
  for (const auto& p : state.points) {
    const double t = (p.range - first) / span;
    const float x = origin.x + p.x * scale, y = origin.y + p.y * scale;
    const auto color = IM_COL32(255 - int(t * 145), 173 + int(t * 42), 54 + int(t * 197), 235);
    draw->AddRectFilled({x - radius, y - radius}, {x + radius, y + radius}, color);
  }
  draw->PopClipRect();
}
}

bool CanPreviewCameraLidar(const SessionFrame& frame)
{
  if (!std::any_of(frame.cameras.begin(), frame.cameras.end(), AvailableCamera)) return false;
  try {
    MakeLidarFrame(frame);
    return true;
  } catch (const std::exception&) {
    return false;
  }
}

void OpenCameraLidarPreview(const SessionFrame& frame)
{
  CameraLidarPreview next;
  next.frame = frame;
  auto& cameras = next.frame.cameras;
  cameras.erase(std::remove_if(cameras.begin(), cameras.end(), [](const auto& c) { return !AvailableCamera(c); }),
                cameras.end());
  if (cameras.empty()) throw std::runtime_error("This frame has no calibrated camera image available.");
  preview = std::move(next);
}

void DrawCameraLidarPreview()
{
  if (!preview) return;
  auto& state = *preview;
  if (std::exchange(state.open, false)) ImGui::OpenPopup(Title);
  if (!ImGui::IsPopupOpen(Title)) {
    ReleaseCameraLidarPreviewImages();
    return;
  }
  const auto* viewport = ImGui::GetMainViewport();
  const auto size = viewport->WorkSize;
  const bool viewport_changed = size.x != state.viewport_size.x || size.y != state.viewport_size.y;
  const ImVec2 limit{std::max(1.f, size.x - 24.f), std::max(1.f, size.y - 24.f)};
  if (viewport_changed) ImGui::SetNextWindowPos(viewport->GetWorkCenter(), ImGuiCond_Always, {.5f, .5f});
  ImGui::SetNextWindowSizeConstraints({0.f, 0.f}, limit);
  ImGui::SetNextWindowSize({std::min(1080.f, limit.x), std::min(690.f, limit.y)},
                           viewport_changed ? ImGuiCond_Always : ImGuiCond_Appearing);
  if (!ImGui::BeginPopupModal(Title)) return;
  state.viewport_size = size;

  if (state.frame.cameras.size() > 1) {
    ImGui::SetNextItemWidth(std::clamp(ImGui::GetContentRegionAvail().x, 1.f, 210.f));
    if (ImGui::BeginCombo("##CameraLidarChannel", state.frame.cameras[state.camera].channel.c_str())) {
      for (std::size_t i = 0; i < state.frame.cameras.size(); ++i) {
        ImGui::PushID(static_cast<int>(i));
        if (ImGui::Selectable(state.frame.cameras[i].channel.c_str(), state.camera == i) && state.camera != i) {
          state.camera = i;
          state.load_camera = true;
        }
        ImGui::PopID();
      }
      ImGui::EndCombo();
    }
  } else {
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted(state.frame.cameras.front().channel.c_str());
  }
  const auto& style = ImGui::GetStyle();
  constexpr char overlay_label[] = "LiDAR overlay";
  const float overlay_width = ImGui::GetFrameHeight() + style.ItemInnerSpacing.x + ImGui::CalcTextSize(overlay_label).x;
  const float right = ImGui::GetCursorScreenPos().x + ImGui::GetContentRegionAvail().x;
  if (ImGui::GetItemRectMax().x + style.ItemSpacing.x + overlay_width <= right) ImGui::SameLine();
  ImGui::Checkbox(overlay_label, &state.overlay);
  SameLineIfFits("Close");
  if (ImGui::Button("Close")) {
    ImGui::CloseCurrentPopup();
    ImGui::EndPopup();
    return;
  }

  if (std::exchange(state.load_camera, false)) LoadCamera(state);
  const auto& camera = state.frame.cameras[state.camera];
  if (camera.timestamp_ns && state.frame.timestamp_ns && !camera.timestamp_domain.empty() &&
      camera.timestamp_domain == state.frame.timestamp_domain) {
    const auto delta_ms = (static_cast<long double>(*camera.timestamp_ns) - *state.frame.timestamp_ns) / 1.e6L;
    ImGui::TextWrapped("Camera - LiDAR time %+.1f ms", static_cast<double>(delta_ms));
  }
  if (!state.error.empty()) ImGui::TextWrapped("%s", state.error.c_str());
  DrawImage(state);
  ImGui::EndPopup();
}

void ReleaseCameraLidarPreviewImages()
{
  preview.reset();
}
}
