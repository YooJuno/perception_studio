#include "perception/lidar_camera_rgb.hpp"
#include "pinhole_camera.hpp"

#include <opencv2/imgcodecs.hpp>

#include <algorithm>
#include <chrono>
#include <fstream>
#include <limits>

namespace perception {
namespace {
cv::Mat ReadCameraImage(const SessionCamera& camera)
{
  std::ifstream file(camera.image, std::ios::binary | std::ios::ate);
  const std::streamoff size = file.tellg();
  if (size <= 0 || size > 128 * 1024 * 1024) return {};
  std::vector<unsigned char> bytes(static_cast<std::size_t>(size));
  if (!file.seekg(0).read(reinterpret_cast<char*>(bytes.data()), size)) return {};
  try {
    // EXIF rotation would invalidate the calibrated pixel coordinates.
    return cv::imdecode(bytes, cv::IMREAD_COLOR | cv::IMREAD_IGNORE_ORIENTATION);
  } catch (const cv::Exception&) {
    return {};
  }
}

struct Sample {
  std::size_t point;
  int x, y;
  double depth, off_axis;
};
}  // namespace

CameraRgb ColorLidarPoints(const SessionFrame& capture, const FrameData& display,
                           const lidar_viewer::RoiCoordinateFrame& coordinates, const std::string& channel)
{
  return ColorLidarPoints(capture.cameras, display.points, coordinates, channel);
}

CameraRgb ColorLidarPoints(const std::vector<SessionCamera>& cameras, const std::vector<KittiPoint>& points,
                           const lidar_viewer::RoiCoordinateFrame& coordinates, const std::string& channel) try
{
  CameraRgb colors;
  colors.pixels.assign(points.size(), -1);
  std::vector<double> best(points.size(), std::numeric_limits<double>::infinity());
  // Filtering and ground separation can change the ordering of the original scan.
  std::vector<Eigen::Vector3d> lidar;
  lidar.reserve(points.size());
  for (const auto& point : points) {
    const auto raw = coordinates.InverseTransform({point.x, point.y, point.z});
    lidar.emplace_back(raw.x, raw.y, raw.z);
  }
  std::vector<Sample> samples;
  samples.reserve(lidar.size());
  std::vector<double> depth;
  for (const auto& camera : cameras) {
    if ((!channel.empty() && camera.channel != channel) || !camera.geometry ||
        camera.calibration != MetadataState::Available) continue;
    ++colors.calibrated;
    const auto& geometry = *camera.geometry;
    const auto [width, height] = geometry.image_size;
    const auto image = ReadCameraImage(camera);
    if (image.empty() || image.cols != width || image.rows != height) continue;
    ++colors.decoded;
    const PinholeCamera projection(geometry, geometry.camera_from_lidar);
    samples.clear();
    depth.assign(static_cast<std::size_t>(width) * height, std::numeric_limits<double>::infinity());
    for (std::size_t i = 0; i < lidar.size(); ++i) {
      const auto pixel = projection.Project(lidar[i]);
      if (!pixel) continue;
      const int x = std::min(width - 1, static_cast<int>(pixel->x + .5));
      const int y = std::min(height - 1, static_cast<int>(pixel->y + .5));
      auto& nearest = depth[static_cast<std::size_t>(y) * width + x];
      nearest = std::min(nearest, pixel->depth);
      samples.push_back({i, x, y, pixel->depth, pixel->off_axis});
    }
    // A nearer return only hides a farther one in this camera. Other views may still see it.
    for (const auto& s : samples) {
      if (s.depth > depth[static_cast<std::size_t>(s.y) * width + s.x] || s.off_axis >= best[s.point]) continue;
      const auto bgr = image.at<cv::Vec3b>(s.y, s.x);
      if (colors.pixels[s.point] < 0) ++colors.matched;
      colors.pixels[s.point] = (bgr[2] << 16) | (bgr[1] << 8) | bgr[0];
      best[s.point] = s.off_axis;
    }
  }
  return colors;
} catch (const std::exception&) {
  // An optional overlay must never prevent the next scan from loading.
  CameraRgb unavailable;
  unavailable.failed = true;
  return unavailable;
}

void CameraRgbView::Adopt(CameraRgbJob job, const std::shared_ptr<const FrameData>& display)
{
  if (job.channel != channel || !display) return;
  display_ = display;
  channel_ = std::move(job.channel);
  scene_ = std::move(job.capture.scene);
  token_ = std::move(job.capture.token);
  current_ = std::move(job.colors);
  requested_ = complete_ = true;
  pending_is_current_ = false;
}

bool CameraRgbView::Update(const SessionFrame* capture, const std::shared_ptr<const FrameData>& display,
                           const lidar_viewer::RoiCoordinateFrame& coordinates)
{
  const bool enabled = capture && display && !display->points.empty();
  bool changed = false;
  if (requested_ != enabled || (enabled && (display_.lock() != display || channel_ != channel ||
                                            scene_ != capture->scene || token_ != capture->token))) {
    changed = ready();
    requested_ = enabled;
    display_ = display;
    channel_ = channel;
    if (enabled) {
      scene_ = capture->scene;
      token_ = capture->token;
    }
    current_ = {};
    pending_is_current_ = complete_ = false;
  }
  if (pending_.valid() && pending_.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
    CameraRgb result;
    try { result = pending_.get(); }
    catch (const std::exception&) { result.failed = true; }
    if (pending_is_current_) {
      current_ = std::move(result);
      complete_ = true;
      changed = changed || ready();
    }
  }
  if (loading() && !pending_.valid()) {
    try {
      pending_ = std::async(std::launch::async, [frame = *capture, display, coordinates, selected = channel] {
        return ColorLidarPoints(frame, *display, coordinates, selected);
      });
      pending_is_current_ = true;
    } catch (const std::system_error&) {
      current_.failed = true;
      complete_ = true;
    }
  }
  return changed;
}
}  // namespace perception
