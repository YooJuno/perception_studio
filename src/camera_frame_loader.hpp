#pragma once

#include "camera_point_projection.hpp"
#include "perception/lidar_camera_rgb.hpp"
#include <lidar_viewer/data_io.hpp>
#include <opencv2/core.hpp>

#include <cstdint>
#include <memory>
#include <optional>

namespace perception {
using PreviewScan = std::shared_ptr<const std::vector<KittiPoint>>;
enum class CameraImageResolution { Playback, Detail };
enum class CameraPointOverlay { CaptureAligned, MountOnly };

struct CameraFrameExtras {
  std::vector<SessionCamera> cameras;
  bool gallery{}, color_scan{};
  std::optional<SessionFrame> capture;
};

struct CameraThumbnail {
  std::size_t index{};
  cv::Rect area;
};

struct DecodedCameraFrame {
  cv::Mat rgba;
  PreviewScan scan;
  std::shared_ptr<const lidar_viewer::DatasetSample> sample;
  std::shared_ptr<const lidar_viewer::DatasetAnnotations> annotations;
  std::optional<lidar_viewer::FrameImuData> imu;
  std::vector<ProjectedPoint> projection;
  std::optional<PointProjectionShift> projection_shift;
  cv::Mat gallery;
  std::vector<CameraThumbnail> thumbnails;
  std::optional<CameraRgb> colors;
  std::string error;
};

class CameraFrameLoader {
public:
  CameraFrameLoader();
  ~CameraFrameLoader();
  CameraFrameLoader(const CameraFrameLoader&) = delete;
  CameraFrameLoader& operator=(const CameraFrameLoader&) = delete;

  std::uint64_t Request(std::filesystem::path image, std::array<int,2> size,
                        std::optional<FrameHandle> lidar, PreviewScan scan,
                        CameraImageResolution resolution = CameraImageResolution::Playback,
                        std::optional<SessionCameraGeometry> geometry = {},
                        CameraPointOverlay overlay = CameraPointOverlay::CaptureAligned,
                        CameraFrameExtras extras = {});
  std::optional<DecodedCameraFrame> Poll(std::uint64_t request);
  void Cancel();

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
}
