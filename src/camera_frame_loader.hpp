#pragma once

#include <lidar_viewer/data_io.hpp>
#include <opencv2/core.hpp>

#include <cstdint>
#include <memory>
#include <optional>

namespace perception {
using PreviewScan = std::shared_ptr<const std::vector<KittiPoint>>;
enum class CameraImageResolution { Playback, Detail };

struct DecodedCameraFrame {
  cv::Mat rgba;
  PreviewScan scan;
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
                        CameraImageResolution resolution = CameraImageResolution::Playback);
  std::optional<DecodedCameraFrame> Poll(std::uint64_t request);
  void Cancel();

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
}
