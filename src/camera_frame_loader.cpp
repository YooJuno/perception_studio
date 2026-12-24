#include "camera_frame_loader.hpp"
#include "industrial_image.hpp"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <condition_variable>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>

namespace perception {
namespace {
struct CameraRequest {
  std::uint64_t serial;
  std::filesystem::path image;
  std::array<int,2> size;
  std::optional<FrameHandle> lidar;
  PreviewScan scan;
  CameraImageResolution resolution;
  std::optional<SessionCameraGeometry> geometry;
  CameraPointOverlay overlay;
};

DecodedCameraFrame Decode(CameraRequest request)
{
  DecodedCameraFrame result;
  result.scan = std::move(request.scan);
  if (!request.image.empty()) try {
    auto image = industrial::ReadImage(request.image,cv::IMREAD_COLOR | cv::IMREAD_IGNORE_ORIENTATION);
    if (request.size[0] > 0 && request.size[1] > 0 && (image.cols != request.size[0] || image.rows != request.size[1]))
      throw std::runtime_error("Camera image does not match its calibrated dimensions.");
    const auto longest = std::max(image.cols,image.rows);
    const int limit = request.resolution == CameraImageResolution::Detail ? 2560 : 1400;
    if (longest > limit) {
      const double scale = static_cast<double>(limit) / longest;
      cv::resize(image,image,{},scale,scale,cv::INTER_AREA);
    }
    cv::cvtColor(image,result.rgba,cv::COLOR_BGR2RGBA);
  } catch (const std::exception& error) {
    result.error = error.what();
  }
  try {
    if (!result.scan && request.lidar)
      result.scan = std::make_shared<const std::vector<KittiPoint>>(LoadFramePoints(*request.lidar).points);
    if (result.scan && request.geometry && !result.rgba.empty()) {
      const auto& camera = *request.geometry;
      const bool mount = request.overlay == CameraPointOverlay::MountOnly && camera.camera_from_lidar_same_time;
      const auto& transform = mount ? *camera.camera_from_lidar_same_time : camera.camera_from_lidar;
      result.projection = ProjectCameraPoints(*result.scan, camera, transform);
      if (mount) result.projection_shift = MeasurePointProjectionShift(*result.scan, camera, transform);
    }
  } catch (const std::exception& error) {
    if (result.error.empty()) result.error = error.what();
  }
  return result;
}
}

struct CameraFrameLoader::Impl {
  std::mutex mutex;
  std::condition_variable ready;
  std::optional<CameraRequest> queued;
  std::optional<DecodedCameraFrame> result;
  std::uint64_t serial{};
  bool stopping{};
  std::thread worker;

  Impl() : worker([this] { Run(); }) {}
  ~Impl()
  {
    {
      std::lock_guard lock(mutex);
      stopping = true;
    }
    ready.notify_one();
    worker.join();
  }

  void Run()
  {
    std::unique_lock lock(mutex);
    while (true) {
      ready.wait(lock,[&] { return stopping || queued.has_value(); });
      if (stopping) return;
      auto job = std::exchange(queued,{});
      const auto request = job->serial;
      lock.unlock();
      auto decoded = Decode(std::move(*job));
      lock.lock();
      if (request == serial) result = std::move(decoded);
    }
  }
};

CameraFrameLoader::CameraFrameLoader() : impl_(std::make_unique<Impl>()) {}
CameraFrameLoader::~CameraFrameLoader() = default;

std::uint64_t CameraFrameLoader::Request(std::filesystem::path image, std::array<int,2> size,
                                         std::optional<FrameHandle> lidar, PreviewScan scan, CameraImageResolution resolution,
                                         std::optional<SessionCameraGeometry> geometry, CameraPointOverlay overlay)
{
  std::lock_guard lock(impl_->mutex);
  const auto request = ++impl_->serial;
  impl_->queued = CameraRequest{request,std::move(image),size,std::move(lidar),std::move(scan),resolution,std::move(geometry),overlay};
  impl_->result.reset();
  impl_->ready.notify_one();
  return request;
}

std::optional<DecodedCameraFrame> CameraFrameLoader::Poll(std::uint64_t request)
{
  std::lock_guard lock(impl_->mutex);
  if (request != impl_->serial) return {};
  return std::exchange(impl_->result,{});
}

void CameraFrameLoader::Cancel()
{
  std::lock_guard lock(impl_->mutex);
  ++impl_->serial;
  impl_->queued.reset();
  impl_->result.reset();
}
}
