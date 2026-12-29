#include "camera_frame_loader.hpp"
#include "driving_lidar_imu.hpp"
#include "perception/lidar_input.hpp"
#include "perception/lidar_session.hpp"
#include "industrial_image.hpp"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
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
  CameraFrameExtras extras;
};

cv::Mat ReadPreview(const std::filesystem::path& file, std::array<int,2> size, int limit)
{
  auto image = industrial::ReadImage(file, cv::IMREAD_COLOR | cv::IMREAD_IGNORE_ORIENTATION);
  if (size[0] > 0 && size[1] > 0 && (image.cols != size[0] || image.rows != size[1]))
    throw std::runtime_error("Camera image does not match its calibrated dimensions.");
  const auto longest = std::max(image.cols, image.rows);
  if (longest > limit) {
    const double scale = static_cast<double>(limit) / longest;
    cv::resize(image, image, {}, scale, scale, cv::INTER_AREA);
  }
  cv::Mat rgba;
  cv::cvtColor(image, rgba, cv::COLOR_BGR2RGBA);
  return rgba;
}

void DecodeGallery(const std::vector<SessionCamera>& cameras, DecodedCameraFrame& result)
{
  const auto count = std::count_if(cameras.begin(), cameras.end(), [](const auto& camera) { return !camera.image.empty(); });
  if (!count) return;
  const int columns = static_cast<int>(std::ceil(std::sqrt(double(count))));
  const int limit = std::min(640, 4096 / columns);
  std::vector<cv::Mat> images;
  cv::Size cell;
  for (std::size_t i = 0; i < cameras.size(); ++i) {
    const auto& camera = cameras[i];
    if (camera.image.empty()) continue;
    cv::Mat rgba;
    try {
      rgba = ReadPreview(camera.image, camera.geometry ? camera.geometry->image_size : std::array<int,2>{}, limit);
    } catch (const std::exception&) {
      // Keep the camera's slot visible when its image cannot be decoded.
    }
    cell.width = std::max(cell.width, rgba.cols);
    cell.height = std::max(cell.height, rgba.rows);
    result.thumbnails.push_back({i, {}});
    images.push_back(std::move(rgba));
  }
  if (!cell.area()) return;
  const int rows = (static_cast<int>(images.size()) + columns - 1) / columns;
  result.gallery = cv::Mat::zeros(rows * cell.height, columns * cell.width, CV_8UC4);
  for (std::size_t i = 0; i < images.size(); ++i) {
    if (images[i].empty()) continue;
    auto& area = result.thumbnails[i].area;
    area = {int(i % columns) * cell.width, int(i / columns) * cell.height, images[i].cols, images[i].rows};
    images[i].copyTo(result.gallery(area));
  }
}

DecodedCameraFrame Decode(CameraRequest request)
{
  DecodedCameraFrame result;
  result.scan = std::move(request.scan);
  if (!request.extras.gallery && !request.image.empty()) try {
    const int limit = request.resolution == CameraImageResolution::Detail ? 2560 : 1400;
    result.rgba = ReadPreview(request.image, request.size, limit);
  } catch (const std::exception& error) {
    result.error = error.what();
  }
  try {
    if (request.extras.capture) request.lidar = MakeLidarFrame(*request.extras.capture);
    if (!result.scan && request.lidar) {
      auto frame = LoadFramePoints(*request.lidar);
      result.scan = std::make_shared<const std::vector<KittiPoint>>(std::move(frame.points));
      result.sample = request.lidar->dataset_sample;
      result.annotations = std::move(frame.annotations);
      const auto stamp = LidarInputStamp(*request.lidar);
      if (request.lidar->imu_timeline && stamp > 0)
        result.imu = ReadPrecedingImu(*request.lidar->imu_timeline, stamp, frame.frame_id);
    }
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
  if (request.extras.color_scan && result.scan)
    result.colors = ColorLidarPoints(request.extras.cameras, *result.scan, {}, "");
  if (request.extras.gallery) try {
    DecodeGallery(request.extras.cameras, result);
  } catch (const std::exception& error) {
    result.gallery.release();
    result.thumbnails.clear();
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
                                         std::optional<SessionCameraGeometry> geometry, CameraPointOverlay overlay,
                                         CameraFrameExtras extras)
{
  std::lock_guard lock(impl_->mutex);
  const auto request = ++impl_->serial;
  impl_->queued = CameraRequest{request,std::move(image),size,std::move(lidar),std::move(scan),resolution,
                                std::move(geometry),overlay,std::move(extras)};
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
