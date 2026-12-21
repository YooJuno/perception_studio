#include "perception/lidar_camera_rgb.hpp"
#include "camera_point_projection.hpp"

#include <opencv2/imgcodecs.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <thread>

namespace {
using namespace perception;

void Check(bool condition, const char* why)
{
  if (!condition) throw std::runtime_error(why);
}

SessionCamera Camera(const std::string& channel, const fs::path& path, double dx)
{
  SessionCamera camera;
  camera.channel = channel;
  camera.image = path;
  camera.calibration = MetadataState::Available;
  camera.geometry = SessionCameraGeometry{
    {2,0,2, 0,2,2, 0,0,1}, {1,0,0,dx, 0,1,0,0, 0,0,1,0, 0,0,0,1}, {5,5}};
  return camera;
}

void CheckProjectionIdentity()
{
  auto geometry = *Camera("front", {}, 0).geometry;
  geometry.image_size = {320, 180};
  geometry.intrinsics = {100,0,160, 0,100,90, 0,0,1};
  const std::vector<KittiPoint> scan{{0,0,4,1}, {0,0,2,2}, {-2,0,4,3}, {0,0,-1,4}};
  const auto aligned = ProjectCameraPoints(scan, geometry, geometry.camera_from_lidar);
  Check(aligned.size() == 2, "only visible cells and their nearest return should be displayed");
  Check(aligned[0].scan_index == 2 && aligned[1].scan_index == 1, "each overlay point retains its original scan index");
  auto mount = geometry.camera_from_lidar;
  mount[3] = .2;
  const auto projected = ProjectCameraPoints(scan, geometry, mount);
  const auto selected = std::find_if(projected.begin(), projected.end(), [](const auto& point) { return point.scan_index == 1; });
  Check(selected != projected.end() && std::abs((selected->x - aligned[1].x) - 10.f) < 1.e-5f,
        "mount comparison follows the selected return and measures in original image pixels");
}

void Test(const fs::path& dir)
{
  cv::Mat image(5, 5, CV_8UC3, cv::Scalar(17, 34, 51));
  image.at<cv::Vec3b>(2, 2) = {3, 71, 235};
  image.at<cv::Vec3b>(1, 2) = {0, 0, 0};
  Check(cv::imwrite((dir/"front.png").string(), image), "write front camera");
  image.setTo(cv::Scalar(231, 67, 25));
  Check(cv::imwrite((dir/"side.png").string(), image), "write second camera");

  SessionFrame capture;
  capture.cameras = {Camera("front", dir/"front.png", 0), Camera("side", dir/"side.png", 1)};
  auto display = std::make_shared<FrameData>();
  display->points = {{0,0,4,1}, {0,0,2,2}, {0,-1,2,3}, {0,0,-1,4}, {9,1,1,5},
                     {-1,0,2,6}, {NAN,0,2,7}, {0,0,0,8}};
  const auto front = ColorLidarPoints(capture, *display, {}, "front");
  Check(front.decoded == 1 && front.matched == 3, "one camera, three visible points");
  Check(front.pixels == std::vector<std::int32_t>{-1,0xeb4703,0,-1,-1,0x332211,-1,-1},
        "pixel visibility, occlusion, RGB order and valid black");
  const auto both = ColorLidarPoints(capture, *display, {}, {});
  Check(both.decoded == 2 && both.pixels[1] == 0xeb4703 && both.pixels[5] == 0x1943e7,
        "closest optical axis wins on either camera");
  Check(display->points[1].intensity == 2, "intensity is immutable");

  lidar_viewer::RoiCoordinateFrame alignment;
  alignment.rotation = {0,-1,0, 1,0,0, 0,0,1};
  alignment.translation = {1,-4,7};
  FrameData filtered;
  filtered.points = {{1,-5,9,0}, {1,-4,9,0}};
  Check(ColorLidarPoints(capture, filtered, alignment, "front").pixels ==
        std::vector<std::int32_t>{0x332211,0xeb4703}, "inverse display alignment and reordered points");

  SessionFrame invalid = capture;
  invalid.cameras.front().geometry.reset();
  invalid.cameras.back().geometry->image_size = {6, 5};
  invalid.cameras.push_back(Camera("missing", dir/"missing.png", 0));
  const auto fallback = ColorLidarPoints(invalid, *display, {}, {});
  Check(fallback.calibrated == 2 && !fallback.decoded && !fallback.matched, "missing or incompatible cameras");
  Check(!ColorLidarPoints(capture, *display, {}, "other").decoded, "never substitute another channel");

  CameraRgbView view;
  view.Update(&capture, display, {});
  view.channel = "side";
  auto next = std::make_shared<FrameData>();
  next->points = {{0,0,2,0}};
  view.Update(&capture, next, {});
  for (int i = 0; i < 2000 && view.loading(); ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
    view.Update(&capture, next, {});
  }
  Check(view.ready() && view.result().pixels == std::vector<std::int32_t>{0x1943e7},
        "a delayed previous frame cannot replace the selected frame or channel");
  Check(!view.Update(&capture, next, {}), "unchanged view keeps the upload");
  auto playback = capture;
  playback.token = "next frame";
  CameraRgbJob job{playback, "side", ColorLidarPoints(playback, *display, {}, "side")};
  view.Adopt(std::move(job), display);
  Check(!view.Update(&playback, display, {}) && view.ready() && !view.loading() &&
        view.result().pixels.size() == display->points.size(), "playback commits colors and geometry together");
  view.Adopt({capture, "front", front}, display);
  Check(view.result().pixels[1] == 0x1943e7, "discard playback colors after changing channels");
  Check(view.Update(&capture, display, {}) && !view.ready(), "a different capture invalidates reused points");
  view.Update(nullptr, display, {});
  Check(!view.ready() && !view.loading(), "leaving RGB restores original attributes");
}
}  // namespace

int main()
{
  const auto dir = fs::temp_directory_path() /
    ("studio-camera-rgb-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
  try {
    CheckProjectionIdentity();
    fs::create_directory(dir);
    Test(dir);
    fs::remove_all(dir);
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    std::error_code ec;
    fs::remove_all(dir, ec);
    return 1;
  }
}
