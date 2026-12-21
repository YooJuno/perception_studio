#include "perception/lidar_camera_rgb.hpp"
#include "camera_point_projection.hpp"
#include "driving_alignment_landmarks.hpp"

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

void CheckLandmarkComparison(const fs::path& dir)
{
  const auto image = dir / "front.png";
  auto original = std::make_shared<PreparedSession>();
  original->frames.resize(3);
  for (std::size_t i = 0; i < original->frames.size(); ++i) {
    auto& frame = original->frames[i];
    frame.token = "frame-" + std::to_string(i);
    frame.cameras = {Camera("other", image, -1.), Camera("front", image, 0.)};
  }
  auto corrected = std::make_shared<PreparedSession>(*original);
  corrected->frames[0].cameras[1] = Camera("front", image, .5);
  corrected->frames[1].cameras[1].image = dir / "rectified.png";
  corrected->frames[2].cameras[1] = Camera("front", image, 10.);
  DrivingSceneData source, active;
  source.recording = original;
  active.recording = corrected;
  source.frames = active.frames = {0, 1, 2};
  std::vector<DrivingAlignmentLandmark> marks;
  for (std::size_t i = 0; i < original->frames.size(); ++i)
    marks.push_back({i, 4, original->frames[i].token, "front", image, {5,5}, {0.,0.,2.}, {2.5,2.}});
  const auto file = dir / "calibration" / "landmarks.json";
  Check(ReadDrivingAlignmentLandmarks(file).empty(), "a recording starts with no saved landmarks");
  SaveDrivingAlignmentLandmarks(file, marks);
  Check(ReadDrivingAlignmentLandmarks(file) == marks, "save and restore original image and LiDAR coordinates");
  const auto residuals = MeasureDrivingAlignmentLandmarks(source, active, marks);
  Check(residuals.size() == 3 && residuals[0].source_px == .5 && residuals[0].active_px == 0.,
        "evaluate the same return using the active and original poses");
  Check(residuals[1].source_px == .5 && !residuals[1].active_px && residuals[2].source_px == .5 && !residuals[2].active_px,
        "different rectification and out-of-view returns cannot affect paired statistics");
  const auto paired = SummarizeDrivingAlignment(residuals);
  Check(paired.common == 1 && paired.source_median == .5 && paired.active_p95 == 0., "summarize only the common landmarks");
  const auto pooled = SummarizeDrivingAlignment({{8., 2.}, {1., 1.}, {3., 4.}, {100., {}}});
  Check(pooled.common == 3 && pooled.source_median == 3. && pooled.active_median == 2. &&
        std::abs(pooled.source_p95 - 7.5) < 1.e-10 && std::abs(pooled.active_p95 - 3.8) < 1.e-10,
        "median and p95 are computed separately on the common samples");
  auto revised = marks.front();
  revised.pixel = {1.5, 2.};
  Check(SameDrivingAlignmentReturn(revised, marks.front()) && !SameDrivingAlignmentReturn(revised, marks.back()),
        "repicking the pixel updates the same scan return without affecting another frame");
  revised.pixel[0] = 6.;
  bool rejected = false;
  try { SaveDrivingAlignmentLandmarks(file, {revised}); }
  catch (const std::runtime_error&) { rejected = true; }
  Check(rejected && ReadDrivingAlignmentLandmarks(file) == marks, "an invalid edit must leave saved marks intact");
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
    CheckLandmarkComparison(dir);
    Test(dir);
    fs::remove_all(dir);
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    std::error_code ec;
    fs::remove_all(dir, ec);
    return 1;
  }
}
