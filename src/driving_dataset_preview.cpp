#include "driving_dataset_preview.hpp"

#include "camera_frame_loader.hpp"
#include "lidar_capture_index.hpp"
#include "perception/runtime_paths.hpp"
#include "scene.hpp"

#include <imgui.h>
#include <lidar_viewer/example_dataset.hpp>
#include <lidar_viewer/platform.hpp>
#include <lidar_viewer/training_job.hpp>
#include <nlohmann/json.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <future>

namespace perception {
namespace {
namespace fs = std::filesystem;
using Json = nlohmann::json;

struct Clip {
  int visible_frame{};
  std::string key, error;
  fs::path folder;
  lidar_viewer::TrainingJob job;
  CameraFrameLoader loader;
  std::future<std::vector<FrameHandle>> indexing;
  double scan_rate{};
  std::optional<std::uint64_t> request;
  std::vector<SessionFrame> frames;
  std::vector<double> times;
  std::vector<cv::Mat> images;
  std::unique_ptr<studio::render::Renderer> renderer;
  studio::render::Texture texture;
  int uploaded{-1};
  bool playing{true}, camera{}, cloud{};
  double started{}, paused{}, duration{};
};
std::unique_ptr<Clip> preview;

bool CanSample(const DrivingDatasetEntry& row)
{
  if (row.Available()) return true;
  if (const auto* data = row.example)
    return !data->archive && !data->IsPreparedRecording() && data->count > 1 && data->frame_rate > 0 &&
           fs::u8path(data->files[0].name).extension() == ".bin";
  return row.source == "kitti" || row.source == "kradar" || row.source == "boreas" ||
         row.source.rfind("av2-", 0) == 0 || row.source.rfind("camera-", 0) == 0;
}

Json RemoteRequest(const DrivingDatasetEntry& row)
{
  Json request{{"source", row.source}, {"cached", row.cached}};
  if (!row.example) return request;
  const auto& data = *row.example;
  const auto span = std::min(data.count, static_cast<std::size_t>(std::ceil(3. * data.frame_rate)));
  for (auto count = std::min<std::size_t>(span, 10); count > 0; --count) {
    std::uint64_t total = 0;
    Json scans = Json::array();
    for (std::size_t n = 0; n < count; ++n) {
      const auto index = count == 1 ? 0 : n * (span - 1) / (count - 1);
      const auto& file = data.files[index];
      if (!file.sha256) throw std::runtime_error("No verified sample available.");
      scans.push_back({{"url", std::string(data.base_url) + (file.download_name ? file.download_name : file.name)},
                       {"size", file.bytes}, {"sha256", file.sha256}, {"columns", file.xyzi_sha256 ? 6 : 4},
                       {"time", index / data.frame_rate}});
      total += file.bytes;
    }
    if (total <= 32000000) {
      request["scans"] = std::move(scans);
      return request;
    }
  }
  throw std::runtime_error("Preview available after download.");
}

void ReadSample(Clip& clip)
{
  std::ifstream file(clip.folder / "clip.json");
  const auto times = Json::parse(file).get<std::vector<double>>();
  if (times.empty() || times.size() > 10) throw std::runtime_error("Invalid preview length.");
  for (std::size_t i = 0; i < times.size(); ++i) {
    if (!std::isfinite(times[i]) || (i ? times[i] <= times[i - 1] : times[i] != 0.) || times[i] > 3.)
      throw std::runtime_error("Invalid preview timing.");
    auto& frame = clip.frames.emplace_back();
    frame.dataset = "local-lidar";  // Preview worker stores only XYZI.
    const auto image = clip.folder / (std::to_string(i) + ".jpg");
    const auto scan = clip.folder / (std::to_string(i) + ".bin");
    if (fs::is_regular_file(image)) frame.cameras.emplace_back().image = image;
    if (fs::is_regular_file(scan)) frame.scan = scan;
  }
  clip.times = times;
}

void Begin(Clip& clip, const DatasetAction& action, const fs::path& datasets)
{
  if (action.local) {
    const auto& scene = *action.local;
    const auto& frames = scene.recording->frames;
    const auto& first = frames.at(scene.frames.front());
    double previous = -1.;
    for (const auto index : scene.frames) {
      const auto& frame = frames.at(index);
      double t = .1 * clip.frames.size();
      if (first.timestamp_ns && frame.timestamp_ns && first.timestamp_domain == frame.timestamp_domain)
        t = static_cast<double>((static_cast<long double>(*frame.timestamp_ns) - *first.timestamp_ns) / 1.e9L);
      if (t >= 3. || t < 0. || (index != scene.frames.front() && frame.dataset == "camera-camvid_samples")) break;
      if (t < previous + .095) continue;
      clip.frames.push_back(frame);
      clip.times.push_back(t);
      previous = t;
      if (clip.frames.size() == 30) break;
    }
    return;
  }
  if (action.row.cached && action.row.example) {
    const auto& data = *action.row.example;
    const auto root = lidar_viewer::DrivingExampleDirectory(data.kind);
    if (data.archive || data.IsPreparedRecording()) {
      clip.scan_rate = data.frame_rate > 0 ? data.frame_rate : 10.;
      clip.indexing = std::async(std::launch::async, ResolveNativeLidarInput, LidarInput{root, {}, {}});
      return;
    }
    for (std::size_t i = 0; i < data.count && i < 30 && i / data.frame_rate < 3.; ++i) {
      auto& frame = clip.frames.emplace_back();
      frame.dataset = "local-lidar";
      frame.scan = root / data.files[i].name;
      clip.times.push_back(i / data.frame_rate);
    }
    return;
  }
  if (datasets.empty()) throw std::runtime_error("Dataset storage unavailable.");
  const auto root = datasets.parent_path() / "dataset-previews";
  const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
  const auto folder = root / (std::to_string(lidar_viewer::ProcessId()) + "-" + std::to_string(stamp));
  const auto request = RemoteRequest(action.row);
  if (!fs::create_directories(folder)) throw std::runtime_error("Preview storage unavailable.");
  clip.folder = folder;
  std::ofstream file(clip.folder / "request.json");
  file << request;
  file.close();
  if (!file) throw std::runtime_error("Could not prepare preview.");
  clip.job.StartCommand({PythonExecutable().u8string(), "-u", (ToolsDirectory() / "driving_dataset_preview.py").u8string(),
                         "--folder", clip.folder.u8string(), "--datasets", datasets.u8string()}, clip.folder / "run.log");
}

cv::Mat Thumbnail(const DecodedCameraFrame& frame)
{
  const bool paired = !frame.rgba.empty() && frame.scan;
  constexpr int width = 512, height = 238;
  cv::Mat image(height, width, CV_8UC4, cv::Scalar(9, 17, 25, 255));
  if (!frame.rgba.empty()) {
    const int w = paired ? width / 2 : width;
    const auto scale = std::min(double(w) / frame.rgba.cols, double(height) / frame.rgba.rows);
    const auto cols = std::max(1, int(frame.rgba.cols * scale)), rows = std::max(1, int(frame.rgba.rows * scale));
    auto tile = image(cv::Rect((w - cols) / 2, (height - rows) / 2, cols, rows));
    cv::resize(frame.rgba, tile, tile.size(), 0, 0, cv::INTER_AREA);
  }
  if (frame.scan) {
    const int start = paired ? width / 2 : 0;
    const auto& points = *frame.scan;
    for (std::size_t i = 0; i < points.size(); i += 1 + points.size() / 48000) {
      const auto& p = points[i];
      if (!(std::abs(p.x) < 80 && std::abs(p.y) < 80 && std::abs(p.z) < 30)) continue;
      const int x = (start + width) / 2 - int(p.y * 5.f);
      const int y = height * 2 / 3 - int(3.25f * p.x + 3.8f * p.z);
      if (x < start || x >= width || y < 0 || y >= height) continue;
      const auto t = std::clamp((p.z + 1.7f) / 4.f, 0.f, 1.f);
      image.at<cv::Vec4b>(y, x) = cv::Vec4b(65 + 190 * t, 164 + 62 * t, 220 - 120 * t, 255);
    }
  }
  return image;
}

void Load(Clip& clip)
{
  if (clip.job.Running()) {
    clip.job.Poll();
    if (clip.job.Running()) return;
    if (clip.job.ExitCode().value_or(1)) throw std::runtime_error(clip.job.LogTail(190));
    ReadSample(clip);
  }
  if (clip.indexing.valid()) {
    if (clip.indexing.wait_for(std::chrono::seconds(0)) != std::future_status::ready) return;
    auto capture = std::make_shared<LidarCaptureIndex>();
    std::call_once(capture->indexed, [&] { capture->scans = clip.indexing.get(); });
    const auto& scans = capture->scans;
    for (std::size_t i = 0; i < scans.size() && clip.frames.size() < 30; ++i) {
      const auto start = LidarInputStamp(scans.front());
      const auto stamp = LidarInputStamp(scans[i]);
      const double t = start > 0 && stamp >= start ? (stamp - start) / 1.e9 : i / clip.scan_rate;
      if (t >= 3.) break;
      if (!clip.times.empty() && t < clip.times.back() + .095) continue;
      auto& frame = clip.frames.emplace_back();
      frame.scan = scans[i].path;
      frame.capture = capture;
      frame.capture_index = i;
      clip.times.push_back(t);
    }
  }
  if (clip.frames.empty()) throw std::runtime_error("No sample in this interval.");
  if (clip.request) {
    auto decoded = clip.loader.Poll(*clip.request);
    if (!decoded) return;
    clip.request.reset();
    if (decoded->rgba.empty() && !decoded->scan) throw std::runtime_error("Cannot read preview frame.");
    clip.camera |= !decoded->rgba.empty();
    clip.cloud |= bool(decoded->scan);
    clip.images.push_back(Thumbnail(*decoded));
    if (clip.images.size() == clip.frames.size()) {
      clip.started = ImGui::GetTime();
      const double last = clip.times.back();
      clip.duration = std::min(3., last + last / std::max<std::size_t>(1, clip.times.size() - 1));
    }
  }
  if (clip.images.size() == clip.frames.size()) return;
  const auto& frame = clip.frames[clip.images.size()];
  auto camera = std::find_if(frame.cameras.begin(), frame.cameras.end(), [](const auto& c) {
    return (c.channel == "front" || c.channel == "CAM_FRONT" || c.channel == "ring_front_center" ||
            c.channel == "image_02" || c.channel == "front_center") && HasDrivingCameraImage(c);
  });
  if (camera == frame.cameras.end())
    camera = std::find_if(frame.cameras.begin(), frame.cameras.end(), HasDrivingCameraImage);
  CameraFrameExtras extras;
  if (HasDrivingScan(frame)) extras.capture = frame;
  clip.request = clip.loader.Request(camera == frame.cameras.end() ? fs::path{} : camera->image, {}, {}, {},
                                     CameraImageResolution::Playback, {}, CameraPointOverlay::CaptureAligned, std::move(extras));
}

void Play(Clip& clip)
{
  const double elapsed = !clip.duration ? 0. : clip.playing ?
      std::fmod(ImGui::GetTime() - clip.started, clip.duration) : clip.paused;
  const int i = std::max(0, int(std::upper_bound(clip.times.begin(), clip.times.end(), elapsed) - clip.times.begin()) - 1);
  if (i != clip.uploaded) {
    if (!clip.renderer) clip.renderer = studio::render::CreateOpenGLRenderer();
    const auto& frame = clip.images.at(i);
    clip.texture = clip.renderer->UploadImage({frame.datastart, frame.dataend}, frame.cols, frame.rows);
    clip.uploaded = i;
  }
  const float w = ImGui::GetContentRegionAvail().x;
  ImGui::Image(ImTextureID(clip.texture.handle), {w, w * clip.texture.height / clip.texture.width});
  if (clip.duration) {
    ImGui::ProgressBar(float(elapsed / clip.duration), {-1.f, 3.f}, "");
    if (ImGui::SmallButton(clip.playing ? "Pause" : "Play")) {
      clip.paused = elapsed;
      clip.started = ImGui::GetTime() - elapsed;
      clip.playing = !clip.playing;
    }
    ImGui::SameLine();
    ImGui::TextDisabled("%.1f s loop", clip.duration);
  } else ImGui::TextDisabled("Single frame");
  ImGui::SameLine();
  ImGui::TextDisabled("· %s", clip.camera ? (clip.cloud ? "Camera + LiDAR" : "Camera") : "LiDAR");
}
}  // namespace

void DrawDatasetPreview(const DatasetAction& action, const fs::path& datasets)
{
  const auto& row = action.row;
  if (!CanSample(row)) {
    ImGui::TextDisabled("Preview available after download");
    return;
  }
  const auto key = action.local ? action.local->recording->manifest.u8string() + "/" + action.local->scene : row.source;
  if (!preview || preview->key != key) {
    if (!ImGui::SmallButton("Preview")) {
      ImGui::SetItemTooltip("%s", row.Available() ? "Play a short loop from this recording." :
                            "Load a sample only (up to 32 MB).");
      return;
    }
    ReleaseDatasetPreview();
    preview = std::make_unique<Clip>();
    preview->key = key;
    try { Begin(*preview, action, datasets); }
    catch (const std::exception& e) { preview->error = e.what(); }
  }
  auto& clip = *preview;
  clip.visible_frame = ImGui::GetFrameCount();
  if (clip.error.empty()) try {
    Load(clip);
    if (!clip.images.empty() && clip.images.size() == clip.frames.size()) Play(clip);
    else if (clip.job.Running()) ImGui::TextDisabled("Loading sample…");
    else if (clip.indexing.valid()) ImGui::TextDisabled("Reading scans…");
    else ImGui::TextDisabled("Preparing preview…  %zu / %zu", clip.images.size(), clip.frames.size());
  } catch (const std::exception& e) { clip.error = e.what(); }
  if (!clip.error.empty()) ImGui::TextWrapped("%s", clip.error.c_str());
  else if (ImGui::GetContentRegionAvail().x > ImGui::GetItemRectMax().x - ImGui::GetWindowPos().x +
           4.f * ImGui::GetFontSize()) ImGui::SameLine();
  if (ImGui::SmallButton(clip.job.Running() ? "Stop" : "Hide")) clip.visible_frame = -1;
}

void PollDatasetPreview()
{
  if (preview && preview->visible_frame != ImGui::GetFrameCount()) ReleaseDatasetPreview();
}

void ReleaseDatasetPreview()
{
  if (!preview) return;
  preview->job.Cancel();
  preview->loader.Cancel();
  const auto folder = preview->folder;
  preview.reset();
  if (!folder.empty()) {
    std::error_code error;
    fs::remove_all(folder, error);
  }
}
}
