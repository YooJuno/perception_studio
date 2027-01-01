#include "driving_camera_tools.hpp"

#include "driving_data_catalog.hpp"
#include "model_process.hpp"
#include "perception/runtime_paths.hpp"
#include "perception/workspace.hpp"

#include <Eigen/LU>
#include <lidar_viewer/platform.hpp>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>

namespace perception {
namespace {
namespace fs = std::filesystem;
using Json = nlohmann::json;
constexpr const char* ToolNames[]{"Original", "2D detection", "Person segmentation", "Optical flow",
                                  "Image quality", "Stereo depth"};

const SessionCamera* PreviousView(const SessionFrame* previous, const SessionCamera& camera)
{
  if (!previous) return nullptr;
  for (const auto& view : previous->cameras) {
    if (view.channel != camera.channel || view.image == camera.image || !HasDrivingCameraImage(view)) continue;
    if (view.timestamp_ns && camera.timestamp_ns && view.timestamp_domain == camera.timestamp_domain &&
        *view.timestamp_ns >= *camera.timestamp_ns) continue;
    return &view;
  }
  return nullptr;
}

const SessionCamera* StereoView(const SessionFrame& frame, const SessionCamera& left, Json& parameters)
{
  if (!left.geometry || !left.timestamp_ns || left.timestamp_domain.empty()) return nullptr;
  using Matrix = Eigen::Matrix<double, 4, 4, Eigen::RowMajor>;
  const auto& a = *left.geometry;
  const Eigen::Matrix4d source_from_left = Eigen::Map<const Matrix>(a.camera_from_lidar.data()).inverse();
  for (const auto& right : frame.cameras) {
    if (&right == &left || !right.geometry || !right.timestamp_ns || right.timestamp_domain != left.timestamp_domain ||
        std::abs(*right.timestamp_ns - *left.timestamp_ns) > 10'000'000 || !HasDrivingCameraImage(right)) continue;
    const auto& b = *right.geometry;
    const Eigen::Matrix4d relative = Eigen::Map<const Matrix>(b.camera_from_lidar.data()) * source_from_left;
    const double baseline = -relative(0,3);
    if (a.image_size != b.image_size || baseline < .04 || baseline > 2. ||
        !relative.topLeftCorner<3,3>().isApprox(Eigen::Matrix3d::Identity(), .001) ||
        std::hypot(relative(1,3), relative(2,3)) > .003 ||
        std::abs(a.intrinsics[0] - b.intrinsics[0]) > .02 * a.intrinsics[0] ||
        std::abs(a.intrinsics[5] - b.intrinsics[5]) > 1.) continue;
    parameters = {{"fx",a.intrinsics[0]}, {"baseline_m",baseline}, {"cx_left",a.intrinsics[2]}, {"cx_right",b.intrinsics[2]}};
    return &right;
  }
  return nullptr;
}
}

struct DrivingCameraTools::Worker {
  studio::runtime::ModelProcess process;
  bool started{};

  Result Run(const Json& request)
  {
    try {
      if (!started) {
        auto resources = ToolsDirectory().parent_path() / "python";
        if (!fs::is_regular_file(resources / "studio_worker.py"))
          resources = ToolsDirectory().parent_path() / "modules/vision/python";
        const auto log_directory = fs::temp_directory_path();
        process.Open(PythonExecutable(), {"-B", ToolsDirectory() / "vision_input_worker.py", resources},
                     log_directory / ("perception-scene-camera-" + std::to_string(lidar_viewer::ProcessId()) + ".log"));
        started = true;
      }
#ifndef _WIN32
      process.SetDeadline(std::chrono::seconds(request.value("op", "") == "install_model" ? 180 : 45));
#endif
      const auto encoded = request.dump();
      std::array<unsigned char,4> header{};
      for (unsigned i = 0; i < header.size(); ++i) header[i] = (encoded.size() >> (8*i)) & 255;
      process.Write(header.data(), header.size());
      process.Write(encoded.data(), encoded.size());
      process.Read(header.data(), header.size());
      std::size_t length = 0;
      for (unsigned i = 0; i < header.size(); ++i) length |= std::size_t(header[i]) << (8*i);
      if (!length || length > 16 * 1024 * 1024) throw std::runtime_error("Invalid camera worker response");
      std::string reply(length, '\0');
      process.Read(reply.data(), reply.size());
      Result result{Json::parse(reply), {}};
      const auto bytes = result.metadata.value("image_bytes", std::size_t{});
      if (bytes) {
        const int width = result.metadata.value("width", 0), height = result.metadata.value("height", 0);
        if (width < 1 || width > 1400 || height < 1 || height > 1400 || bytes != std::size_t(width)*height*4)
          throw std::runtime_error("Invalid processed image dimensions");
        result.pixels.resize(bytes);
        process.Read(result.pixels.data(), bytes);
      }
      return result;
    } catch (...) {
      process.Kill();
      process.Close();
      started = false;
      throw;
    }
  }
};

void DrivingCameraTools::Submit(Json request)
{
  if (!worker_) worker_ = std::make_shared<Worker>();
  pending_ = std::async(std::launch::async, [worker = worker_, request = std::move(request)] {
    return worker->Run(request);
  });
}

void DrivingCameraTools::Reset()
{
  tool_ = Tool::Original;
  submitted_ = result_ = {};
  processed_ = {};
}

bool DrivingCameraTools::DrawControls(const SessionFrame& frame, const SessionCamera& camera, const SessionFrame* previous)
{
  ImGui::TextUnformatted("Image processing");
  ImGui::SetNextItemWidth(-1.f);
  if (ImGui::BeginCombo("##SceneCameraTool", ToolNames[static_cast<int>(tool_)])) {
    Json stereo;
    const auto* reference = PreviousView(previous, camera);
    const auto* right = StereoView(frame, camera, stereo);
    for (int i = 0; i < int(std::size(ToolNames)); ++i) {
      if ((i == int(Tool::Flow) && !reference) || (i == int(Tool::Stereo) && !right)) continue;
      if (ImGui::Selectable(ToolNames[i], int(tool_) == i)) tool_ = static_cast<Tool>(i);
    }
    ImGui::EndCombo();
  }
  if (tool_ == Tool::Detection) {
    ImGui::SetNextItemWidth(-1.f);
    ImGui::Combo("##SceneCameraDetector", &detector_, "YOLOX-s\0NanoDet\0RF-DETR Seg Nano\0");
    ImGui::SetItemTooltip("Inspect detections from this camera image.");
  }
  return tool_ == Tool::Original;
}

bool DrivingCameraTools::Draw(const SessionFrame& frame, const SessionCamera& camera, const SessionFrame* previous,
                              studio::render::Renderer* renderer, const studio::render::Texture& original, ImageViewport& viewport)
{
  constexpr const char* views[]{"", "detection", "segmentation", "optical_flow", "image_quality", "stereo"};
  const auto* reference = (tool_ == Tool::Flow || tool_ == Tool::Quality) ? PreviousView(previous, camera) : nullptr;
  Json stereo;
  const auto* right = tool_ == Tool::Stereo ? StereoView(frame, camera, stereo) : nullptr;
  Json request;
  if (tool_ != Tool::Original) {
    request = {{"op","scene_camera"}, {"view",views[static_cast<int>(tool_)]}, {"current",camera.image.u8string()}};
    if (tool_ == Tool::Detection) {
      constexpr const char* detectors[]{"yolox_s", "nanodet", "rfdetr_boxes"};
      request["detector"] = detectors[detector_];
      if (detector_ == 2) request["detector_directory"] = lidar_viewer::UserConfigurationDirectory().u8string();
    }
    if (reference && (tool_ == Tool::Flow || tool_ == Tool::Quality)) request["previous"] = reference->image.u8string();
    if (right && tool_ == Tool::Stereo) {
      request["right"] = right->image.u8string();
      request["stereo"] = stereo;
    }
  }
  if (pending_.valid() && pending_.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
    try {
      auto ready = pending_.get();
      if (installing_ || request == submitted_) {
        result_ = std::move(ready.metadata);
        if (renderer && !ready.pixels.empty())
          processed_ = renderer->UploadImage(ready.pixels, result_.at("width").get<int>(), result_.at("height").get<int>(), 1);
        if (installing_ && result_.value("ok",false)) submitted_ = {};
      }
    } catch (const std::exception& error) {
      if (installing_ || request == submitted_) result_ = {{"error",error.what()}};
    }
    installing_ = false;
  }
  if (tool_ == Tool::Original) return false;
  if ((tool_ == Tool::Flow && !reference) || (tool_ == Tool::Stereo && !right)) {
    ImGui::TextDisabled("%s", tool_ == Tool::Flow ? "Optical flow needs the preceding image from this camera."
                                                  : "This frame has no calibrated, rectified stereo pair.");
    viewport.Draw(original, ImGui::GetContentRegionAvail());
    return true;
  }
  if (request != submitted_) {
    processed_ = {};
    if (!pending_.valid() && renderer) {
      submitted_ = request;
      result_ = {};
      Submit(request);
    }
  }
  if (pending_.valid()) ImGui::TextDisabled("%s", installing_ ? "Installing model…" : "Processing current image…");
  else if (result_.is_object() && !result_.empty()) {
    const auto model = result_.value("model_to_install", "");
    if (!model.empty() && ImGui::SmallButton("Install model")) {
      installing_ = true;
      Json install{{"op","install_model"},{"model",model}};
      if (model == "rfdetr_boxes") install["detector_directory"] = lidar_viewer::UserConfigurationDirectory().u8string();
      Submit(std::move(install));
    }
    const auto message = result_.value("error", result_.value("message", ""));
    if (!message.empty()) ImGui::TextWrapped("%s", message.c_str());
    const auto info = result_.value("info", Json::object());
    if (tool_ == Tool::Quality && info.contains("mean_luma"))
      ImGui::TextDisabled("Luma %.1f / 255  ·  Sharpness %.1f  ·  Dark %.1f%%  ·  Bright %.1f%%", info.at("mean_luma").get<double>(),
                         info.at("laplacian_variance").get<double>(), 100.*info.at("dark_fraction").get<double>(),
                         100.*info.at("bright_fraction").get<double>());
    if (tool_ == Tool::Segmentation && info.value("available", false)) ImGui::TextDisabled("Person mask · PPHumanSeg");
    if (tool_ == Tool::Detection && info.contains("count")) ImGui::TextDisabled("%d detections", info.at("count").get<int>());
    if (info.contains("error") && info.at("error").is_string()) ImGui::TextWrapped("%s", info.at("error").get_ref<const std::string&>().c_str());
  }
  const auto& display = processed_.handle && request == submitted_ ? processed_ : original;
  const auto source = camera.geometry ? std::optional<ImVec2>{ImVec2{float(camera.geometry->image_size[0]),
                                                                    float(camera.geometry->image_size[1])}} : std::nullopt;
  viewport.Draw(display, ImGui::GetContentRegionAvail(), ImGuiButtonFlags_MouseButtonLeft, source);
  return true;
}
}
