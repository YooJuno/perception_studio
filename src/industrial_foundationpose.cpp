#include "industrial_model_io.hpp"
#include "perception/runtime_paths.hpp"
#include "industrial_segmentation.hpp"

#include <opencv2/imgcodecs.hpp>

#include <chrono>
#include <atomic>

namespace perception::industrial {
namespace {
std::atomic<bool> nvidia_backend{false};
std::filesystem::path ModelDirectory()
{
  const auto cache = IndustrialCache();
  return cache.empty() ? cache : cache / (nvidia_backend ? "foundationpose-nvidia" : "foundationpose");
}

}

void SetFoundationPoseBackend(std::string_view backend)
{
  if (backend != "onnx-cpu" && backend != "nvidia-cuda") throw std::runtime_error("Select onnx-cpu or nvidia-cuda");
  nvidia_backend = backend == "nvidia-cuda";
}

bool NvidiaFoundationPoseSelected() { return nvidia_backend; }

bool FoundationPoseInstalled()
{
  const auto directory = ModelDirectory();
  std::error_code error;
  if (nvidia_backend) return !directory.empty() && std::filesystem::is_regular_file(directory / "RUNTIME.json", error);
  return !directory.empty() && std::filesystem::is_regular_file(directory / "SOURCE.json", error) &&
    std::filesystem::is_regular_file(ModelRuntimePython(directory), error) &&
    std::filesystem::file_size(directory / "refine_net.onnx", error) == 68'170'193 &&
    std::filesystem::file_size(directory / "score_net.onnx", error) == 63'903'466;
}

namespace {
Json RunFoundationPose(Json config, const cv::Mat& mask)
{
  if (!FoundationPoseInstalled()) throw std::runtime_error(nvidia_backend ?
    "Connect NVIDIA FoundationPose in Calibration and pose > Set up CUDA, or select ONNX CPU" :
    "Install FoundationPose from 3D Machine Vision > Downloads");
  const auto directory = ModelDirectory();
  const auto worker = perception::ToolsDirectory() / "industrial" /
    (nvidia_backend ? "python/foundationpose_nvidia.py" : "python/foundationpose_worker.py");
  std::vector<unsigned char> mask_png;
  if (!cv::imencode(".png", mask, mask_png) || mask_png.size() > 16'000'000) {
    throw std::runtime_error("Cannot encode the selected FoundationPose mask");
  }
  config["mask_png_bytes"] = mask_png.size();
  studio::runtime::ModelProcess process;
  const auto python = nvidia_backend ? std::filesystem::u8path(ReadJson(directory / "RUNTIME.json").at("python").get<std::string>()) :
                                      ModelRuntimePython(directory);
  process.Open(python, {"-B", "-u", worker, directory}, directory / "worker.log");
#ifndef _WIN32
  process.SetDeadline(std::chrono::seconds(240));
#endif
  SendModelJson(process, config);
  process.Write(mask_png.data(), mask_png.size());
  return ReceiveModelJson(process);
}
}

ObjectFit EstimateFoundationPose(const Json& config, const std::filesystem::path& root, const DepthInput& depth,
                                const cv::Mat& mask)
{
  if (!config.contains("color")) throw std::runtime_error("FoundationPose requires registered color or monochrome and depth");
  if (mask.size() != depth.metres.size() || mask.type() != CV_8UC1 || !cv::countNonZero(mask)) {
    throw std::runtime_error("FoundationPose needs a nonempty mask on the depth image");
  }
  Json inputs;
  for (const auto* key : {"camera_matrix", "depth_scale_m", "model_scale_m"}) inputs[key] = config.at(key);
  for (const auto* key : {"color", "depth", "model"}) inputs[key] = Asset(root, config.at(key)).u8string();
  inputs["mask_source"] = config.contains("mask") ? "annotated_or_supplied" : "selected_automatic_mask";
  // Pass the exact same decoded mask to the estimator and the point-cloud preview.
  auto inference = RunFoundationPose(std::move(inputs), mask);
  const auto pose = ReadPose(inference.at("T_camera_object"), "FoundationPose pose");
  auto fit = ShowDepthPose(config, root, depth, mask, pose);
  inference.erase("T_camera_object");
  inference["method"] = "foundationpose";
  fit.result.report["inference"] = std::move(inference);
  return fit;
}
}
