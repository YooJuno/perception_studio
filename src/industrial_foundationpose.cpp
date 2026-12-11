#include "industrial_model_io.hpp"
#include "industrial_segmentation.hpp"

#include <opencv2/imgcodecs.hpp>

#include <chrono>

namespace perception::industrial {
namespace {
std::filesystem::path ModelDirectory()
{
  const auto cache = IndustrialCache();
  return cache.empty() ? cache : cache / "foundationpose";
}

}

bool FoundationPoseInstalled()
{
  const auto directory = ModelDirectory();
  std::error_code error;
  return !directory.empty() && std::filesystem::is_regular_file(directory / "SOURCE.json", error) &&
    std::filesystem::is_regular_file(ModelRuntimePython(directory), error) &&
    std::filesystem::file_size(directory / "refine_net.onnx", error) == 68'170'193 &&
    std::filesystem::file_size(directory / "score_net.onnx", error) == 63'903'466;
}

namespace {
Json RunFoundationPose(Json config, const cv::Mat& mask)
{
  if (!FoundationPoseInstalled()) throw std::runtime_error("Install FoundationPose in 3D Machine Vision");
  const auto directory = ModelDirectory();
  const auto worker = std::filesystem::u8path(PERCEPTION_INDUSTRIAL_TOOLS) / "python/foundationpose_worker.py";
  std::vector<unsigned char> mask_png;
  if (!cv::imencode(".png", mask, mask_png) || mask_png.size() > 16'000'000) {
    throw std::runtime_error("Cannot encode the selected FoundationPose mask");
  }
  config["mask_png_bytes"] = mask_png.size();
  studio::runtime::ModelProcess process;
  process.Open(ModelRuntimePython(directory), {"-B", "-u", worker, directory}, directory / "worker.log");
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
