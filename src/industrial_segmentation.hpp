#pragma once

#include "industrial_image.hpp"

#include <string_view>

namespace perception::industrial {

enum class MaskMethod { Depth, EfficientSam, Sam21, MetaSam21 };

struct DepthInput {
  cv::Mat metres;
  Eigen::Matrix3f pixel_to_ray;
};

struct CandidateMask {
  cv::Rect bounds;
  cv::Mat pixels;
  int area{};
  std::optional<double> predicted_iou{};
  std::optional<double> depth_diameter_m{};
  int detached_pixels_removed{};
};

struct SegmentedFrame {
  DepthInput depth;
  cv::Mat color;
  std::vector<CandidateMask> candidates;
  Json details;
};

DepthInput ReadDepth(const Json& config, const std::filesystem::path& root);
SegmentedFrame SegmentDepth(DepthInput depth, cv::Mat color = {});
SegmentedFrame SegmentBop(const Dataset& dataset, std::size_t view, int image, MaskMethod method);
SegmentedFrame PromptBop(const Dataset& dataset, std::size_t view, int image, MaskMethod method,
                         std::optional<cv::Point> point = {}, std::optional<int> model = {});
void RefineMasks(SegmentedFrame& frame, MaskMethod method);
void PromptMasks(SegmentedFrame& frame, MaskMethod method, cv::Point point, std::optional<double> cad_diameter_m);
bool SupportsPointPrompts(MaskMethod method);
std::filesystem::path IndustrialCache();
std::filesystem::path MaskModelDirectory(MaskMethod method);
bool MaskModelInstalled(MaskMethod method);
const char* MaskMethodId(MaskMethod method);
MaskMethod ParseMaskMethod(std::string_view name);
cv::Mat ExpandMask(const CandidateMask& candidate, const cv::Size& size);
std::optional<std::size_t> CandidateAtPixel(const SegmentedFrame& frame, cv::Point pixel);
double MaskIoU(const cv::Mat& a, const cv::Mat& b);
Json DescribeMasks(const SegmentedFrame& frame);
ObjectFit FitDepthObject(const Json& config, const std::filesystem::path& root, const DepthInput& depth,
                         const cv::Mat& mask);
Result FitBopCandidate(const Dataset& dataset, std::size_t view, int image, int model,
                       const SegmentedFrame& frame, std::size_t candidate);
Result CompareBop(const Dataset& dataset, std::size_t view, int image, int instance,
                  const SegmentedFrame& frame);
bool FoundationPoseInstalled();
void SetFoundationPoseBackend(std::string_view backend);
bool NvidiaFoundationPoseSelected();
ObjectFit EstimateFoundationPose(const Json& config, const std::filesystem::path& root, const DepthInput& depth,
                                const cv::Mat& mask);
Result CompareFoundationPose(const Dataset& dataset, std::size_t view, int image, int instance);
Json XyzBopCapture(const Dataset& dataset, std::size_t index, int image, int instance);
Result CompareFoundationPoseCandidate(const Dataset& dataset, std::size_t view, int image, int model,
                                      const SegmentedFrame& frame, std::optional<std::size_t> candidate,
                                      std::optional<int> reference = {});
std::vector<int> BopModels(const Dataset& dataset);

Pose BopInputPose(const Eigen::Matrix3d& basis, const Eigen::Vector3d& position_mm);

struct BopPrediction {
  Pose camera_from_object;
  double score{};
  double seconds{};
};
std::vector<BopPrediction> BopPredictions(const std::filesystem::path& file, int scene, int image, int object);
ObjectFit ShowDepthPose(const Json& config, const std::filesystem::path& root, const DepthInput& depth,
                        const cv::Mat& mask, const Pose& pose);
void RecordObservation(Result& result, const Json& config, const std::filesystem::path& root,
                       const DepthInput& depth, const cv::Mat& mask);
Result ReviewBopPrediction(const Dataset& dataset, std::size_t view, int image, int instance,
                           const std::filesystem::path& file, std::size_t rank);

}
