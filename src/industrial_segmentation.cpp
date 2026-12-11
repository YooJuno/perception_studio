#include "industrial_segmentation.hpp"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#if CV_VERSION_MAJOR >= 5
#include <opencv2/geometry/2d.hpp>
#endif
#include <pcl/sample_consensus/ransac.h>
#include <pcl/sample_consensus/sac_model_plane.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <stdexcept>

namespace perception::industrial {
namespace {
using Cloud = pcl::PointCloud<pcl::PointXYZ>;
constexpr float kSupportDistance = .002f;
constexpr int kMaxCandidates = 24;
constexpr std::size_t kMaxPixels = 12'000'000;

std::optional<Eigen::Vector4f> SupportPlane(const DepthInput& input)
{
  const auto& depth = input.metres;
  const int stride = std::max(1, static_cast<int>(std::ceil(std::sqrt(depth.total() / 8500.))));
  auto sample = pcl::make_shared<Cloud>();
  std::vector<cv::Point> positions;
  for (int y = 0; y < depth.rows; y += stride) {
    const auto* row = depth.ptr<float>(y);
    for (int x = 0; x < depth.cols; x += stride) {
      if (row[x] <= 0) continue;
      const Eigen::Vector3f p = row[x] * (input.pixel_to_ray * Eigen::Vector3f(x, y, 1));
      sample->emplace_back(p.x(), p.y(), p.z());
      positions.emplace_back(x, y);
    }
  }
  if (sample->size() < 32) return {};
  const auto model = pcl::make_shared<pcl::SampleConsensusModelPlane<pcl::PointXYZ>>(sample);
  pcl::RandomSampleConsensus<pcl::PointXYZ> ransac(model, kSupportDistance);
  ransac.setMaxIterations(260);
  if (!ransac.computeModel()) return {};
  pcl::Indices inliers;
  ransac.getInliers(inliers);
  if (inliers.size() * 5 < sample->size()) return {};

  std::vector<cv::Point> support_pixels;
  support_pixels.reserve(inliers.size());
  for (const auto index : inliers) support_pixels.push_back(positions[index]);
  const auto bounds = cv::boundingRect(support_pixels);
  if (bounds.width < depth.cols * .35 || bounds.height < depth.rows * .30) return {};

  Eigen::VectorXf coefficients, refined;
  ransac.getModelCoefficients(coefficients);
  model->optimizeModelCoefficients(inliers, coefficients, refined);
  if (refined.size() != 4 || !refined.allFinite() || refined.head<3>().norm() <= 0) return {};
  Eigen::Vector4f plane = refined / refined.head<3>().norm();
  if (plane.w() < 0) plane = -plane;
  return plane;
}

cv::Mat Foreground(const DepthInput& input, const std::optional<Eigen::Vector4f>& plane)
{
  const auto& depth = input.metres;
  cv::Mat foreground = depth > 0;
  if (!plane) return foreground;
  const Eigen::Vector3f per_pixel = input.pixel_to_ray.transpose() * plane->head<3>();
  for (int y = 0; y < depth.rows; ++y) {
    auto* active = foreground.ptr<unsigned char>(y);
    const auto* row = depth.ptr<float>(y);
    for (int x = 0; x < depth.cols; ++x) {
      const float distance = row[x] * (per_pixel.x()*x + per_pixel.y()*y + per_pixel.z()) + plane->w();
      if (distance <= kSupportDistance) active[x] = 0;
    }
  }
  return foreground;
}

std::vector<CandidateMask> Components(const DepthInput& input, cv::Mat foreground)
{
  const auto& depth = input.metres;
  std::vector<CandidateMask> masks;
  std::vector<cv::Point> queue;
  const int min_area = std::max(55, static_cast<int>(depth.total() / 25000));
  const int max_area = static_cast<int>(depth.total() * .58);
  const cv::Point neighbors[]{{1,0}, {-1,0}, {0,1}, {0,-1}};
  for (int y = 0; y < depth.rows; ++y) {
    for (int x = 0; x < depth.cols; ++x) {
      if (!foreground.at<unsigned char>(y,x)) continue;
      queue.clear();
      queue.emplace_back(x, y);
      foreground.at<unsigned char>(y,x) = 0;
      for (std::size_t i = 0; i < queue.size(); ++i) {
        const auto p = queue[i];
        const float z = depth.at<float>(p);
        const float jump = std::clamp(.004f * z * z, .004f, .018f);
        for (const auto& delta : neighbors) {
          const auto q = p + delta;
          if (q.x < 0 || q.y < 0 || q.x >= depth.cols || q.y >= depth.rows) continue;
          auto& active = foreground.at<unsigned char>(q);
          if (!active || std::abs(depth.at<float>(q) - z) > jump) continue;
          queue.push_back(q);
          active = 0;
        }
      }
      const int area = static_cast<int>(queue.size());
      if (area < min_area || area > max_area) continue;
      const auto bounds = cv::boundingRect(queue);
      if (bounds.width < 4 || bounds.height < 4) continue;
      // A component joining multiple image edges usually belongs to the backdrop.
      const int borders = (bounds.x == 0) + (bounds.y == 0) + (bounds.br().x == depth.cols) +
                          (bounds.br().y == depth.rows);
      if (borders >= 2 && area > static_cast<int>(depth.total() / 12)) continue;
      cv::Mat mask(bounds.size(), CV_8U, cv::Scalar(0));
      for (const auto& point : queue) mask.at<unsigned char>(point - bounds.tl()) = 255;
      masks.push_back({bounds, std::move(mask), area});
    }
  }
  std::stable_sort(masks.begin(), masks.end(), [](const auto& a, const auto& b) { return a.area > b.area; });
  if (masks.size() > kMaxCandidates) masks.resize(kMaxCandidates);
  return masks;
}
}

DepthInput ReadDepth(const Json& config, const std::filesystem::path& root)
{
  const auto raw = ReadImage(Asset(root, config.at("depth")), cv::IMREAD_UNCHANGED);
  if (raw.total() > kMaxPixels || (raw.type() != CV_16UC1 && raw.type() != CV_32FC1)) {
    throw std::runtime_error("Use a 16-bit or float depth image of up to 12 megapixels");
  }
  DepthInput input;
  const auto inverse = Intrinsics(config.at("camera_matrix")).inverse().eval();
  input.pixel_to_ray = inverse.cast<float>();
  if (!input.pixel_to_ray.allFinite()) throw std::runtime_error("Invalid depth camera transform");
  raw.convertTo(input.metres, CV_32F, Positive(config.at("depth_scale_m"), "depth_scale_m"));
  for (auto pixel = input.metres.begin<float>(); pixel != input.metres.end<float>(); ++pixel) {
    if (!std::isfinite(*pixel) || *pixel <= 0) *pixel = 0;
  }
  return input;
}

SegmentedFrame SegmentDepth(DepthInput depth, cv::Mat color)
{
  if (!color.empty() && (color.type() != CV_8UC3 || color.size() != depth.metres.size())) {
    throw std::runtime_error("RGB and depth must be registered at the same resolution");
  }
  const auto plane = SupportPlane(depth);
  auto candidates = Components(depth, Foreground(depth, plane));
  Json details{{"method", MaskMethodId(MaskMethod::Depth)}, {"support_plane_removed", plane.has_value()}};
  return {std::move(depth), std::move(color), std::move(candidates), std::move(details)};
}

cv::Mat ExpandMask(const CandidateMask& candidate, const cv::Size& size)
{
  cv::Mat full(size, CV_8U, cv::Scalar(0));
  candidate.pixels.copyTo(full(candidate.bounds));
  return full;
}

std::optional<std::size_t> CandidateAtPixel(const SegmentedFrame& frame, cv::Point pixel)
{
  // Let a user reach later components when their masks overlap the larger ones.
  for (std::size_t end = frame.candidates.size(); end > 0; --end) {
    const auto& candidate = frame.candidates[end - 1];
    if (candidate.bounds.contains(pixel) && candidate.pixels.at<unsigned char>(pixel - candidate.bounds.tl())) {
      return end - 1;
    }
  }
  return std::nullopt;
}

double MaskIoU(const cv::Mat& a, const cv::Mat& b)
{
  if (a.size() != b.size() || a.type() != CV_8UC1 || b.type() != CV_8UC1) {
    throw std::runtime_error("Mask dimensions must match registered depth");
  }
  cv::Mat intersection, combined;
  cv::bitwise_and(a, b, intersection);
  cv::bitwise_or(a, b, combined);
  const int area = cv::countNonZero(combined);
  return area ? static_cast<double>(cv::countNonZero(intersection)) / area : 0.;
}

Json DescribeMasks(const SegmentedFrame& frame)
{
  Json report = frame.details;
  auto& items = report["candidates"] = Json::array();
  for (std::size_t i = 0; i < frame.candidates.size(); ++i) {
    const auto& c = frame.candidates[i];
    items.push_back({{"candidate", i}, {"pixels", c.area},
                     {"bbox_xywh", {c.bounds.x, c.bounds.y, c.bounds.width, c.bounds.height}}});
    if (c.predicted_iou) items.back()["predicted_iou"] = *c.predicted_iou;
    if (c.depth_diameter_m) items.back()["depth_diameter_m"] = *c.depth_diameter_m;
    if (c.detached_pixels_removed) items.back()["detached_pixels_removed"] = c.detached_pixels_removed;
  }
  return report;
}

const char* MaskMethodId(MaskMethod method)
{
  switch (method) {
    case MaskMethod::Depth: return "depth";
    case MaskMethod::EfficientSam: return "efficient-sam";
    case MaskMethod::Sam21: return "sam2.1-tiny";
    case MaskMethod::MetaSam21: return "sam2.1-meta-tiny";
  }
  throw std::runtime_error("Unknown mask method");
}

MaskMethod ParseMaskMethod(std::string_view name)
{
  if (name == MaskMethodId(MaskMethod::Depth)) return MaskMethod::Depth;
  if (name == MaskMethodId(MaskMethod::EfficientSam)) return MaskMethod::EfficientSam;
  if (name == MaskMethodId(MaskMethod::Sam21)) return MaskMethod::Sam21;
  if (name == MaskMethodId(MaskMethod::MetaSam21)) return MaskMethod::MetaSam21;
  throw std::runtime_error("Choose depth, efficient-sam, sam2.1-tiny or sam2.1-meta-tiny for segmentation");
}

bool SupportsPointPrompts(MaskMethod method)
{
  return method == MaskMethod::Sam21 || method == MaskMethod::MetaSam21;
}

std::filesystem::path IndustrialCache()
{
#ifdef _WIN32
  const auto* data = _wgetenv(L"LOCALAPPDATA");
  return data ? std::filesystem::path(data) / L"Perception Studio/datasets/industrial" : std::filesystem::path{};
#else
  const auto* home = std::getenv("HOME");
  if (!home) return {};
#ifdef __APPLE__
  return std::filesystem::path(home) / "Library/Application Support/Perception Studio/datasets/industrial";
#else
  return std::filesystem::path(home) / ".local/share/perception-studio/datasets/industrial";
#endif
#endif
}

std::filesystem::path MaskModelDirectory(MaskMethod method)
{
  const auto cache = IndustrialCache();
  if (cache.empty()) return {};
  return cache / MaskMethodId(method);
}

bool MaskModelInstalled(MaskMethod method)
{
  if (method == MaskMethod::Depth) return true;
  const auto directory = MaskModelDirectory(method);
  if (directory.empty()) return false;
  if (method == MaskMethod::EfficientSam) return std::filesystem::is_regular_file(directory / "efficientsam_ti.onnx");
  if (method == MaskMethod::MetaSam21) {
    std::error_code error;
    return std::filesystem::is_regular_file(directory / "SOURCE.json", error) &&
           std::filesystem::is_regular_file(ModelRuntimePython(directory), error) &&
           std::filesystem::file_size(directory / "sam2-source.zip", error) == 55'952'852 &&
           std::filesystem::file_size(directory / "sam2.1_hiera_tiny.pt", error) == 156'008'466;
  }
  const char* files[]{"vision_encoder_quantized.onnx", "vision_encoder_quantized.onnx_data",
                     "prompt_encoder_mask_decoder_quantized.onnx", "prompt_encoder_mask_decoder_quantized.onnx_data"};
  return std::all_of(std::begin(files), std::end(files), [&](const char* file) {
    return std::filesystem::is_regular_file(directory / file);
  });
}
}
