#include "industrial_segmentation.hpp"
#include "industrial_model_io.hpp"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#if CV_VERSION_MAJOR >= 5
#include <opencv2/geometry/2d.hpp>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <stdexcept>

namespace perception::industrial {
namespace {
std::filesystem::path Python()
{
#ifdef _WIN32
  if (const auto* configured = _wgetenv(L"VISION_STUDIO_PYTHON"); configured && *configured) return configured;
#else
  if (const auto* configured = std::getenv("VISION_STUDIO_PYTHON"); configured && *configured) return configured;
#endif
  return std::filesystem::u8path(PERCEPTION_PYTHON);
}

cv::Point SeedPoint(const CandidateMask& candidate)
{
  cv::Mat interior;
  cv::copyMakeBorder(candidate.pixels, interior, 1, 1, 1, 1, cv::BORDER_CONSTANT, cv::Scalar(0));
  cv::distanceTransform(interior, interior, cv::DIST_L2, cv::DIST_MASK_3);
  cv::Point pixel;
  cv::minMaxLoc(interior, nullptr, nullptr, nullptr, &pixel);
  return pixel + candidate.bounds.tl() - cv::Point(1, 1);
}

cv::Rect ReplyBounds(const Json& item, const cv::Size& image_size)
{
  const auto& bounds = item.at("bounds");
  const cv::Rect crop{bounds.at(0), bounds.at(1), bounds.at(2), bounds.at(3)};
  const cv::Rect image(0, 0, image_size.width, image_size.height);
  if (crop.empty() || (crop & image) != crop) throw std::runtime_error("Segmentation mask lies outside its input image");
  return crop;
}

cv::Mat ReadMask(studio::runtime::ModelProcess& process, std::size_t size, cv::Size expected)
{
  if (!size || size > 16'000'000) throw std::runtime_error("Invalid segmentation mask size");
  std::vector<unsigned char> payload(size);
  process.Read(payload.data(), size);
  auto mask = cv::imdecode(payload, cv::IMREAD_GRAYSCALE);
  if (mask.empty() || mask.size() != expected) throw std::runtime_error("Invalid segmentation mask");
  return mask;
}

Json RequestMasks(studio::runtime::ModelProcess& process, const cv::Mat& color, MaskMethod method, Json request)
{
  if (color.empty()) throw std::runtime_error("This mask model needs a registered color or monochrome image");
  if (!MaskModelInstalled(method)) throw std::runtime_error("Download this mask model in the 3D Machine Vision menu");
  std::vector<unsigned char> image;
  if (!cv::imencode(".png", color, image)) throw std::runtime_error("Cannot encode the segmentation image");
  request["image_bytes"] = image.size();
  const auto directory = MaskModelDirectory(method);
  const auto worker = std::filesystem::u8path(PERCEPTION_INDUSTRIAL_TOOLS) / "python/refine_masks.py";
  const auto python = method == MaskMethod::MetaSam21 ? ModelRuntimePython(directory) : Python();
  process.Open(python, {"-B", "-u", worker, MaskMethodId(method), directory}, directory / "worker.log");
#ifndef _WIN32
  process.SetDeadline(std::chrono::seconds(120));
#endif
  SendModelJson(process, request);
  process.Write(image.data(), image.size());
  return ReceiveModelJson(process);
}

void RemoveSmallDetachedRegions(CandidateMask& candidate, cv::Point point)
{
  if (!candidate.bounds.contains(point)) return;
  const auto seed = point - candidate.bounds.tl();
  if (!candidate.pixels.at<unsigned char>(seed)) return;

  // Preserve substantial detached regions, which can belong to a partly occluded object.
  auto connected = candidate.pixels.clone();
  cv::Rect extent;
  constexpr int marker = 128;
  const int area = cv::floodFill(connected, seed, cv::Scalar(marker), &extent, {}, {}, 8);
  if (area == candidate.area || area < .95 * candidate.area) return;

  candidate.detached_pixels_removed = candidate.area - area;
  candidate.bounds = cv::Rect(candidate.bounds.tl() + extent.tl(), extent.size());
  candidate.pixels = connected(extent) == marker;
  candidate.area = area;
}

std::optional<double> DepthDiameter(const DepthInput& depth, const CandidateMask& candidate)
{
  std::vector<Eigen::Vector3f> points;
  const int stride = std::max(1, candidate.area / 2048);
  int valid = 0;
  for (int row = 0; row < candidate.pixels.rows; ++row) {
    const int y = row + candidate.bounds.y;
    const auto* mask = candidate.pixels.ptr<unsigned char>(row);
    const auto* z = depth.metres.ptr<float>(y) + candidate.bounds.x;
    for (int col = 0; col < candidate.pixels.cols; ++col) {
      if (!mask[col] || z[col] <= 0) continue;
      if (valid++ % stride != 0) continue;
      const auto x = col + candidate.bounds.x;
      points.push_back(z[col] * (depth.pixel_to_ray * Eigen::Vector3f(x, y, 1)));
    }
  }
  if (points.size() < 4) return {};
  std::vector<float> projected(points.size());
  const auto trim = (points.size() - 1) / 50;
  double diameter = 0.;
  // Measure trimmed spans on the axes and diagonals of a unit cube.
  for (int x = 0; x <= 1; ++x) {
    for (int y = x ? -1 : 0; y <= 1; ++y) {
      for (int z = x || y ? -1 : 1; z <= 1; ++z) {
        const Eigen::Vector3f direction = Eigen::Vector3f(x, y, z).normalized();
        std::transform(points.begin(), points.end(), projected.begin(), [&](const auto& p) { return p.dot(direction); });
        auto low = projected.begin() + trim;
        auto high = projected.end() - 1 - trim;
        std::nth_element(projected.begin(), low, projected.end());
        std::nth_element(low + 1, high, projected.end());
        diameter = std::max(diameter, static_cast<double>(*high - *low));
      }
    }
  }
  return diameter > 0 && std::isfinite(diameter) ? std::optional<double>{diameter} : std::nullopt;
}

void AddDiscovered(SegmentedFrame& frame, const Json& reply, studio::runtime::ModelProcess& process)
{
  if (!reply.is_array() || reply.size() > 16) throw std::runtime_error("Invalid discovered mask count");
  int added = 0;
  for (const auto& item : reply) {
    const auto bounds = ReplyBounds(item, frame.depth.metres.size());
    const auto& sizes = item.at("mask_bytes");
    if (!sizes.is_array() || sizes.size() != 1) throw std::runtime_error("Invalid discovered mask reply");
    auto mask = ReadMask(process, sizes[0].get<std::size_t>(), bounds.size());
    const int area = cv::countNonZero(mask);
    cv::Mat valid;
    cv::bitwise_and(mask, frame.depth.metres(bounds) > 0, valid);
    if (cv::countNonZero(valid) < std::max(55, area / 6)) continue;
    const bool duplicate = std::any_of(frame.candidates.begin(), frame.candidates.end(), [&](const auto& existing) {
      const auto common = bounds & existing.bounds;
      if (common.empty()) return false;
      cv::Mat intersection;
      cv::bitwise_and(mask(cv::Rect(common.tl()-bounds.tl(), common.size())),
                      existing.pixels(cv::Rect(common.tl()-existing.bounds.tl(), common.size())), intersection);
      const int count = cv::countNonZero(intersection);
      return count > .62 * (area + existing.area - count);
    });
    if (!duplicate && frame.candidates.size() < 32) {
      frame.candidates.push_back({bounds, std::move(mask), area});
      ++added;
    }
  }
  frame.details["image_proposals_added"] = added;
}

bool UpdateCandidate(CandidateMask& candidate, const Json& item, studio::runtime::ModelProcess& process,
                     const cv::Size& image_size)
{
  const auto crop = ReplyBounds(item, image_size);
  if ((crop & candidate.bounds) != candidate.bounds) throw std::runtime_error("Refinement does not cover its input mask");
  cv::Mat geometry(crop.size(), CV_8U, cv::Scalar(0));
  candidate.pixels.copyTo(geometry(cv::Rect(candidate.bounds.tl() - crop.tl(), candidate.bounds.size())));
  const auto seed = SeedPoint(candidate) - crop.tl();
  cv::Mat best;
  double best_iou = .32;
  const auto& sizes = item.at("mask_bytes");
  if (!sizes.is_array() || sizes.empty() || sizes.size() > 3) throw std::runtime_error("Invalid mask reply count");
  for (const auto& bytes : sizes) {
    auto mask = ReadMask(process, bytes.get<std::size_t>(), crop.size());
    if (!mask.at<unsigned char>(seed)) continue;
    const auto area = cv::countNonZero(mask);
    if (area < candidate.area * .45 || area > candidate.area * 2.5) continue;
    const auto iou = MaskIoU(mask, geometry);
    if (iou <= best_iou) continue;
    best_iou = iou;
    best = std::move(mask);
  }
  if (best.empty()) return false;
  const auto extent = cv::boundingRect(best);
  candidate = {cv::Rect(extent.tl() + crop.tl(), extent.size()), best(extent).clone(), cv::countNonZero(best)};
  return true;
}
}

void RefineMasks(SegmentedFrame& frame, MaskMethod method)
{
  if (frame.color.empty()) throw std::runtime_error("This mask model needs a registered color or monochrome image");
  if (!MaskModelInstalled(method)) throw std::runtime_error("Download this mask model in the 3D Machine Vision menu");
  const bool sam = SupportsPointPrompts(method);
  const auto count = std::min<std::size_t>(frame.candidates.size(), sam ? 12 : 8);
  const bool discover = sam && !frame.details.value("support_plane_removed", false);
  frame.details["method"] = MaskMethodId(method);
  frame.details["refined_masks"] = 0;
  frame.details["proposed_to_model"] = count;
  if (!count && !discover) return;

  Json request{{"proposals", Json::array()}, {"discover", discover}};
  for (std::size_t i = 0; i < count; ++i) {
    const auto& c = frame.candidates[i];
    const auto seed = SeedPoint(c);
    request["proposals"].push_back({{"bounds", {c.bounds.x, c.bounds.y, c.bounds.width, c.bounds.height}},
                                     {"seed", {seed.x, seed.y}}});
  }
  studio::runtime::ModelProcess process;
  const auto reply = RequestMasks(process, frame.color, method, std::move(request));
  frame.details["provenance"] = reply.at("provenance");
  frame.details["worker_ms"] = reply.at("worker_ms");
  const auto& candidates = reply.at("candidates");
  if (candidates.size() != count) throw std::runtime_error("Model reply did not match the proposal count");
  int updated = 0;
  for (std::size_t i = 0; i < count; ++i) {
    if (UpdateCandidate(frame.candidates[i], candidates.at(i), process, frame.depth.metres.size())) ++updated;
  }
  frame.details["refined_masks"] = updated;
  if (discover) AddDiscovered(frame, reply.at("discovered"), process);
}

void PromptMasks(SegmentedFrame& frame, MaskMethod method, cv::Point point, std::optional<double> cad_diameter_m)
{
  const auto size = frame.depth.metres.size();
  if (!cv::Rect({0, 0}, size).contains(point)) throw std::runtime_error("Prompt pixel is outside the image");
  studio::runtime::ModelProcess process;
  if (!SupportsPointPrompts(method)) throw std::runtime_error("Point prompts need a SAM 2.1 model");
  const auto reply = RequestMasks(process, frame.color, method, {{"point", {point.x, point.y}}});
  frame.details["provenance"] = reply.at("provenance");
  frame.details["worker_ms"] = reply.at("worker_ms");
  frame.details["mask_model"] = MaskMethodId(method);
  const auto& prompted = reply.at("prompted");
  if (!prompted.is_array() || prompted.size() > 3) throw std::runtime_error("Invalid point mask count");
  for (const auto& item : prompted) {
    const auto bounds = ReplyBounds(item, size);
    const auto& bytes = item.at("mask_bytes");
    if (!bytes.is_array() || bytes.size() != 1) throw std::runtime_error("Invalid point mask reply");
    auto mask = ReadMask(process, bytes[0].get<std::size_t>(), bounds.size());
    const int area = cv::countNonZero(mask);
    CandidateMask candidate{bounds, std::move(mask), area, item.at("predicted_iou").get<double>()};
    RemoveSmallDetachedRegions(candidate, point);
    candidate.depth_diameter_m = DepthDiameter(frame.depth, candidate);
    if (candidate.depth_diameter_m) frame.candidates.push_back(std::move(candidate));
  }
  frame.details["prompt_pixel"] = {point.x, point.y};
  if (cad_diameter_m) {
    frame.details["cad_diameter_m"] = *cad_diameter_m;
    const auto size_error = [cad_diameter_m](const auto& candidate) {
      return std::abs(std::log(*candidate.depth_diameter_m / *cad_diameter_m));
    };
    std::stable_sort(frame.candidates.begin(), frame.candidates.end(), [&](const auto& a, const auto& b) {
      return size_error(a) < size_error(b);
    });
  }
}
}
