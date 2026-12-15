#pragma once

#include "session_labels.hpp"
#include <map>

namespace perception {
struct GapRun {
  std::size_t track{}, first{}, last{}, focus{};
  std::optional<std::size_t> before, after;
  bool Bracketed() const { return before && after; }
};

struct GapImage {
  std::filesystem::path image;
  std::string channel;
  double offset_ms{};
  std::array<int, 2> dimensions;
  BoxProjection projection;
  SessionCameraGeometry geometry;
};

// Largest visible calibrated projection first, using the LiDAR clock.
std::vector<GapImage> VehicleViews(const SessionFrame& frame, const ReviewBox& box, bool prefer_front = false);

std::optional<std::array<double,2>> VehicleFrontPixel(const SessionCameraGeometry& camera, const ReviewBox& box);

using GapPixel = std::array<double,2>;
std::vector<std::optional<GapPixel>> ProjectGapPoints(const nlohmann::json& row, const GapImage& camera,
                                                    const std::vector<std::array<float,3>>& local);
using GapPixels = std::array<std::vector<GapPixel>, 3>;
GapPixels ProjectGapReturns(const nlohmann::json& row, const GapImage& camera);

struct GapIndex {
  PreparedSession session;
  std::map<std::pair<std::string, std::string>, std::size_t> frames;
  std::vector<GapRun> runs;
  std::optional<std::size_t> Find(const nlohmann::json& track, std::size_t row) const;
  std::vector<GapImage> Cameras(const nlohmann::json& track, std::size_t row) const;
};

GapIndex IndexObjectGaps(PreparedSession session, const nlohmann::json& tracks);
}
