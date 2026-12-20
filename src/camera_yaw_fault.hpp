#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <string>
#include <string_view>

namespace perception {
struct CameraYawFault {
  std::string channel;
  std::size_t first{}, length{}; // One-based frame numbers within the replay scene.
  double yaw_deg{};
  bool excluded{};

  bool Affects(std::size_t frame_index, std::string_view camera) const
  {
    return first && frame_index >= first - 1 && frame_index - (first - 1) < length &&
           (channel == "all" || channel == camera);
  }

  std::array<double,16> Transform(const std::array<double,16>& original) const
  {
    // Match sensor_fault_ab.fault_frame. Rotate the optical frame about the
    // camera center, including the LiDAR origin expressed in camera coordinates.
    const auto radians = yaw_deg * std::acos(-1.) / 180.;
    const auto c = std::cos(radians), s = std::sin(radians);
    auto result = original;
    for (int i = 0; i < 4; ++i) {
      result[i] = c * original[i] + s * original[8 + i];
      result[8 + i] = -s * original[i] + c * original[8 + i];
    }
    return result;
  }

  static bool Excluded(std::string_view pipeline, double yaw_deg, double limit_deg)
  {
    // Precomputed paired results always fall back to LiDAR for yaw faults.
    return pipeline == "paired" || (pipeline == "adaptive" && std::abs(yaw_deg) > limit_deg + 1.e-6);
  }
};
}
