#pragma once

#include "perception/session.hpp"

#include <optional>

namespace perception {
inline std::optional<double> CameraPlaybackInterval(const SessionFrame& current, const SessionFrame& next)
{
  if (current.scene != next.scene || current.dataset != next.dataset) return {};
  if (!current.timestamp_domain.empty() && !next.timestamp_domain.empty() &&
      current.timestamp_domain != next.timestamp_domain) return {};
  if (current.timestamp_ns && next.timestamp_ns && !current.timestamp_domain.empty() &&
      current.timestamp_domain == next.timestamp_domain) {
    const auto interval = static_cast<long double>(*next.timestamp_ns) - *current.timestamp_ns;
    if (interval <= 0.) return {};
    return static_cast<double>(interval / 1.e9L);
  }
  return .1;
}
}
