#pragma once

#include "session_labels.hpp"

#include <array>
#include <string_view>

namespace perception {
struct ProjectedView {
  const SessionCamera* camera{};
  std::array<float, 4> normalized_bounds{};
};

// Use the visible portion of the cuboid. A camera at the edge of the object's
// field of view may only contain a sliver, even if its center is nearby.
inline ProjectedView BestProjectedView(const SessionFrame& frame, const ReviewBox& box,
                                       std::string_view preferred = {})
{
  ProjectedView best, requested;
  double best_area = 0., preferred_area = 0.;
  for (const auto& camera : frame.cameras) {
    if (camera.calibration != MetadataState::Available || !camera.geometry ||
        camera.geometry->image_size[0] <= 0 || camera.geometry->image_size[1] <= 0) continue;
    const auto projection = ProjectReviewBox(box, {camera, *camera.geometry, "session_calibration"});
    if (!projection || projection->edges.empty()) continue;
    const auto& b = projection->bounds;
    const auto area = (b[2] - b[0]) * (b[3] - b[1]);
    if (area <= best_area && preferred != camera.channel) continue;
    std::error_code error;
    if (!std::filesystem::is_regular_file(camera.image, error)) continue;
    const auto [w, h] = camera.geometry->image_size;
    const ProjectedView view{&camera, {float(b[0] / w), float(b[1] / h), float(b[2] / w), float(b[3] / h)}};
    if (preferred == camera.channel) {
      preferred_area = area;
      requested = view;
    }
    if (area > best_area) {
      best = view;
      best_area = area;
    }
  }
  return requested.camera && preferred_area >= .75 * best_area ? requested : best;
}

inline const SessionCamera* ProjectedCamera(const SessionFrame& frame, const ReviewBox& box,
                                            std::string_view preferred = {})
{
  return BestProjectedView(frame, box, preferred).camera;
}
}
