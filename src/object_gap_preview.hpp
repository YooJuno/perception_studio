#pragma once

#include "mapping_canvas.hpp"

#include <nlohmann/json_fwd.hpp>

#include <array>
#include <string>
#include <vector>

namespace perception {
struct RebuiltGap;
struct ObjectGapPreview {
  std::string status;
  std::array<std::size_t, 3> counts{};
  std::array<std::vector<Vec3>, 3> returns;
  std::vector<Vec3> box;
  std::size_t boundary{};
  std::vector<Vec3> NearbyBounds() const;
};

ObjectGapPreview ReadObjectGapPreview(const nlohmann::json& observation);
void DrawObjectGapPreview(const ObjectGapPreview& preview, const std::vector<Vec3>& shape,
                          lidar_viewer::mapping_ui::MapView& view, int& inspected,
                          const RebuiltGap* rebuilt = nullptr, bool* original = nullptr);
}
