#pragma once

#include "object_alignment.hpp"
#include "mapping_canvas.hpp"

namespace perception {
void DrawVehicleAlignment(const ObjectAlignment& result, lidar_viewer::mapping_ui::MapView& view);
void ValidateVehiclePoseAudit(const nlohmann::json& alignment);
void DrawVehiclePoseAudit(const nlohmann::json& alignment);
}
