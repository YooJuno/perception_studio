#pragma once

#include "object_alignment.hpp"
#include "mapping_canvas.hpp"
#include "vehicle_revision.hpp"

namespace perception {
void DrawVehicleAlignment(const ObjectAlignment& result, lidar_viewer::mapping_ui::MapView& view,
                          VehiclePicks& picks, bool saving);
void ValidateVehiclePoseAudit(const nlohmann::json& alignment);
void DrawVehiclePoseAudit(const nlohmann::json& alignment);
}
