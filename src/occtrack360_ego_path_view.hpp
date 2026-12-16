#pragma once

#include "perception/ego_path.hpp"

#include <nlohmann/json_fwd.hpp>

namespace perception {
void DrawOccTrack360EgoPath(const nlohmann::json& motion, float width, float height);
void DrawRecordedEgoPath(const std::vector<EgoPathSample>& poses, float width, float height,
                         const char* forward_axis = "Forward", const char* lateral_axis = "left");
}
