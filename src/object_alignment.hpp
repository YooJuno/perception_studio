#pragma once

#include <lidar_viewer/data_io.hpp>
#include <nlohmann/json.hpp>

namespace perception {
struct ObjectAlignment {
  nlohmann::json report;
  std::vector<Vec3> original, adjusted, stationary, oriented, held_out;
  std::vector<bool> before, after, consensus, rotation_only;
};

bool CanAlignVehicle(const nlohmann::json& track);
ObjectAlignment AlignVehicle(const std::filesystem::path& folder, const nlohmann::json& track, double voxel);
int CheckObjectAlignment(const std::filesystem::path& folder);
}
