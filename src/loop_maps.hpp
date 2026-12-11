#pragma once

#include "map_pair.hpp"

namespace perception {
using LoopMaps = MapPair;

LoopMaps RebuildLoopMaps(const std::filesystem::path& graph, float voxel,
                         lidar_viewer::mapping::Progress& progress);
int RebuildLoopMapsCommand(const std::vector<std::string>& args);
}
