#pragma once

#include "map_pair.hpp"

namespace perception {
struct LoopMaps : MapPair {
  float voxel_m{};
};

LoopMaps ReadLoopMaps(const std::filesystem::path& path);
int RebuildLoopMapsCommand(const std::vector<std::string>& args);
int ListLoopMapInputsCommand(const std::vector<std::string>& args);
}
