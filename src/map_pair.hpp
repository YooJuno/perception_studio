#pragma once

#include <lidar_viewer/mapping.hpp>
#include <nlohmann/json_fwd.hpp>

namespace perception {
struct MapPair {
  std::filesystem::path directory;
  std::array<lidar_viewer::mapping::MethodResult, 2> maps;
};

std::filesystem::path SaveMapPair(const std::filesystem::path& parent, const MapPair& result,
                                  const std::array<const char*, 2>& names, nlohmann::json metadata);
}
