#include "map_pair.hpp"

#include <nlohmann/json.hpp>

#include <fstream>

namespace perception {
std::filesystem::path SaveMapPair(const std::filesystem::path& parent, const MapPair& result,
                                  const std::array<const char*, 2>& names, nlohmann::json metadata)
{
  namespace fs = std::filesystem;
  auto output = parent / "maps-1";
  std::size_t version = 1;
  while (!fs::create_directory(output)) output = parent / ("maps-" + std::to_string(++version));
  try {
    metadata["maps"] = nlohmann::json::array();
    for (std::size_t i = 0; i < result.maps.size(); ++i) {
      const auto& map = result.maps[i];
      const auto staged = lidar_viewer::mapping::Export(map, output);
      fs::rename(staged / "map.pcd", output / names[i]);
      fs::remove(staged / "trajectory.csv");
      fs::remove(staged);
      metadata["maps"].push_back({{"file", names[i]}, {"points", map.map.size()},
                                  {"voxel_limit_reached", map.map_limit_reached}});
    }
    const auto manifest = output / ".comparison.json";
    std::ofstream report(manifest);
    report.exceptions(std::ios::failbit | std::ios::badbit);
    report << metadata.dump(2) << '\n';
    report.close();
    fs::rename(manifest, output / "comparison.json");
  } catch (...) {
    std::error_code ignored;
    fs::remove_all(output, ignored);
    throw;
  }
  return output;
}
}
