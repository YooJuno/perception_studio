#include "parking_avm_grid.hpp"

#include <lidar_viewer/settings_io.hpp>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <locale>
#include <sstream>
#include <stdexcept>

namespace perception::surround {
namespace fs = std::filesystem;

std::vector<std::uint8_t> AvmGrid::Classify(int minMm, int maxMm) const
{
  if (minMm > maxMm) throw std::invalid_argument("Minimum height exceeds maximum height");
  std::vector<std::uint8_t> pixels(std::size_t(width) * height, kMapUnknown);
  for (const auto& column : columns) {
    const auto hit = std::lower_bound(column.heightsMm.begin(),column.heightsMm.end(),minMm);
    if (hit != column.heightsMm.end() && *hit <= maxMm) pixels.at(column.cell) = kMapObstacle;
    else if (column.floor) pixels.at(column.cell) = kMapFloor;
  }
  return pixels;
}

AvmGrid ReadAvmGrid(const fs::path& file)
{
  if (fs::file_size(file) > 4*1024*1024) throw std::runtime_error("LiDAR grid evidence exceeds the supported size");
  std::ifstream input(file);
  const auto data = nlohmann::json::parse(input);
  AvmGrid grid{data.at("width").get<int>(),data.at("height").get<int>(),data.at("resolution_m").get<double>(),{}};
  if (grid.width < 1 || grid.height < 1 || grid.width > 512 || grid.height > 512 ||
      !std::isfinite(grid.metersPerCell) || grid.metersPerCell <= 0)
    throw std::runtime_error("Invalid LiDAR grid geometry");
  const auto& columns = data.at("columns");
  int previous = -1;
  grid.columns.reserve(columns.size());
  for (const auto& column : columns) {
    const int cell = column.at(0).get<int>();
    auto levels = column.at(2).get<std::vector<int>>();
    if (cell <= previous || cell >= grid.width*grid.height || levels.empty() ||
        !std::is_sorted(levels.begin(),levels.end()))
      throw std::runtime_error("Invalid LiDAR grid column");
    grid.columns.push_back({cell,column.at(1).get<bool>(),std::move(levels)});
    previous = cell;
  }
  return grid;
}

fs::path ExportAvmGrid(const fs::path& parent, const AvmGrid& grid, const std::vector<std::uint8_t>& pixels,
                      int frame, int minMm, int maxMm, const std::string& sourceDigest)
{
  if (!fs::is_directory(parent) || pixels.size() != std::size_t(grid.width)*grid.height)
    throw std::runtime_error("Invalid destination or map pixels");
  const auto token = std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
  const auto name = "parkocc-frame-" + std::to_string(frame) + "-" + token;
  const fs::path staging = parent / ("." + name + ".pending");
  if (!fs::create_directory(staging)) throw std::runtime_error("Unable to create map export folder");
  try {
    // The viewer has +forward up. The ROS image has +x right and +y up.
    std::string pgm = "P5\n" + std::to_string(grid.height) + " " + std::to_string(grid.width) + "\n255\n";
    pgm.reserve(pgm.size()+pixels.size());
    for (int row = 0; row < grid.width; ++row)
      for (int col = 0; col < grid.height; ++col)
        pgm.push_back(char(pixels[std::size_t(grid.height-1-col)*grid.width+row]));
    std::ostringstream yaml;
    yaml.imbue(std::locale::classic());
    yaml << std::fixed << std::setprecision(6)
         << "image: map.pgm\nmode: trinary\nresolution: " << grid.metersPerCell
         << "\norigin: [" << -.5*grid.height*grid.metersPerCell << ", " << -.5*grid.width*grid.metersPerCell
         << ", 0.0]\nnegate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n";
    const nlohmann::json provenance{{"recorded_frame",frame},{"min_height_m",minMm/1000.},{"max_height_m",maxMm/1000.},
                                   {"source_frame_sha256",sourceDigest},{"frame","local LiDAR; +x forward, +y left"}};
    lidar_viewer::settings::AtomicWriteText(staging / "map.pgm",pgm);
    lidar_viewer::settings::AtomicWriteText(staging / "map.yaml",yaml.str());
    lidar_viewer::settings::AtomicWriteText(staging / "source.json",provenance.dump(2)+"\n");
    const auto destination = parent / name;
    fs::rename(staging,destination);
    return destination;
  } catch (...) {
    std::error_code ignored;
    fs::remove_all(staging,ignored);
    throw;
  }
}
}
