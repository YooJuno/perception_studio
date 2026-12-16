#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace perception::surround {
constexpr std::uint8_t kMapObstacle = 0, kMapUnknown = 205, kMapFloor = 254;

struct AvmGridColumn {
  int cell{};
  bool floor{};
  std::vector<int> heightsMm;
};

struct AvmGrid {
  int width{}, height{};
  double metersPerCell{};
  std::vector<AvmGridColumn> columns;
  std::vector<std::uint8_t> Classify(int minMm, int maxMm) const;
};

AvmGrid ReadAvmGrid(const std::filesystem::path& file);
std::filesystem::path ExportAvmGrid(const std::filesystem::path& parent, const AvmGrid& grid,
                                    const std::vector<std::uint8_t>& pixels, int frame,
                                    int minMm, int maxMm, const std::string& sourceDigest);
}
