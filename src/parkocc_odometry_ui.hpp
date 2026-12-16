#pragma once

#include <filesystem>
#include <optional>
#include <string>

namespace perception {
struct ParkOccScanSelection {
  std::filesystem::path manifest;
  std::string frame;
};

void OpenParkOccOdometry();
std::optional<ParkOccScanSelection> DrawParkOccOdometry(const std::filesystem::path& home, bool busy);
}
