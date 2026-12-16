#pragma once

#include <array>
#include <filesystem>
#include <nlohmann/json_fwd.hpp>
#include <string>
#include <vector>

namespace perception::surround {

using AvmPoint = std::array<float, 2>;
struct AvmMeasurement {
  std::string id;
  int frame{}, pair{};
  std::array<AvmPoint, 2> points{};
  std::string frameDigest;
  double exposureGap{-1};
  double Distance() const;
};

std::filesystem::path AvmMeasurementsPath(const std::filesystem::path& root, const nlohmann::json& report);
nlohmann::json AvmMeasurementJson(const AvmMeasurement& value, const nlohmann::json& report);
std::string SaveAvmMeasurement(const std::filesystem::path& folder, const AvmMeasurement& value,
                               const nlohmann::json& report);
std::vector<AvmMeasurement> LoadAvmMeasurements(const std::filesystem::path& folder);
void RemoveAvmMeasurement(const std::filesystem::path& folder, const AvmMeasurement& value);
std::string AvmMeasurementsCsv(const std::vector<AvmMeasurement>& measurements, const nlohmann::json& report);

}
