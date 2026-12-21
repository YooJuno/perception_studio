#pragma once

#include "driving_data_catalog.hpp"

namespace perception {
enum class DrivingLensModel { Rectified, Pinhole, Fisheye };

struct CameraCalibrationChange {
  std::string channel, calibration_id;
  std::array<double, 3> translation_m{}, rotation_deg{};
  std::optional<std::array<double, 4>> intrinsics;
  std::optional<std::array<double, 4>> raw_intrinsics;
  DrivingLensModel lens = DrivingLensModel::Rectified;
  std::array<double, 5> distortion{};
  std::int64_t time_offset_ns{};
};

struct DrivingCalibrationProfile {
  std::string name, id;
  std::filesystem::path manifest;
  std::vector<CameraCalibrationChange> cameras;
  std::size_t time_unavailable{};
};

std::vector<DrivingCalibrationProfile> FindDrivingCalibrations(const std::filesystem::path& root,
                                                               const DrivingSceneData& base);
std::filesystem::path DrivingCalibrationLandmarkFile(const std::filesystem::path& root, const DrivingSceneData& base);
DrivingCalibrationProfile SaveDrivingCalibration(const std::filesystem::path& root, const DrivingSceneData& base,
                                                  const std::string& name, std::vector<CameraCalibrationChange> changes);
std::optional<DrivingCalibrationProfile> LoadDefaultDrivingCalibration(const std::filesystem::path& root,
                                                                        const DrivingSceneData& base);
void SetDefaultDrivingCalibration(const std::filesystem::path& root, const DrivingSceneData& base,
                                  const std::optional<DrivingCalibrationProfile>& profile);
std::array<double, 16> DrivingEgoFromLidar(const SessionFrame& frame);
}
