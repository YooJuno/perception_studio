#pragma once

#include "driving_data_catalog.hpp"

namespace perception {
struct DrivingAlignmentLandmark {
  std::size_t frame{}, scan_index{};
  std::string token, channel;
  std::filesystem::path image;
  std::array<int, 2> image_size{};
  std::array<double, 3> lidar_xyz{};
  std::array<double, 2> pixel{};
  bool operator==(const DrivingAlignmentLandmark& other) const;
};

struct DrivingAlignmentResidual {
  std::optional<double> source_px, active_px;
};

struct DrivingAlignmentSummary {
  std::size_t common{};
  double source_median{}, active_median{}, source_p95{}, active_p95{};
};

std::vector<DrivingAlignmentLandmark> ReadDrivingAlignmentLandmarks(const std::filesystem::path& file);
void SaveDrivingAlignmentLandmarks(const std::filesystem::path& file,
                                   const std::vector<DrivingAlignmentLandmark>& landmarks);
bool SameDrivingAlignmentReturn(const DrivingAlignmentLandmark& a, const DrivingAlignmentLandmark& b);
const SessionCamera* DrivingAlignmentCamera(const DrivingSceneData& scene, const DrivingAlignmentLandmark& mark);
std::vector<DrivingAlignmentResidual> MeasureDrivingAlignmentLandmarks(const DrivingSceneData& source,
    const DrivingSceneData& active, const std::vector<DrivingAlignmentLandmark>& landmarks);
DrivingAlignmentSummary SummarizeDrivingAlignment(const std::vector<DrivingAlignmentResidual>& residuals);
}
