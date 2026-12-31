#pragma once

#include "driving_downloads.hpp"
#include <lidar_viewer/example_dataset.hpp>

namespace perception {

inline std::size_t ExampleFrames(const lidar_viewer::ExampleDefinition& clip)
{
  return clip.archive ? clip.scan_count : clip.count;
}

struct DatasetTools {
  bool camera{}, lidar{}, calibrate{}, map{};

  std::string Summary() const
  {
    if (!lidar) return camera ? "2D detection · Person segmentation · Image quality" : "";
    std::string text = camera ? "Image tools · Inspect" : "Inspect · Ground · ROI · Objects";
    if (calibrate) text += " · Calibrate";
    if (map) text += " · Map";
    return text;
  }
};

// For installed scenes trust the indexed files, even when a partial recording
// contains fewer scans or calibrated pairs than the public sample.
inline DatasetTools DatasetToolsFor(const DatasetAction& action)
{
  if (action.local) {
    const auto& scene = *action.local;
    return {scene.images > 0, scene.scans > 0, scene.paired_frames > 0, scene.CanMap()};
  }
  const auto& row = action.row;
  if (row.example) {
    const auto& clip = row.lengths.empty() ? *row.example : *row.lengths.at(action.length);
    return {false, true, false, ExampleFrames(clip) >= 2};
  }
  const bool both = row.sensors == SensorGroup::CameraLidar;
  return {both || row.sensors == SensorGroup::CameraOnly, both || row.sensors == SensorGroup::LidarOnly,
          both && row.info.paired != PairedSample::None, both && row.info.paired == PairedSample::Sequence};
}

}  // namespace perception
