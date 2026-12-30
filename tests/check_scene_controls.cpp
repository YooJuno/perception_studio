#include "driving_scene_controls.hpp"
#include "driving_models.hpp"

#include <set>
#include <string_view>

#include <stdexcept>

using perception::PlaybackPanel;
using perception::SceneFramePosition;
using perception::ScenePanels;

int main()
{
  using namespace perception;
  std::set<std::string_view> run_ids;
  for (const auto model : DrivingModels) {
    if (ResolvePipeline(PipelineFor(model)) != model || !run_ids.insert(DrivingCameraModelID(model)).second)
      throw std::runtime_error("Two sensor configurations share a run ID or selector state.");
  }
  for (const auto camera : {CameraDetector::YoloX, CameraDetector::NanoDet}) {
    for (const auto lidar : {LidarDetector::CenterPoint, LidarDetector::TransFusion}) {
      for (const auto fusion : {FusionMethod::Standard, FusionMethod::Temporal}) {
        const auto selected = ResolvePipeline({camera, lidar, fusion});
        if (!selected || OfflineOnly(*selected) || UsesTransFusion(*selected) != (lidar == LidarDetector::TransFusion))
          throw std::runtime_error("Changing a detector lost a playback combination.");
      }
      if (!ResolvePipeline({CameraDetector::Off, lidar, FusionMethod::Standard}) ||
          ResolvePipeline({CameraDetector::Off, lidar, FusionMethod::Temporal}))
        throw std::runtime_error("LiDAR-only selection needs to bypass image fusion.");
    }
  }
  if (ResolvePipeline({CameraDetector::NanoDet, LidarDetector::CenterPoint, FusionMethod::PedestrianMasks}) ||
      !OfflineOnly(DrivingCameraModel::TwoSweepMini) || !OfflineOnly(DrivingCameraModel::OfflineMini) ||
      !OfflineOnly(DrivingCameraModel::DetailMini))
    throw std::runtime_error("Unsupported and offline choices must not start live inference.");

  ScenePanels tools;
  tools.Open(PlaybackPanel::LiDAR);
  if (tools.Checking()) throw std::runtime_error("Sensor controls opened reference results.");

  for (const auto sensor : {PlaybackPanel::Camera, PlaybackPanel::LiDAR, PlaybackPanel::ViewOptions}) {
    tools.Open(PlaybackPanel::Review);
    tools.Open(sensor);
    if (!tools.AllowReviewLayers(false) || tools.AllowReviewLayers(true))
      throw std::runtime_error("Review layers must be limited to paused checks.");
    if (!tools.Checking() || tools.Current() != sensor) throw std::runtime_error("Sensor change dropped checks.");
    tools.Close();
    if (!tools.Checking() || tools.Current()) throw std::runtime_error("Closing controls dropped checks.");
    tools.Open(sensor);
    tools.EndChecks();
    if (tools.AllowReviewLayers(false) || tools.Current() != sensor) throw std::runtime_error("Ending checks closed the sensor.");
  }
  tools.Open(PlaybackPanel::Review);
  tools.Close();
  if (tools.Checking() || tools.Current()) throw std::runtime_error("Explicitly closed checks must end.");

  for (const auto task : {PlaybackPanel::Calibration, PlaybackPanel::Evaluation, PlaybackPanel::Map, PlaybackPanel::Analysis}) {
    tools.Open(PlaybackPanel::Review);
    tools.Open(PlaybackPanel::Camera);
    tools.Open(task);
    if (tools.Checking()) throw std::runtime_error("Reference results leaked into another task.");
  }
  const std::vector<std::size_t> visible{1, 3, 7};
  using perception::AdjacentIncident;
  if (AdjacentIncident(visible, {}, true) != 1u || AdjacentIncident(visible, {}, false) != 7u ||
      AdjacentIncident(visible, 3, false) != 1u || AdjacentIncident(visible, 3, true) != 7u ||
      AdjacentIncident(visible, 4, true) != 7u || AdjacentIncident(visible, 4, false) != 3u ||
      AdjacentIncident(visible, 7, true) || AdjacentIncident(visible, 1, false) || AdjacentIncident({}, {}, true))
    throw std::runtime_error("Incident navigation ignored the active filter or wrapped past an endpoint.");

  if (SceneFramePosition("1", 156) != 0u || SceneFramePosition("144", 156) != 143u ||
      SceneFramePosition("156", 156) != 155u || SceneFramePosition("1", 0))
    throw std::runtime_error("Frame jump used the wrong index.");
  for (const auto* input : {"", "0", "-1", "157", "1.5", "4+2", "7x", "99999999999999999999999"})
    if (SceneFramePosition(input, 156)) throw std::runtime_error("Invalid frame jump accepted.");
}
