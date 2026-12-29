#include "driving_scene_controls.hpp"

#include <stdexcept>

using perception::PlaybackPanel;
using perception::SceneFramePosition;
using perception::ScenePanels;

int main()
{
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
