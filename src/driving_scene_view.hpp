#pragma once

#include "perception/session.hpp"
#include "driving_orbit.hpp"
#include <string_view>

namespace studio::render { struct Texture; }

namespace perception {
struct AlpamayoPlan;
struct DetectionCaseFocus;
struct DrivingFrameResult;
struct ReviewBox;
struct RoadObservation;

class DrivingSceneView {
public:
  void Reset();
  void FocusLabel(std::string_view id) { selected_reference_ = id; }
  void Draw(const SessionFrame& frame, const DrivingFrameResult* prediction,
            std::string& selected, const std::vector<ReviewBox>* reference, const DrivingFrameResult* comparison,
            const RoadObservation* road,
            const studio::render::Texture* camera_image, double ground, const AlpamayoPlan* plan,
            const DetectionCaseFocus* focus, bool show_road_mask, bool editing_labels);

private:
  DrivingOrbit orbit_;
  std::string selected_reference_;
};
}
