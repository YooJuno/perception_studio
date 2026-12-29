#pragma once

#include "perception/session.hpp"
#include "driving_orbit.hpp"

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
  void Draw(const SessionFrame& frame, const DrivingFrameResult* prediction,
            std::string& selected, const std::vector<ReviewBox>* reference, const DrivingFrameResult* comparison,
            const RoadObservation* road,
            const studio::render::Texture* camera_image, double ground, const AlpamayoPlan* plan,
            const DetectionCaseFocus* focus, bool show_road_mask);

private:
  DrivingOrbit orbit_;
  std::string selected_reference_;
};
}
