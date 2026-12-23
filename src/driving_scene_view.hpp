#pragma once

#include "perception/ego_path.hpp"

namespace studio::render { struct Texture; }

namespace perception {
struct DrivingFrameResult;
struct DrivingRoadMap;
struct ReviewBox;
struct RoadObservation;

class DrivingSceneView {
public:
  void Reset();
  void Draw(const PreparedSession& session, std::size_t position, const DrivingFrameResult* prediction,
            std::string& selected, const std::vector<ReviewBox>* reference, const DrivingFrameResult* comparison,
            const DrivingRoadMap* map, std::string_view map_status, const RoadObservation* road,
            const studio::render::Texture* camera_image);

private:
  float zoom_ = 1.f;
  bool show_path_ = true;
  std::optional<std::size_t> path_frame_;
  std::vector<EgoPathSample> path_;
  std::string selected_reference_;
};
}
