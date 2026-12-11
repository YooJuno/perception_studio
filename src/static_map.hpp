#pragma once

#include "map_pair.hpp"
#include "perception/session.hpp"

namespace lidar_viewer {class TrainingJob;}

namespace perception {
struct StaticSceneSummary {
  std::size_t frames{}, posed_frames{}, changed_scans{}, removed_points{}, stationary_observations{};
  std::filesystem::path original;
};

bool CanCleanStaticScene(const SessionFrame& frame);
std::filesystem::path StartStaticScene(lidar_viewer::TrainingJob& job, const PreparedSession& session,
    std::string_view scene, const std::filesystem::path& tracks, std::string_view profile,
    bool approved_only, const std::filesystem::path& runs);
StaticSceneSummary ReadStaticSceneSummary(const std::filesystem::path& filtered);
MapPair CompareStaticMaps(const std::filesystem::path& filtered, float voxel, lidar_viewer::mapping::Progress& progress);
int CompareStaticMapsCommand(const std::vector<std::string>& args);
}
