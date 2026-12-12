#pragma once

#include "map_pair.hpp"
#include "perception/session.hpp"

namespace lidar_viewer {class TrainingJob;}

namespace perception {
struct StaticSceneSummary {
  std::size_t frames{}, posed_frames{}, changed_scans{}, removed_points{}, stationary_observations{};
  std::filesystem::path original;
  std::size_t missing_geometry_or_pose{}, motion_support_sweeps{};
};

struct StaticMotionSettings {
  double stationary_m_s = .3;
  double moving_m_s = 1.;
  double padding_m = 0.;
  bool use_nuscenes_sweeps{};
  bool Valid() const;
};

bool CanCleanStaticScene(const SessionFrame& frame);
bool HasNuScenesStaticScans(const PreparedSession& session, std::string_view scene);
std::filesystem::path NuScenesSweepDetectionRun(const std::filesystem::path& tracklets);
std::filesystem::path StartStaticScene(lidar_viewer::TrainingJob& job, const PreparedSession& session,
    std::string_view scene, const std::filesystem::path& tracks, std::string_view profile,
    bool approved_only, const std::filesystem::path& runs, const StaticMotionSettings& motion,
    bool accumulate_objects = false,
    float object_voxel = .03f, float object_inset = .05f, bool remove_object_ground = false);
StaticSceneSummary ReadStaticSceneSummary(const std::filesystem::path& filtered);
std::filesystem::path StartStaticAnnotationAudit(lidar_viewer::TrainingJob& job,
    const std::filesystem::path& filtered, const std::filesystem::path& dataset, const std::string& release);
MapPair CompareStaticMaps(const std::filesystem::path& filtered, float voxel, lidar_viewer::mapping::Progress& progress);
int CompareStaticMapsCommand(const std::vector<std::string>& args);
}
