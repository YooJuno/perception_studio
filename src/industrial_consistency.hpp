#pragma once

#include "perception/industrial.hpp"

namespace perception::industrial {
inline constexpr double kDefaultViewPositionM = .02;
inline constexpr double kDefaultViewRotationDeg = 15.;

Json CheckPoseConsistency(const std::vector<std::filesystem::path>& reports, double max_position_m,
                          double max_rotation_deg);
void DrawPoseConsistency(const Json& report);
Result FusePoseViews(Json report, double voxel_m = .001, double correspondence_m = .005,
                     bool check_held_out = false);
Result RestorePoseConsistency(Json report);
Result RestoreObservedPose(Json report);
Result PoseConsistencyResult(const std::vector<std::filesystem::path>& reports, double max_position_m,
                             double max_rotation_deg, bool fuse = true, double voxel_m = .001,
                             double correspondence_m = .005, bool check_held_out = false);
Result HeldOutPosePreview(const Json& validation, std::size_t fold);
}
