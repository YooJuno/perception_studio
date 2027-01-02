#pragma once

#include "perception/session.hpp"
#include <memory>

namespace perception {
void OpenDrivingStudio(bool use_active = false);
void OpenDrivingLidarExamples(bool motion_only);
void OpenDrivingCameraExamples();
void OpenDrivingParkingRecordings();
void OpenDrivingRecordingPicker(const std::filesystem::path& datasets, bool folder = false);
void OpenDrivingSamplePicker(const std::filesystem::path& datasets);
void OpenDrivingLidarTraining();
void OpenDrivingLidarBenchmark();
void OpenDrivingPointCloudTools();
void OpenDrivingFusionTools();
void OpenDrivingMapping();
void OpenDrivingLabels();
void UseDrivingToolContext();
enum class SceneActivity { Active, Paused, WaitingForResult };
SceneActivity DrivingSceneActivity();
void DrawDrivingHeader(float right);
void DrawDrivingStudio(const std::filesystem::path& datasets, const std::shared_ptr<const PreparedSession>& active,
                       std::size_t active_frame);
void ReleaseDrivingStudio();
}
