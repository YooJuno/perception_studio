#pragma once

#include "perception/session.hpp"
#include <memory>

namespace perception {
void OpenDrivingStudio(bool use_active = false);
void OpenDrivingPointCloudTools();
void OpenDrivingLiveTools();
void OpenDrivingMapping();
void DrawDrivingStudio(const std::filesystem::path& datasets, const std::shared_ptr<const PreparedSession>& active,
                       std::size_t active_frame);
void ReleaseDrivingStudio();
}
