#pragma once

#include "perception/session.hpp"

#include <cstddef>
#include <memory>
#include <string_view>

namespace perception {
bool CanPreviewCameraLidar(const SessionFrame& frame, std::string_view camera_channel = {});
void OpenCameraLidarPreview(std::shared_ptr<const PreparedSession> session, std::size_t frame_index,
                            std::string_view preferred_camera = {});
void DrawCameraLidarPreview(const std::filesystem::path& reports_root);
void ReleaseCameraLidarPreviewImages();
}
