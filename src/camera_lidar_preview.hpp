#pragma once

#include "perception/session.hpp"

#include <cstddef>
#include <memory>

namespace perception {
bool CanPreviewCameraLidar(const SessionFrame& frame);
void OpenCameraLidarPreview(std::shared_ptr<const PreparedSession> session, std::size_t frame_index);
void DrawCameraLidarPreview(const std::filesystem::path& reports_root);
void ReleaseCameraLidarPreviewImages();
}
