#pragma once

#include "perception/session.hpp"

namespace perception {
bool CanPreviewCameraLidar(const SessionFrame& frame);
void OpenCameraLidarPreview(const SessionFrame& frame);
void DrawCameraLidarPreview();
void ReleaseCameraLidarPreviewImages();
}
