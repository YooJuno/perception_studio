#pragma once

#include "camera_image_labels.hpp"

namespace perception {
std::filesystem::path ExportCameraCoco(const PreparedSession& session, const CameraImageLabels& labels);
}
