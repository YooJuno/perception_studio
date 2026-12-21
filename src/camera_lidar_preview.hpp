#pragma once

#include "perception/session.hpp"
#include "camera_yaw_fault.hpp"

#include <optional>

#include <cstddef>
#include <functional>
#include <memory>
#include <string_view>

namespace perception {
bool CanPreviewCameraLidar(const SessionFrame& frame, std::string_view camera_channel = {});
void OpenCameraLidarPreview(std::shared_ptr<const PreparedSession> session, std::size_t frame_index,
                            std::string_view preferred_camera = {},
                            std::function<void(std::size_t, std::string_view)> use_in_3d = {},
                            const std::filesystem::path& road_labels = {});
void OpenCameraLidarTimingReview(std::shared_ptr<const PreparedSession> session, std::size_t frame_index,
                                 std::string_view camera);
enum class FailurePreviewFocus { Prediction, Baseline, Reference };
struct LidarDropoutWindow {
  std::size_t first_frame, frame_count;
};
void OpenFailureCameraLidar(std::shared_ptr<const PreparedSession> session, std::size_t frame_index,
                           const std::filesystem::path& predictions, bool show_reference,
                           std::function<void()> edit_labels = {},
                           std::string_view preferred_camera = {}, std::string_view notice = {},
                           const std::filesystem::path& baseline = {}, std::string_view focus = {},
                           std::optional<CameraYawFault> yaw_fault = {},
                           FailurePreviewFocus focus_layer = FailurePreviewFocus::Prediction,
                           std::optional<LidarDropoutWindow> lidar_dropout = {},
                           bool compare_detections = false);
void DrawCameraLidarPreview(const std::filesystem::path& reports_root);
void ReleaseCameraLidarPreviewImages();
}
