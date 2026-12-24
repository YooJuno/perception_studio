#pragma once

#include "camera_frame_loader.hpp"
#include "driving_orbit.hpp"
#include "driving_perception_results.hpp"
#include "lidar_viewer/roi_export.hpp"

#include <future>

namespace perception {
class DrivingCloudView {
public:
  void Reset();
  void Poll();
  void DrawModes(bool has_scan);
  void DrawCropControls(const SessionFrame& frame, std::size_t index, const Eigen::Matrix4d& ego,
                        const PreviewScan& scan, const std::filesystem::path& export_root);
  bool DrawTop(ImDrawList& draw, ImVec2 center, ImVec2 low, ImVec2 high, float factor, bool show_points);
  void Draw3D(const Eigen::Matrix4d& ego, float range, const DrivingFrameResult* prediction,
              const std::vector<ReviewBox>* reference, const DrivingFrameResult* comparison,
              std::string& selected, std::string_view object_class);
  void Set3D(bool enabled) { spatial_ = enabled; }
  bool Is3D() const { return spatial_; }

private:
  bool Contains(const Eigen::Vector3d& point) const;
  void UpdateSamples(const PreviewScan& scan, const Eigen::Matrix4d& ego);
  void SaveCrop(const SessionFrame& frame, std::size_t index, const Eigen::Matrix4d& ego,
                const std::filesystem::path& parent);

  DrivingOrbit orbit_;
  bool spatial_{}, selecting_{}, cropped_{}, samples_dirty_{true};
  std::optional<Eigen::Vector2d> drag_start_;
  Eigen::Vector2d crop_low_, crop_high_;
  float floor_{-2.f}, ceiling_{4.f};
  PreviewScan source_;
  Eigen::Matrix4d ego_ = Eigen::Matrix4d::Identity();
  std::vector<Eigen::Vector3d> samples_;
  std::future<lidar_viewer::RoiExportResult> export_;
  std::filesystem::path exported_path_;
  std::string status_;
};
}
