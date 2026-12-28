#pragma once

#include "camera_frame_loader.hpp"
#include "driving_orbit.hpp"
#include "driving_perception_results.hpp"
#include "lidar_viewer/algorithms/clustering.hpp"
#include "lidar_viewer/obstacle_height.hpp"
#include "lidar_viewer/panorama.hpp"
#include "lidar_viewer/roi_export.hpp"
#include "lidar_viewer/terraseg.hpp"

#include <future>

namespace perception {
inline ImU32 SweepReturnColor(double age_ms) {
  return age_ms == 0. ? IM_COL32(72, 248, 236, 255) : IM_COL32(255, 186, 79, 255);
}
inline constexpr ImU32 ScanDetectionColor = IM_COL32(83, 221, 179, 255);

class DrivingCloudView {
public:
  void Reset();
  void Poll();
  void EndPointerTools();
  void DrawModes();
  void DrawViewControls(bool camera_rgb_available, bool loading);
  void DrawGroundControls();
  void DrawClusterControls();
  bool DrawInspectButton();
  void DrawPointReadout() const;
  bool DrawCropButton(bool ready);
  void UpdateAnalysis(double ground);
  void DrawCropControls(const SessionFrame& frame, std::size_t index, const Eigen::Matrix4d& ego,
                        const PreviewScan& scan, const std::filesystem::path& export_root);
  void UpdateSamples(const PreviewScan& scan, const Eigen::Matrix4d& ego);
  void SetCameraColors(std::optional<CameraRgb> colors) { camera_colors_ = std::move(colors); }
  bool UsesCameraRgb() const { return color_mode_ == CameraColor; }
  void RemoveCameraColors() { if (UsesCameraRgb()) color_mode_ = Uniform; }
  bool DrawTop(ImDrawList& draw, ImVec2 center, ImVec2 low, ImVec2 high, float factor, bool show_points);
  void Draw3D(const Eigen::Matrix4d& ego, float range, double ground, const DrivingFrameResult* prediction,
              const std::vector<ReviewBox>* reference, const DrivingFrameResult* comparison,
              const DrivingFrameResult* scan_detections, std::string& selected, std::string_view object_class,
              const DetectionCaseFocus* focus);
  void DrawPanorama(bool show_points, const DrivingFrameResult* prediction,
                    const std::vector<ReviewBox>* reference, const DrivingFrameResult* comparison,
                    const DrivingFrameResult* scan_detections);
  void Set3D(bool enabled) { spatial_ = enabled; panoramic_ = false; }
  bool Is3D() const { return spatial_; }
  bool IsPanoramic() const { return panoramic_; }

private:
  enum ColorMode { Uniform, Intensity, Height, CameraColor };
  enum GroundMode { AllPoints, HighlightGround, OnlyGround, AboveGround };
  struct Sample {
    Eigen::Vector3d position;
    std::size_t index;
  };
  struct ScanAnalysis {
    std::uint64_t revision{};
    std::vector<unsigned char> ground;
    std::vector<int> cluster_by_point;
    std::vector<lidar_viewer::algorithms::Cluster> clusters;
    std::size_t ground_count{}, valid_count{};
    double ground_ms{}, cluster_ms{};
    std::string error;
  };
  const ScanAnalysis* Analysis() const;
  void PollAnalysis();
  void InvalidateAnalysis();
  bool Contains(const Eigen::Vector3d& point) const;
  lidar_viewer::RoiSettings CropRegions() const;
  ImU32 PointColor(const Sample& sample) const;
  void MarkPoint(ImDrawList& draw, const Sample& sample, ImVec2 pixel, bool picking,
                 double depth, double& nearest, double& front, std::optional<std::size_t>& candidate) const;
  void SaveCrop(const SessionFrame& frame, std::size_t index, const Eigen::Matrix4d& ego,
                const std::filesystem::path& parent);

  DrivingOrbit orbit_;
  lidar_viewer::PanoramaView panorama_;
  bool panoramic_{};
  bool spatial_{}, selecting_{}, cropped_{}, samples_dirty_{true};
  std::optional<Eigen::Vector2d> drag_start_;
  Eigen::Vector2d crop_low_, crop_high_;
  float floor_{-2.f}, ceiling_{4.f};
  float point_size_{1.5f}, height_min_{-1.f}, height_max_{4.f};
  int color_mode_ = Uniform;
  bool matched_only_{};
  int ground_mode_ = AllPoints;
  int ground_method_{};
  float ground_offset_{};
  lidar_viewer::algorithms::GroundRemovalParams ground_params_;
  lidar_viewer::ObstacleHeightFilter obstacle_height_;
  bool show_cluster_boxes_ = true, color_clusters_ = true;
  int cluster_method_{};
  lidar_viewer::algorithms::ClusteringParams clustering_;
  bool inspect_points_{};
  std::optional<std::size_t> inspected_;
  std::uint64_t analysis_revision_{};
  std::optional<double> analysis_ground_;
  std::shared_ptr<lidar_viewer::TerraSeg> terraseg_;
  std::future<ScanAnalysis> analysis_job_;
  std::optional<ScanAnalysis> analysis_;
  std::optional<std::pair<float, float>> intensity_range_;
  std::optional<CameraRgb> camera_colors_;
  PreviewScan source_;
  Eigen::Matrix4d ego_ = Eigen::Matrix4d::Identity();
  std::vector<Sample> samples_;
  std::future<lidar_viewer::RoiExportResult> export_;
  std::filesystem::path exported_path_;
  std::string status_;
};
}
