#pragma once

#include <lidar_viewer/detector_setup.hpp>
#include <lidar_viewer/learned_detector.hpp>
#include <lidar_viewer/object_tracker.hpp>

#include "camera_frame_loader.hpp"
#include "driving_alignment_landmarks.hpp"
#include "driving_cloud_view.hpp"
#include "driving_camera_tools.hpp"
#include "driving_lidar_imu.hpp"
#include "driving_perception_results.hpp"
#include "driving_road_map.hpp"
#include "driving_scene_view.hpp"
#include "image_viewport.hpp"

#include <future>
#include <functional>

namespace perception {
struct RoadObservation;
class DrivingLiveLidar;
struct SceneMapPanels {
  std::function<void()> settings;
  std::function<bool()> has_output;
  std::function<void()> canvas;
};

class DrivingSensorView {
public:
  void Select(const SessionFrame& frame, std::string_view preferred = {});
  void Prefetch(const SessionFrame& frame);
  void Reset();
  void Poll();
  void SetRoadMap(const std::filesystem::path& file);
  void UseImuRecording(const std::filesystem::path& manifest) { imu_.UseRecording(manifest); }
  void BeginLive();
  void OpenLidarTools(const SessionFrame* frame = nullptr);
  void OpenFusionTools(const SessionFrame& frame);
  void OpenMapTools(const SessionFrame& frame);
  void OpenLiveTools();
  void CloseSensorTools();
  void DrawLive(DrivingLiveLidar& live, const std::filesystem::path& export_root);
  void FocusReference(std::string_view id = {});
  void FocusDetectionCase(DetectionCaseFocus focus);
  void ClearDetectionFocus() { detection_focus_.reset(); }
  void FocusPedestrianLabelGap(const DrivingPedestrianLabelGap* gap = nullptr);
  void ShowPedestrianProposal(const ReviewBox& box);
  bool HasSensorData() const { return texture_.handle || gallery_texture_.handle || scan_; }
  bool Loading() const { return request_.has_value(); }
  const auto& Sample() const { return sample_; }
  const auto& SampleAnnotations() const { return sample_annotations_; }
  void ShowPointLabels(bool enabled) { cloud_view_.SetPointLabels(enabled ? sample_annotations_ : nullptr); }
  bool PrepareLidarPlaybackFrame(const SessionFrame& frame, std::size_t index, double display_interval);
  std::string_view Channel() const { return shown_channel_; }
  void Draw(const PreparedSession& session, std::size_t index, const DrivingFrameResult* prediction, std::string& selected,
            const std::vector<ReviewBox>* reference, const DrivingFrameResult* comparison,
            const std::filesystem::path& export_root, const RoadObservation* road = nullptr,
            const SessionFrame* previous = nullptr, const AlpamayoPlan* plan = nullptr, bool sensors_only = false,
            DrivingLiveLidar* live = nullptr, const SceneMapPanels* mapping = nullptr);
  void SetSensors(bool camera, bool lidar);
  float PreferredDockedCanvasWidth() const;
  void DrawLayoutControls(const SessionFrame& frame);
  void DrawDetailControls();
  bool IsScene3D() const { return layout_ == SceneLayout; }
  std::size_t TakeRoadPick() { const auto id = road_pick_; road_pick_ = 0; return id; }
  bool Details() const { return details_; }
  std::optional<DrivingAlignmentLandmark> DrawCalibrationPreview(const SessionFrame& frame,
                                                                const SessionCamera* source_camera);
  void RestoreCalibrationLandmark(const DrivingAlignmentLandmark& mark);

private:
  enum Layout { SplitLayout, CameraLayout, LidarLayout, SceneLayout };
  enum class ToolTab { Closed, Camera, LiDAR, Map, Live };
  bool GalleryVisible() const { return camera_gallery_ && layout_ != LidarLayout; }
  bool CameraColorsVisible() const { return cloud_view_.UsesCameraRgb() && layout_ != CameraLayout; }
  std::size_t road_pick_{};
  int layout_ = SplitLayout;
  bool has_camera_{true}, has_lidar_{true};
  ToolTab tool_tab_ = ToolTab::Closed;
  bool show_map_{}, map_output_{};
  bool camera_gallery_{};
  std::optional<float> tools_fraction_, split_fraction_, stack_fraction_, context_fraction_;
  DrivingSceneView scene_view_;
  DrivingCloudView cloud_view_;
  DrivingLidarImu imu_;
  SessionFrame live_frame_;
  std::size_t live_sequence_{};
  bool live_connected_{};
  bool roi_tools_open_{};
  DrivingCameraTools camera_tools_;
  const SessionFrame* previous_frame_{};
  bool details_{}, keep_object_list_{};
  struct PrefetchedFrame {
    const SessionFrame* frame;
    const SessionCamera* camera;
    bool points, mount, detail, gallery, camera_rgb;
    std::optional<std::uint64_t> request;
  };
  const SessionCamera* FindCamera(const SessionFrame& frame) const;
  std::uint64_t RequestFrame(CameraFrameLoader& loader, const SessionFrame& frame,
                             const SessionCamera* camera, const PreviewScan& scan = {}) const;
  void DrawCamera(const SessionFrame& frame, const DrivingFrameResult* prediction, std::string& selected,
                  const std::vector<ReviewBox>* reference, const DrivingFrameResult* comparison, bool controls = true,
                  const RoadObservation* road = nullptr, const SessionCamera* source_camera = nullptr);
  void DrawCameraGallery(const SessionFrame& frame);
  void DrawSensorTools(const SessionFrame& frame, std::size_t index, const std::filesystem::path& export_root,
                       bool sensors_only, DrivingLiveLidar* live, const SceneMapPanels* mapping = nullptr);
  void DrawCameraToolSidebar(const SessionFrame& frame);
  void DrawLidarToolSidebar(const SessionFrame& frame, std::size_t index, const std::filesystem::path& export_root);
  void DrawCalibrationCheck(const SessionFrame& frame, const SessionCamera& camera, const SessionCamera* source_camera);
  void DrawCalibrationMarkers(const SessionFrame& frame, const SessionCamera& camera,
                              const SessionCamera* source_camera, const ImagePlacement& placement);
  void DrawMap(const SessionFrame& frame, std::size_t index, const Eigen::Matrix4d& ego,
               const DrivingFrameResult* prediction, std::string& selected,
               const std::vector<ReviewBox>* reference, const DrivingFrameResult* comparison,
               const RoadObservation* road, double ground);
  void RestartLidarDetector(bool enabled);
  void DrawLidarDetectionControls();
  void UpdateGroundEstimate(const Eigen::Matrix4d& ego);
  const DrivingFrameResult* DetectLidar(const SessionFrame& frame, std::size_t index);
  enum class LidarTool { View, Ground, Objects };
  LidarTool lidar_tool_ = LidarTool::View;
  void DrawObjects(const SessionFrame& frame, const DrivingFrameResult* prediction, std::string& selected);
  std::string preferred_, shown_channel_, scene_, token_, error_;
  std::string object_class_, follow_id_;
  std::string reference_focus_;
  std::optional<DetectionCaseFocus> detection_focus_;
  bool select_reference_view_{};
  std::optional<std::size_t> detail_index_;
  std::optional<DrivingPedestrianLabelGap> pedestrian_label_gap_;
  std::optional<ReviewBox> pedestrian_proposal_;
  bool zoom_to_pedestrian_gap_{};
  std::size_t camera_{};
  static constexpr float range_ = 50.f;
  bool points_ = true;
  bool follow_context_{};
  bool image_points_ = true, image_boxes_ = true, mount_only_ = false;
  std::optional<std::uint64_t> request_;
  std::unique_ptr<CameraFrameLoader> loader_;
  std::unique_ptr<CameraFrameLoader> prefetch_loader_;
  std::optional<PrefetchedFrame> prefetch_;
  std::unique_ptr<studio::render::Renderer> renderer_;
  studio::render::Texture texture_;
  studio::render::Texture gallery_texture_;
  std::vector<CameraThumbnail> camera_tiles_;
  ImageViewport viewport_;
  PreviewScan scan_;
  std::shared_ptr<const lidar_viewer::DatasetSample> sample_;
  std::shared_ptr<const lidar_viewer::DatasetAnnotations> sample_annotations_;
  std::optional<lidar_viewer::FrameImuData> capture_imu_;
  PreviewScan ground_scan_;
  std::optional<double> ground_;
  PreviewScan leveled_scan_;
  Eigen::Matrix4d leveled_ego_ = Eigen::Matrix4d::Identity();
  std::optional<double> leveled_ground_;
  std::unique_ptr<lidar_viewer::LearnedDetector> lidar_detector_;
  std::unique_ptr<lidar_viewer::DetectorSetup> lidar_setup_;
  lidar_viewer::algorithms::DetectionParams lidar_options_{false, "tiny", .35f};
  lidar_viewer::TrackingParams lidar_tracking_{false};
  std::unique_ptr<lidar_viewer::ObjectTracker> lidar_tracker_;
  std::string lidar_tracking_scene_;
  PreviewScan submitted_scan_;
  std::uint64_t detection_revision_{};
  double lidar_result_time_{};
  Eigen::Matrix4d detector_from_scan_ = Eigen::Matrix4d::Identity();
  std::optional<lidar_viewer::DetectorResult> raw_lidar_result_;
  std::optional<DrivingFrameResult> lidar_result_;
  std::string lidar_detection_error_, lidar_selection_;
  std::vector<ProjectedPoint> projection_;
  std::optional<PointProjectionShift> projection_shift_;
  struct CalibrationSample {
    std::size_t scan_index;
    std::array<double, 3> lidar_xyz;
    std::optional<std::array<double, 2>> observed_pixel;
  };
  bool check_alignment_{};
  std::optional<CalibrationSample> calibration_sample_;
  std::optional<DrivingAlignmentLandmark> saved_calibration_sample_;
  std::filesystem::path scan_path_, image_path_;
  std::filesystem::path map_file_, loading_map_;
  std::future<DrivingRoadMap> map_load_;
  std::optional<DrivingRoadMap> road_map_;
  std::string map_error_;
  bool show_road_map_{};
};
}
