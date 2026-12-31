#pragma once

#include "driving_data_catalog.hpp"
#include "driving_models.hpp"
#include "driving_track_history.hpp"
#include "fusion_results.hpp"
#include "track_review.hpp"

#include <lidar_viewer/training_job.hpp>

#include <atomic>
#include <future>
#include <map>

namespace perception {
const char* DrivingLidarModelID(DrivingCameraModel model);
bool SupportsDrivingModel(const DrivingSceneData& scene, DrivingCameraModel model);

struct DrivingRaySupport {
  std::size_t surface{}, blocked{}, through{};
};

struct DrivingIdentityRepair {
  double step{}, overlap{};
};

struct DrivingParkedLink {
  std::size_t blocked{}, surface{}, scans{};
};

struct DrivingVehicleMotion {
  std::size_t observed{};
  double span{};
  std::optional<double> residual;
};

struct DrivingVehicleShape {
  std::size_t observed{};
  double shift{};
  bool stationary{};
};

struct DrivingHeadingReview {
  std::string source;
  std::size_t observed{};
  double correction{};
};

struct DrivingVehicleReview {
  std::size_t support{}, observed{};
  double share{};
};

struct DrivingTemporalSupport {
  std::size_t observations{};
  double measurement{}, mean{};
};

struct DrivingSurfaceReview {
  std::size_t observed{}, visible{}, repeated{}, camera_support{};
};

struct DrivingPedestrianMotion {
  std::size_t observed{};
  double residual{}, shift{};
  bool velocity{};
};

struct StandingTransition {
  std::string previous;
  double original_step{}, linked_step{};
  bool repeated{};
};

struct PedestrianLink {
  double gap_seconds{};
  std::size_t observations{};
};

struct PedestrianExtension {
  double offset_seconds{}, residual_m{};
  std::size_t observations{};
  std::string source;
};

struct PedestrianDetection {
  FusionCameraEvidence evidence;
  std::array<double, 2> ego_xy;
  std::size_t returns{};
  double pair_separation{};
  std::optional<FusionCameraEvidence> partner;
  std::size_t partner_returns{};
};

struct DrivingFrustumEvidence {
  std::string channel, method;
  std::size_t selected_count{}, rejected_count{};
  std::vector<std::array<double, 2>> selected, rejected;
};

struct DrivingMaskDepthEvidence {
  std::size_t current{}, earlier{}, earlier_scans{}, surface_rays{}, through_rays{};
};

struct DrivingSweepEvidence {
  double age_ms{};
  std::size_t count{};
  std::vector<std::array<double, 3>> points;
};

struct DrivingProjectedVehicleCrop {
  std::array<double, 4> bounds;
  std::size_t returns{};
};

struct DrivingVehicleRelink {
  std::string channel;
  double similarity{}, gap{}, residual{};
  std::optional<DrivingProjectedVehicleCrop> projected_crop;
};

struct DrivingShapeVelocity {
  double displacement{}, prior_speed{}, before{}, after{};
};

struct DrivingVehicleShapeRelink {
  double gap{}, residual{}, span{}, roof_error{};
  std::size_t pairs{};
  bool camera_history{};
  std::optional<DrivingShapeVelocity> velocity;
};

struct DrivingRelinkHeight {
  double shift{};
  std::size_t shared_returns{};
};

struct DrivingRelinkWeakReturn {
  double score{};
  std::size_t shared_returns{};
};

struct DrivingStationaryRelink {
  double gap{}, residual{};
  bool occlusion_supported{};
  std::optional<DrivingRelinkHeight> height_support;
  std::optional<DrivingRelinkWeakReturn> weak_support;
};

struct DrivingVehicleSurface {
  std::string channel;
  std::size_t returns{};
  double residual{}, span{}, camera_age_ms{};
  std::optional<double> point_age_ms;
};

struct DrivingOcclusionConfidence {
  double coverage{}, before{}, prior{};
};

struct DrivingObject {
  std::optional<DrivingSurfaceReview> surface_review;
  std::string gap_support, joined_from, rider_track;
  std::optional<DrivingParkedLink> parked_link;
  std::optional<DrivingIdentityRepair> identity_repair;
  std::optional<DrivingVehicleReview> vehicle_review;
  std::optional<DrivingHeadingReview> heading_review;
  std::optional<DrivingVehicleShape> vehicle_shape;
  std::optional<DrivingVehicleMotion> vehicle_motion;
  std::optional<DrivingVehicleRelink> vehicle_relink;
  std::optional<DrivingVehicleShapeRelink> vehicle_shape_relink;
  std::optional<DrivingStationaryRelink> stationary_relink;
  std::optional<DrivingVehicleSurface> vehicle_surface;
  std::optional<DrivingOcclusionConfidence> occlusion_confidence;
  bool heading_uncertain{};
  std::optional<DrivingTemporalSupport> temporal_support;
  std::optional<PedestrianLink> detail_link;
  std::optional<PedestrianExtension> detail_extension;
  std::optional<DrivingPedestrianMotion> pedestrian_motion;
  std::optional<StandingTransition> standing_link;
  std::size_t standing_speed{};
  std::optional<DrivingRaySupport> rays;
  std::optional<double> sparse_probability;
  ReviewBox box;
  std::array<double, 2> ego_xy;
  std::optional<std::array<double, 2>> velocity;
  std::optional<std::array<double, 3>> position_covariance;
  std::vector<std::array<double, 2>> trail;
  std::vector<FusionCameraEvidence> evidence;
  std::vector<DrivingFrustumEvidence> frustum_evidence;
  std::optional<DrivingMaskDepthEvidence> mask_depth;
  std::vector<DrivingSweepEvidence> sweep_evidence;
  double confidence{}, distance{}, heading{};
  std::size_t frustum_returns{}, repair_returns{}, detail_returns{};
  double pair_separation{};
  bool coasting{}, recovered{}, frustum{}, interpolated{}, backfilled{}, velocity_refined{}, previous_sweep{}, temporal_update{};
};

struct DrivingCameraAlignment {
  std::size_t pairs{}, scans{};
  double horizontal{}, vertical{}, iou{};
  std::optional<double> camera_shift;
};

struct DrivingPipelineTiming {
  double sensor_ms{}, camera_ms{}, fusion_tracking_ms{}, mask_max_ms{};
  double lidar_startup_ms{}, road_wait_ms{};
};

struct RoadObservation;

struct DrivingFrameResult {
  std::shared_ptr<const RoadObservation> road;
  std::string road_status, gpu_models, gpu_backend, gpu_fallback, lidar_device;
  std::map<std::string, DrivingCameraAlignment> alignment;
  std::optional<DrivingPipelineTiming> timing;
  bool review_alignment{};
  std::vector<DrivingObject> objects, review_candidates;
  std::vector<PedestrianDetection> pedestrians;
  std::size_t lidar_points{}, camera_views{}, camera_cache_hits{}, camera_views_skipped{};
  double processing_ms{}, lidar_ms{};
  bool lidar_cached{}, pair_cached{}, current_playback{}, pinned{};
  double previous_scan_ms{};
};

std::optional<DrivingFrameResult> ReadDrivingFrameResult(const std::filesystem::path& run, const SessionFrame& frame,
                                                        std::size_t index, bool live);
nlohmann::json ReadDrivingSweepComparison(const std::filesystem::path& report, const DrivingSceneData& scene);
std::array<std::filesystem::path, 2> FindDrivingSweepRuns(const std::filesystem::path& root,
                                                         const DrivingSceneData& scene, DrivingCameraModel candidate);

struct DetectionCaseFocus {
  std::string track, reference;
  // The same ID can refer to different objects in independent runs.
  std::string comparison_track{};

  bool MatchesComparison(const ReviewBox& box) const
  {
    return !comparison_track.empty() && box.id == comparison_track;
  }
};

inline constexpr char kPedestrianLabelGaps[] = "pedestrian-label-gaps.json";

struct DrivingPedestrianLabelGap {
  std::size_t position{};
  std::string camera;
  std::array<double, 4> bounds{};
  double score{};
};

struct DrivingPedestrianProposal {
  ReviewBox box;
  std::string mode;
  std::size_t returns{}, sweeps{};
  double reprojection_iou{}, score{};
  std::optional<double> speed;
};

struct DrivingPedestrianClipBox {
  std::size_t frame{};
  DrivingPedestrianProposal proposal;
  std::vector<std::string> cameras;
};

struct DrivingPedestrianClip {
  TrackClipFocus focus;
  std::vector<DrivingPedestrianClipBox> boxes;
  std::vector<nlohmann::json> existing_assisted;
};

std::vector<DrivingPedestrianLabelGap> ReadDrivingPedestrianLabelGaps(const std::filesystem::path& run,
                                                                     const DrivingSceneData& scene);
std::optional<DrivingPedestrianProposal> ReadDrivingPedestrianProposal(const std::filesystem::path& file,
    const DrivingSceneData& scene, DrivingCameraModel model, std::size_t index, const DrivingPedestrianLabelGap& gap);
std::filesystem::path PrepareDrivingPedestrianDraft(const std::filesystem::path& tracklets, const SessionFrame& frame,
    DrivingCameraModel model, const DrivingPedestrianLabelGap& gap, const DrivingPedestrianProposal& proposal);
DrivingPedestrianClip ReadDrivingPedestrianClip(const std::filesystem::path& file, const std::filesystem::path& run,
    const DrivingSceneData& scene, DrivingCameraModel model, std::size_t index,
    const std::vector<DrivingPedestrianLabelGap>& gaps);
std::filesystem::path PrepareDrivingPedestrianClip(const std::filesystem::path& tracklets, const PreparedSession& session,
    DrivingCameraModel model, const std::string& id, const DrivingPedestrianClip& clip);
std::filesystem::path PrepareDrivingFrameLabels(const std::filesystem::path& run, const SessionFrame& frame,
                                                std::size_t index, DrivingCameraModel model, bool live);
std::filesystem::path PrepareDrivingLabelCandidates(const std::filesystem::path& run, const DrivingSceneData& scene,
                                                   bool allow_empty = false);

class DrivingTrackReader {
public:
  const DrivingTrackHistory* Find(const std::filesystem::path& run, const DrivingSceneData& scene,
                                  const std::string& id);
  void Clear();

private:
  std::filesystem::path directory_;
  std::future<DrivingTrackIndex> reading_;
  std::shared_ptr<std::atomic_bool> cancel_;
  DrivingTrackIndex tracks_;
};

class DrivingPerceptionRun {
public:
  void Select(const DrivingSceneData& scene, const std::filesystem::path& root, DrivingCameraModel model,
              const std::filesystem::path& exact_run = {});
  void Start(const DrivingSceneData& scene, bool use_inference_cache = true);
  void StartLive(const DrivingSceneData& scene, const std::filesystem::path& root, DrivingCameraModel model,
                 std::size_t position, bool korean_road, bool access_lane);
  void AllowFrame(std::size_t position);
  void Poll();
  void Cancel();
  std::optional<DrivingFrameResult> Frame(const SessionFrame& frame, std::size_t index) const;
  bool HasFrame(std::size_t index) const;
  bool Running() const { return worker_.Running(); }
  bool Complete() const { return complete_; }
  std::size_t Count() const { return ready_; }
  const std::string& Status() const { return status_; }
  DrivingCameraModel Model() const { return model_; }
  const std::filesystem::path& Directory() const { return output_; }

private:
  void Launch(const std::filesystem::path& root, bool use_inference_cache,
              std::optional<std::size_t> playback_start = {}, bool korean_road = false, bool access_lane = false);
  void AdvanceCount();
  bool VerifyCompletion(const std::filesystem::path& folder) const;
  std::filesystem::path cache_, inference_cache_, output_, manifest_, playback_permits_;
  std::string fingerprint_, scene_, status_;
  std::vector<std::size_t> indexes_;
  DrivingCameraModel model_ = DrivingCameraModel::YoloX;
  std::size_t ready_{}, permitted_{};
  bool complete_{};
  lidar_viewer::TrainingJob worker_;
};
}
