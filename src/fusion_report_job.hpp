#pragma once

#include <lidar_viewer/training_job.hpp>

#include <array>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace perception {
class FusionReportJob {
public:
  void Start(const std::filesystem::path& manifest, const std::filesystem::path& reports_root,
             const std::filesystem::path& lcf3d_run = {});
  void StartSubmission(const std::filesystem::path& manifest, const std::filesystem::path& reports_root,
                       const std::filesystem::path& submission, const std::filesystem::path& comparison = {},
                       const std::filesystem::path& current_report = {});
  void StartEvaluation(const std::filesystem::path& manifest, const std::filesystem::path& reports_root,
                       const std::filesystem::path& current_report, const std::filesystem::path& evaluation_directory);
  void StartRoadLabels(const std::filesystem::path& manifest, const std::filesystem::path& reports_root,
                       const std::filesystem::path& cache, const std::string& scene);
  void StartArgoverse2RoadLabels(const std::filesystem::path& manifest, const std::filesystem::path& datasets,
                                 const std::filesystem::path& reports_root, const std::string& scene);
  void StartArgoverse2Detection(const std::filesystem::path& manifest, const std::filesystem::path& reports_root,
                                const char* model, const char* comparison, float score);
  void StartArgoverse2Rescore(const std::filesystem::path& manifest, const std::filesystem::path& reports_root,
                             const std::filesystem::path& saved, float score);
  void StartVectorMapReview(const std::filesystem::path& manifest, const std::filesystem::path& reports_root,
                            const std::filesystem::path& predictions, const std::filesystem::path& reference,
                            const std::string& model);
  enum class ParkingSet { Full, Quick, Slanted };
  void StartParking(const std::filesystem::path& home, ParkingSet samples, bool vps);
  void StartGapReconstruction(const std::filesystem::path& folder, bool verify);
  void StartReverseTracking(const std::filesystem::path& home, bool surround);
  void StartReverseManeuvers(const std::filesystem::path& home, bool surround, const std::filesystem::path& report,
                             float wheelbase, float steering_ratio);
  void StartParkingGaps(const std::filesystem::path& home);
  void StartParkingSequence(const std::filesystem::path& home, bool quick, bool firstRecording);
  void StartVehicleQuality(const std::filesystem::path& effort, const std::string& draft_digest,
                           const std::filesystem::path& dataset = {});
  void StartParkingClip(const std::filesystem::path& home, const std::filesystem::path& folder);
  void StartParkingAvm(const std::filesystem::path& home, const std::filesystem::path& source = {}, int frame = 0);
  void StartParkOccAvm(const std::filesystem::path& home);
  void StartParkOccOdometry(const std::filesystem::path& home, const std::filesystem::path& runs);
  void StartOccTrack360(const std::filesystem::path& home, const std::filesystem::path& runs, int drive);
  void StartOccTrack360Odometry(const std::filesystem::path& home, const std::filesystem::path& runs);
  void StartOccTrack360StaticMap(const std::filesystem::path& source, const std::filesystem::path& runs);
  void StartOccTrack360GroundMap(const std::filesystem::path& source, const std::filesystem::path& runs,
                                 const std::array<float,2>& height);
  void StartOccTrack360Sensors(const std::filesystem::path& home, int drive, int frame, std::uint32_t track);
  void StartOccTrack360ImageExport(const std::filesystem::path& home, const std::filesystem::path& destination,
                                   int drive, int frame);
  void StartOccTrack360PointExport(const std::filesystem::path& home, const std::filesystem::path& source,
                                   const std::filesystem::path& destination, const std::array<int,3>& range, bool adjacent);
  void StartOccTrack360TrainingExport(const std::filesystem::path& home, const std::filesystem::path& source,
                                      const std::filesystem::path& destination, const std::array<int,3>& range);
  void StartArgoverse2Import(const std::filesystem::path& datasets, const std::string& scene);
  void StartParkOccCameraProjection(const std::filesystem::path& home, const std::filesystem::path& manifest,
                                   int frame, const std::string& digest);
  void StartParkOccLabelExport(const std::filesystem::path& home, const std::filesystem::path& manifest,
                             const std::filesystem::path& destination, const std::array<int, 3>& range,
                             const std::string& digest);
  void StartParkOccOccupancy(const std::filesystem::path& home, const std::filesystem::path& manifest,
                            int frame, const std::string& digest, const std::array<float, 2>& heights,
                            bool adjacent);
  void StartParkOccRegisteredMap(const std::filesystem::path& manifest, const std::filesystem::path& runs,
                                 const std::array<int,3>& range, std::optional<float> center, float half_width,
                                 const std::array<float,2>& heights, int votes);
  void StartParkingAvmScan(const std::filesystem::path& home, const std::filesystem::path& source,
                           const std::filesystem::path& scans, const std::array<int,3>& range,
                           const std::string& manifest_digest);
  std::string SurroundProgress() const;
  std::string ParkOccOdometryProgress() const;
  void StartMotion(const std::filesystem::path& home, const std::array<float,4>& geometry, bool tracking = false);
  void StartAxes(const std::filesystem::path& home, const std::filesystem::path& source);
  void StartProfile(const std::filesystem::path& home, bool parallel);
  void StartLabelScores(const std::filesystem::path& home, bool full);
  void StartSemantics(const std::filesystem::path& home, const std::string& sample);
  void StartSurroundOverlap(const std::filesystem::path& home, const std::filesystem::path& source);
  void StartSurroundTracking(const std::filesystem::path& home);
  void StartSurroundDetectionTracking(const std::filesystem::path& home, const std::filesystem::path& report);
  void StartCameraConfirmation(const std::filesystem::path& manifest, const std::filesystem::path& reports_root,
                               const std::filesystem::path& report, bool av2, bool recover = false);
  void StartCameraFrameExport(const std::filesystem::path& manifest, const std::filesystem::path& reports_root,
                              const std::string& scene, const std::string& frame, const std::string& camera,
                              const std::filesystem::path& comparison, bool all_cameras,
                              const std::string& last_frame = {});
  void StartSensorFeedback(const std::filesystem::path& manifest, const std::filesystem::path& reports_root,
                           const std::filesystem::path& comparison, bool neural,
                           const std::filesystem::path& cuda_environment);
  void StartSensorReview(const std::filesystem::path& manifest, const std::filesystem::path& reports_root,
                         const std::filesystem::path& kitti_root, bool filter_poses);
  void StartAlpamayoReview(const std::filesystem::path& manifest, const std::filesystem::path& reports_root,
                           const std::filesystem::path& associations, int trajectory_set, int sample);
  void StartOccupancyForecast(const std::filesystem::path& manifest, const std::filesystem::path& reports_root,
                               const std::filesystem::path& labels, const std::string& scene,
                               const std::vector<std::filesystem::path>& tracks);
  void StartOccupancyStress(const std::filesystem::path& manifest, const std::filesystem::path& reports_root,
                             const std::filesystem::path& labels, const std::string& scene);
  void StartLoWorld(const std::filesystem::path& manifest, const std::filesystem::path& reports_root,
                    const std::filesystem::path& labels, const std::string& scene);
  void StartDriveMa(const std::filesystem::path& cache, const std::filesystem::path& predictions, int repeat);
  void RunDriveMa(const std::filesystem::path& cache, const std::filesystem::path& images,
                  const std::filesystem::path& checkpoint, int captures);
  void StartGraspReview(const std::filesystem::path& cache, const std::filesystem::path& dataset, int instance = 2);
  void StartGraspReach(const std::filesystem::path& cache, const std::filesystem::path& report,
                       const std::array<float, 5>& fixture, const std::vector<std::array<float, 6>>& equipment);
  bool Active() const;
  std::optional<std::filesystem::path> Poll();
  void Cancel();

private:
  void StartReport(const std::filesystem::path& manifest, const std::filesystem::path& reports_root,
                   const std::vector<std::string>& options, const char* script_name = "fusion_comparison.py");
  lidar_viewer::TrainingJob worker_;
  std::filesystem::path output_;
};
}
