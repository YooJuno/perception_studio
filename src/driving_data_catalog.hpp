#pragma once

#include "perception/session.hpp"
#include "perception/lidar_input.hpp"
#include "parking_recording.hpp"

#include <memory>
#include <map>

namespace lidar_viewer { struct ExampleDefinition; }

namespace perception {
inline constexpr double DrivingCameraSyncLimitMs = 75.;

std::optional<double> DrivingCameraOffsetMs(const SessionFrame& frame, const SessionCamera& camera);
bool HasDrivingCameraImage(const SessionCamera& camera);
bool HasDrivingScan(const SessionFrame& frame);
bool HasSynchronizedDrivingCamera(const SessionFrame& frame);

struct DrivingSceneData {
  std::shared_ptr<const PreparedSession> recording;
  std::string title;
  std::string dataset;
  std::string scene;
  std::string split;
  std::vector<std::size_t> frames;
  std::size_t paired_frames{}, synchronized_frames{}, images{}, scans{}, ego_poses{}, detector_ready{}, official_labels{}, local_labels{};
  std::map<std::string, std::size_t> class_frames;
  std::optional<double> duration_seconds;
  std::optional<std::uintmax_t> sensor_bytes;
  bool CanMap() const { return scans >= 2; }
  bool Playable() const { return scans || images; }
};

enum class SensorGroup { All, CameraLidar, CameraOnly, LidarOnly, Missing };

enum class PairedSample { None, Frame, Sequence };

struct DrivingDatasetInfo {
  std::string contents, homepage, license, license_url;
  PairedSample paired{PairedSample::None};
};

struct DrivingDatasetEntry {
  DrivingDatasetInfo info;
  std::string dataset, title;
  SensorGroup sensors{SensorGroup::Missing};
  std::optional<std::size_t> local;
  std::string source, keywords;
  const lidar_viewer::ExampleDefinition* example{};
  std::vector<const lidar_viewer::ExampleDefinition*> lengths;
  std::uintmax_t download_bytes{};
  bool cached{}, imu{};
  std::optional<ParkingRecording> parking;
  bool Available() const { return local.has_value() || cached; }
};

struct DrivingDataCatalog {
  std::vector<DrivingSceneData> scenes;
  std::vector<DrivingDatasetEntry> entries;
  std::vector<std::string> problems;
};

DrivingDataCatalog ReadDrivingDataCatalog(const std::filesystem::path& datasets,
                                          std::shared_ptr<const PreparedSession> active = {});
std::vector<DrivingSceneData> IndexDrivingRecording(std::shared_ptr<const PreparedSession> session);
PreparedSession OpenLocalDrivingRecording(const std::filesystem::path& datasets, LidarInput input);
void RegisterDrivingRecording(const std::filesystem::path& datasets, const std::filesystem::path& manifest);
bool IsRegisteredDrivingRecording(const std::filesystem::path& datasets, const std::filesystem::path& manifest);
void UnregisterDrivingRecording(const std::filesystem::path& datasets, const std::filesystem::path& manifest);
}
