#pragma once

#include "perception/session.hpp"
#include "lidar_viewer/imu_alignment.hpp"

#include <Eigen/Core>
#include <future>

namespace perception {
class DrivingLidarImu {
public:
  void Reset();
  void UpdateRecording(const SessionFrame& frame);
  void UseRecording(const std::filesystem::path& manifest);
  void UseLive(const std::optional<lidar_viewer::FrameImuData>& imu);
  bool DrawControls();
  Eigen::Matrix4d Level(const Eigen::Matrix4d& ego) const;
  bool Active() const { return enabled_ && result_.applied; }

private:
  struct Source {
    std::filesystem::path manifest;
    std::shared_ptr<const lidar_viewer::ImuTimeline> timeline;
    std::string error;
    std::uint64_t revision{};
  };
  void UpdateMeasurement();
  std::filesystem::path manifest_;
  std::future<Source> load_;
  Source source_;
  std::uint64_t revision_{};
  bool requested_{}, enabled_{};
  std::optional<lidar_viewer::FrameImuData> measurement_;
  lidar_viewer::ImuMountSettings mount_;
  lidar_viewer::ImuLevelingResult result_;
};
}
