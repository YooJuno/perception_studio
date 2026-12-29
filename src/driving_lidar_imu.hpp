#pragma once

#include "perception/session.hpp"
#include "lidar_viewer/display_alignment.hpp"

#include <Eigen/Core>
#include <future>

namespace perception {
lidar_viewer::FrameImuData ReadPrecedingImu(const lidar_viewer::ImuTimeline& timeline, std::int64_t stamp,
                                            const std::string& lidar_frame);

class DrivingLidarImu {
public:
  void Reset();
  void UpdateRecording(const SessionFrame& frame);
  void UseRecording(const std::filesystem::path& manifest);
  void UseFrame(const std::optional<lidar_viewer::FrameImuData>& imu);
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
  lidar_viewer::DisplayAlignment alignment_;
};
}
