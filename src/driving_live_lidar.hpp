#pragma once

#include "lidar_viewer/live_io.hpp"

namespace perception {
class DrivingLiveLidar {
public:
  void DrawControls(const std::filesystem::path& recording_root);
  std::unique_ptr<lidar_viewer::LiveFrame> TakeLatest();
  bool Connected() const { return session_.Active(); }
  void Disconnect();

private:
  lidar_viewer::LiveSession session_;
  lidar_viewer::LiveOptions ros_;
  lidar_viewer::DirectLiveOptions direct_;
  int source_{}, port_{}, auxiliary_port_{}, model_{};
  bool frozen_{}, has_frame_{};
  std::string error_;
};
}
