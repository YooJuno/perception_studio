#pragma once

#include "perception/session.hpp"

#include <lidar_viewer/roi.hpp>

#include <future>
#include <memory>

namespace perception {
struct CameraRgb {
  // One packed 0xRRGGBB value per displayed point. Black is valid, -1 is unmatched.
  std::vector<std::int32_t> pixels;
  std::size_t matched{};
  std::size_t calibrated{};
  std::size_t decoded{};
  bool failed{};
};

CameraRgb ColorLidarPoints(const SessionFrame& capture, const FrameData& display,
                           const lidar_viewer::RoiCoordinateFrame& coordinates, const std::string& channel);
CameraRgb ColorLidarPoints(const std::vector<SessionCamera>& cameras, const std::vector<KittiPoint>& points,
                           const lidar_viewer::RoiCoordinateFrame& coordinates, const std::string& channel);

// Snapshot taken before submitting geometry to the existing playback worker.
struct CameraRgbJob {
  SessionFrame capture;
  std::string channel;
  CameraRgb colors;
};

// The viewer uses a separate, single outstanding request for edits to a paused frame.
class CameraRgbView {
public:
  std::string channel;
  bool matched_only{};

  // Returns true when the renderer needs to replace its per-point attribute.
  bool Update(const SessionFrame* capture, const std::shared_ptr<const FrameData>& display,
              const lidar_viewer::RoiCoordinateFrame& coordinates);
  void Adopt(CameraRgbJob job, const std::shared_ptr<const FrameData>& display);
  const CameraRgb& result() const { return current_; }
  bool ready() const { return current_.decoded != 0; }
  bool loading() const { return requested_ && !complete_; }
  void DrawControls(const SessionFrame* capture);

private:
  CameraRgb current_;
  std::weak_ptr<const FrameData> display_;
  std::string channel_, scene_, token_;
  std::future<CameraRgb> pending_;
  bool requested_{};
  bool pending_is_current_{};
  bool complete_{};
};
}  // namespace perception
