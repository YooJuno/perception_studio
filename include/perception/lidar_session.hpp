#pragma once

#include "perception/session.hpp"

#include <lidar_viewer/data_io.hpp>

#include <cstddef>
#include <optional>
#include <vector>

namespace perception {
void OpenElevatorLioExamples();
bool TakeElevatorLioExamplesRequest();
struct LidarSessionSource {
  std::vector<FrameHandle> frames;
  std::size_t selected{};
  std::filesystem::path manifest;
  std::string name;
  double frames_per_second{};
};

struct NativeLidarView {
  std::vector<FrameHandle> frames;
  std::size_t selected{};
  std::filesystem::path source;
  std::string profile;
};

FrameHandle MakeLidarFrame(const SessionFrame& frame);
std::vector<FrameHandle> MakeLidarFrames(const std::vector<const SessionFrame*>& frames,
                                         std::size_t begin, std::size_t end);
bool AttachPreparedMotion(const PreparedSession& session, const SessionFrame& scene,
                          std::vector<FrameHandle>& frames);
std::optional<LidarSessionSource> PreparedLidarScene();
std::optional<FrameHandle> PreparedLidarFrame();
std::optional<std::string> PreparedLidarProfile();
bool TakeDrivingScan3DRequest();
const SessionFrame* MatchedLidarFrame(const FrameHandle& frame, std::size_t index);
void SyncPreparedLidarFrame(const FrameHandle& frame, std::size_t index);
void RememberNativeLidarView(const std::vector<FrameHandle>& frames, std::size_t selected,
                             const std::filesystem::path& source, const std::string& profile);
std::optional<NativeLidarView> TakeNativeLidarView();
}
