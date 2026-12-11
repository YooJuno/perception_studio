#pragma once

#include "perception/session.hpp"

#include <lidar_viewer/data_io.hpp>

#include <cstddef>
#include <optional>
#include <vector>

namespace perception {
struct LidarSessionSource {
  std::vector<FrameHandle> frames;
  std::size_t selected{};
  std::filesystem::path manifest;
  std::string name;
  double frames_per_second{};
};

std::vector<FrameHandle> MakeLidarFrames(const std::vector<const SessionFrame*>& frames,
                                         std::size_t begin, std::size_t end);
bool AttachPreparedMotion(const PreparedSession& session, const SessionFrame& scene,
                          std::vector<FrameHandle>& frames);
std::optional<LidarSessionSource> PreparedLidarScene();
std::optional<std::string> PreparedLidarProfile();
void SyncPreparedLidarFrame(const FrameHandle& frame, std::size_t index);
}
