#pragma once

#include "perception/workspace.hpp"

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace perception {
struct LidarCaptureIndex;
enum class MetadataState { Missing, Invalid, Available };

struct SessionCameraGeometry {
  std::array<double, 9> intrinsics;
  std::array<double, 16> camera_from_lidar;
  std::array<int, 2> image_size;
  std::optional<std::array<double, 16>> camera_from_lidar_same_time{};
};

struct SessionCamera {
  std::string channel;
  std::filesystem::path image;
  std::optional<std::int64_t> timestamp_ns;
  std::string timestamp_domain;
  MetadataState calibration = MetadataState::Missing;
  std::optional<SessionCameraGeometry> geometry;
  std::string calibration_id;
  std::optional<std::int64_t> source_timestamp_ns;
};

struct SessionFrame {
  std::string scene;
  std::string token;
  std::string dataset;
  std::filesystem::path scan;
  std::optional<std::int64_t> timestamp_ns;
  std::string timestamp_domain;
  std::vector<SessionCamera> cameras;
  std::optional<std::int64_t> ego_timestamp_ns;
  std::string ego_timestamp_domain;
  MetadataState ego_pose = MetadataState::Missing;
  MetadataState lidar_pose = MetadataState::Missing;
  std::optional<std::array<double, 16>> world_from_lidar;
  std::optional<std::array<double, 16>> world_from_ego;
  std::optional<std::array<double, 16>> detector_from_lidar;
  std::shared_ptr<LidarCaptureIndex> capture;
  std::size_t capture_index{};
};

struct PreparedSession {
  std::filesystem::path manifest;
  std::vector<SessionFrame> frames;
};

PreparedSession ReadPreparedSession(const std::filesystem::path& source);
std::filesystem::path SessionLabelDirectory(const SessionFrame& frame, const std::filesystem::path& root);
std::filesystem::path LocalSessionLabels(const PreparedSession& session);
std::vector<std::string> SessionInput(const SessionFrame& frame, Workspace workspace,
                                      const std::filesystem::path& review_root = {},
                                      std::string_view camera_channel = {});
void DrawSessionMenu(bool busy);
std::optional<Workspace> DrawSessionDialog(Workspace current, bool busy);
int MapPreparedSession(const std::vector<std::string>& args);
}
