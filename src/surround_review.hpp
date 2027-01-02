#pragma once
#include "parking_recording.hpp"
#include "surround_axes_ui.hpp"
#include "surround_overlap_ui.hpp"
#include <array>
#include <filesystem>
#include <nlohmann/json_fwd.hpp>

namespace perception::surround
{
void Poll();
void CameraOverlap(const std::filesystem::path &home, const std::filesystem::path &source,
                   const nlohmann::json& frames, const OverlapPhoto& photo);
void VehicleAxes(const std::filesystem::path &home, const std::filesystem::path &source, const AxisCamera &photo);
void ProfileButton(const std::filesystem::path &home, bool busy);
const std::array<float, 4> &Geometry();
void VehicleSettings(bool path_only = false);
struct ParkingDatasetStatus {
  std::size_t frames{};
  double seconds{};
  bool preview{}, preparing{};
};
ParkingDatasetStatus InspectParkingDataset(const std::filesystem::path& home, ParkingRecording recording);
bool OpenParkingDataset(ParkingRecording recording);
bool DrawParkingDatasetPreparation(const std::filesystem::path& home, ParkingRecording recording, bool busy);
bool DrawLocalParkingImport(const std::filesystem::path& home);
const char* ParkingSceneName();
void DrawParkingScene(const std::filesystem::path &home, bool show_analysis);
void DrawTabs(const std::filesystem::path &home, const nlohmann::json &tracking, int &frame, int &camera);
void Cancel();
void Release();
} // namespace perception::surround
