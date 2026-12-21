#pragma once

#include "driving_calibration.hpp"

#include <future>

namespace perception {
struct DrivingCalibrationChoice {
  std::optional<DrivingCalibrationProfile> profile;
};

class DrivingCalibrationEditor {
public:
  void Reset(const std::optional<DrivingCalibrationProfile>& default_profile = {});
  void Select(std::optional<DrivingCalibrationProfile> profile);
  std::optional<DrivingCalibrationChoice> Draw(const std::filesystem::path& root, const DrivingSceneData& base,
      const DrivingSceneData& effective_scene, const SessionFrame& original, const SessionFrame& effective, bool busy);
  const std::optional<DrivingCalibrationProfile>& Active() const { return active_; }
  const std::string& Channel() const { return channel_; }
  void SelectChannel(std::string_view channel) { channel_ = channel; }

private:
  struct CameraTiming {
    std::size_t captures{}, comparisons{}, within_gate{}, mount_transforms{};
    double median_ms{}, absolute_p95_ms{};
  };

  void CollectTiming(const DrivingSceneData& base);
  void DrawTiming() const;
  std::optional<DrivingCalibrationProfile> active_;
  std::vector<DrivingCalibrationProfile> profiles_;
  std::vector<CameraCalibrationChange> draft_;
  std::map<std::string, CameraTiming> timing_;
  std::future<DrivingCalibrationProfile> saving_;
  std::filesystem::path saving_recording_;
  std::string saving_scene_, save_error_;
  std::array<char,81> name_{};
  std::string channel_, input_camera_, default_id_;
  std::array<float,3> translation_{}, rotation_{};
  std::array<float,4> intrinsics_{}, raw_intrinsics_{};
  std::array<float,5> distortion_{};
  float time_offset_ms_{};
  int lens_{};
  bool loaded_{}, timing_loaded_{}, set_intrinsics_{}, dirty_{};
};
}
