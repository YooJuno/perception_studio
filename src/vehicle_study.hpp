#pragma once

#include "vehicle_revision.hpp"
#include <cstdint>
#include <set>

namespace perception {
// One pass per starting pose. Only completed pairs enter the comparison.
struct VehicleAttempt {
  std::size_t change{};
  bool proposed{};
  std::array<float, 4> adjustment{}; // forward, left, up (cm), heading (degrees)
  double seconds{};
  unsigned edits{};
  bool skipped{};
  std::set<std::string> camera_channels, overlay_channels;
};

class VehicleStudy {
public:
  VehicleStudy(const VehicleReview& review, std::uint32_t seed);
  bool Done() const { return current_ == attempts_.size(); }
  bool Active() const { return active_; }
  std::size_t Index() const { return current_; }
  std::size_t Count() const { return attempts_.size(); }
  const VehicleAttempt& Current() const { return attempts_.at(current_); }
  void Resume(double now);
  void Pause() { active_ = false; }
  void Tick(double now, bool focused, bool input);
  void Adjust(const std::array<float,4>& values, bool committed);
  void Finish(bool skip);
  void ExcludeCameraLoad(double seconds);
  void RecordCamera(const std::string& channel, bool overlay = false);
  nlohmann::json Report(const VehicleReview& review) const;
private:
  std::string digest_;
  std::uint32_t seed_;
  std::vector<VehicleAttempt> attempts_;
  std::size_t current_{};
  bool active_{};
  double last_{}, activity_{};
};

const ReviewBox& StartingBox(const VehicleReview& review, const VehicleAttempt& attempt);
ReviewBox AdjustedBox(const ReviewBox& box, const VehicleAttempt& attempt);
std::filesystem::path LatestVehicleDraft(const std::filesystem::path& scenes);
std::filesystem::path SaveVehicleStudy(const VehicleReview& review, const VehicleStudy& study);
}
