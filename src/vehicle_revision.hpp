#pragma once

#include "track_review.hpp"

namespace perception {
using VehicleFrame = std::array<std::string, 4>; // scene, profile, track, frame
struct VehiclePick {
  std::string method;
  nlohmann::json preview;
};
using VehiclePicks = std::map<VehicleFrame, VehiclePick>;
struct VehicleChange {
  TrackReviewLocation location;
  ReviewBox original;
  std::string method, scan_sha256;
  double shift_m{}, rotation_deg{};
  enum class Decision { Pending, Accept, Restore } decision{};
};
struct VehicleReview {
  TrackReview tracks;
  std::vector<VehicleChange> changes;
  std::filesystem::path file;
  std::string digest;
};

std::string IndexSha256(std::string_view contents);
const char* VehicleTransform(std::string_view method);
std::pair<double, double> VehicleDelta(const nlohmann::json& matrix);
std::filesystem::path SaveVehicleDraft(const std::filesystem::path& folder, const VehiclePicks& picks,
                                      std::string_view expected_index);
VehicleReview ReadVehicleDraft(const std::filesystem::path& path);
std::filesystem::path ExportVehicleDecisions(const VehicleReview& review);
int DraftVehicleCommand(const std::filesystem::path& folder, const std::filesystem::path& choices);
void DrawVehicleReview();
void OpenVehicleDraft(const std::filesystem::path& path);
}
