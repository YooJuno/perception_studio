#pragma once

#include "vehicle_returns.hpp"
#include <imgui.h>

namespace perception {
bool ChooseVehicleCamera(const SessionFrame& frame, const ReviewBox& focus);
struct VehicleCameraUse {
  std::string channel;
  bool overlay{};
};
VehicleCameraUse DrawVehicleCamera(const ImVec2& size, const ReviewBox& vehicle, const ReviewBox* reference,
                              const VehicleScan& scan, double* load_seconds = nullptr);
void ReleaseVehicleCamera();
}
