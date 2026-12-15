#pragma once

#include "session_labels.hpp"
#include <imgui.h>

namespace perception {
bool ChooseVehicleCamera(const SessionFrame& frame, const ReviewBox& focus);
std::string DrawVehicleCamera(const ImVec2& size, const ReviewBox& vehicle, const ReviewBox* reference,
                              double* load_seconds = nullptr);
void ReleaseVehicleCamera();
}
