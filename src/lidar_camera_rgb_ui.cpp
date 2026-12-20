#include "perception/lidar_camera_rgb.hpp"

#include <imgui.h>

namespace perception {
void CameraRgbView::DrawControls(const SessionFrame* capture)
{
  if (!capture || capture->cameras.empty()) {
    ImGui::TextWrapped("Open a recording with calibrated camera images to use Camera RGB.");
    return;
  }
  ImGui::SetNextItemWidth(-1);
  if (ImGui::BeginCombo("##RgbChannel", channel.empty() ? "All cameras" : channel.c_str())) {
    if (ImGui::Selectable("All cameras", channel.empty())) channel.clear();
    for (const auto& camera : capture->cameras) {
      if (!camera.geometry || camera.calibration != MetadataState::Available) continue;
      if (ImGui::Selectable(camera.channel.c_str(), channel == camera.channel)) channel = camera.channel;
    }
    ImGui::EndCombo();
  }
  if (loading() || !complete_ || channel_ != channel) {
    ImGui::TextDisabled("Matching camera pixels...");
  } else if (current_.failed) {
    ImGui::TextWrapped("Could not load camera colors for this frame.");
  } else if (!current_.calibrated) {
    ImGui::TextWrapped("No valid camera calibration for this frame or selection.");
  } else if (!ready()) {
    ImGui::TextWrapped("Camera image missing or incompatible with calibration.");
  } else {
    ImGui::TextDisabled("%zu / %zu points", current_.matched, current_.pixels.size());
    if (current_.decoded < current_.calibrated)
      ImGui::TextDisabled("%zu / %zu images available", current_.decoded, current_.calibrated);
    ImGui::Checkbox("Matched points only", &matched_only);
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Hide gray points without a camera pixel.");
  }
}
}  // namespace perception
