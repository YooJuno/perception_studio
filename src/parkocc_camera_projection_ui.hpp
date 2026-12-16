#pragma once

#include <filesystem>
#include <nlohmann/json_fwd.hpp>

namespace perception::surround {
void DrawParkOccCameraProjection(const nlohmann::json& report, const std::filesystem::path& folder);
void PollParkOccPointExport();
void CancelParkOccPointExport();
void ReleaseParkOccCameraProjection();
}
