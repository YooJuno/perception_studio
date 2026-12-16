#pragma once

#include "parking_avm_ui.hpp"

namespace perception::surround {
void DrawAvmGrid(const nlohmann::json& report, const std::filesystem::path& folder, AvmPhoto photo);
void PollAvmGridExport();
void CancelAvmGridExport();
}
