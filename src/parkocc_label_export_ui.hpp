#pragma once

#include <filesystem>
#include <nlohmann/json_fwd.hpp>

namespace perception::surround {
void DrawParkOccLabelExport(const std::filesystem::path& home, const nlohmann::json& recording);
void PollParkOccLabelExport();
void CancelParkOccLabelExport();
}
