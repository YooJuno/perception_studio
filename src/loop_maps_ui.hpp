#pragma once

#include <cstddef>
#include <filesystem>

namespace perception {
bool LoopMapsBusy();
void ResetLoopMaps();
void DrawLoopMapControls(const std::filesystem::path& graph, std::size_t poses, bool awaiting_export);
void DrawLoopMapDialog();
}
