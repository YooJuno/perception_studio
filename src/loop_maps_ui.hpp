#pragma once

#include <filesystem>

namespace perception {
bool LoopMapsBusy();
float LoopMapVoxel();
void ResetLoopMaps();
void OpenSavedLoopMaps(const std::filesystem::path& file, bool standalone = true);
void PickSavedLoopMaps(const std::filesystem::path& start, bool standalone = true);
void OpenLoopMapUpdate(const std::filesystem::path& graph, float voxel = .4f, bool standalone = true);
void DrawLoopMapControls(const std::filesystem::path& graph, bool awaiting_export);
void DrawLoopMapDialog(bool standalone = false);
}
