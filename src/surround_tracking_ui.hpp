#pragma once

#include <filesystem>

namespace perception {
void OpenSurroundTracking();
void DrawSurroundTracking(const std::filesystem::path& home);
void ReleaseSurroundTracking();
}
