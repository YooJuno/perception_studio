#pragma once

#include <filesystem>

namespace perception {
void DrawDashcam(const std::filesystem::path& root);
void ReleaseDashcam();
}
