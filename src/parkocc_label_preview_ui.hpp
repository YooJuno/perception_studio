#pragma once

#include <filesystem>

namespace perception::surround {
void DrawParkOccLabelPreview(const std::filesystem::path& folder);
void ReleaseParkOccLabelPreview();
}
