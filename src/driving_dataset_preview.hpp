#pragma once

#include "driving_downloads.hpp"

namespace perception {
// Only the selected confirmation owns a clip. Closing it never cancels a download.
void DrawDatasetPreview(const DatasetAction& item, const std::filesystem::path& datasets);
void PollDatasetPreview();
void ReleaseDatasetPreview();
}
