#pragma once

#include "industrial_segmentation.hpp"

namespace perception::industrial {
std::optional<cv::Point> DrawMaskPreview(const SegmentedFrame& frame, int& selected, bool& dirty, bool point_prompt);
void ReleaseMaskPreview();
}
