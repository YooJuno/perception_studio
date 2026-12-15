#pragma once

#include "perception/session.hpp"

#include <memory>

namespace perception {
bool CanRunLidarResearch(const SessionFrame& frame);
const char* LidarResearchLabel(const SessionFrame& frame);
void OpenLidarResearch(std::shared_ptr<const PreparedSession> session, std::size_t frame,
                       std::filesystem::path directory, bool inlier = false);
void DrawLidarResearch(bool busy);
}
