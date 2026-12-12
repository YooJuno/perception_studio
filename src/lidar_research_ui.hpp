#pragma once

#include "perception/session.hpp"

#include <memory>

namespace perception {
bool CanRunLidarResearch(const SessionFrame& frame);
void OpenLidarResearch(std::shared_ptr<const PreparedSession> session, std::size_t frame,
                       std::filesystem::path directory);
void DrawLidarResearch(bool busy);
}
