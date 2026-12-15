#pragma once

#include "perception/session.hpp"

#include <memory>

namespace perception {
void OpenNuScenesTrackReview(std::shared_ptr<const PreparedSession> session, std::size_t frame,
                             const std::filesystem::path& run, bool coverage = false);
void DrawNuScenesTrackReview(const std::filesystem::path& static_runs);
}
