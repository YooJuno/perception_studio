#pragma once

#include "session_review_bundle.hpp"

#include <functional>
#include <memory>

namespace perception {
void OpenReviewedSceneExport(std::shared_ptr<const PreparedSession> session,
    const std::filesystem::path& labels, std::string scene, const std::filesystem::path& track_revision = {},
    std::optional<std::size_t> initial_frame = {}, std::function<void()> resume = {});
void DrawReviewedSceneExport(const std::filesystem::path& road_reports_root);
}
