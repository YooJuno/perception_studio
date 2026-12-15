#pragma once

#include "session_review_bundle.hpp"

#include <memory>

namespace perception {
void OpenReviewedSceneExport(std::shared_ptr<const PreparedSession> session,
    const std::filesystem::path& labels, std::string scene, const std::filesystem::path& track_revision = {});
void DrawReviewedSceneExport(const std::filesystem::path& road_reports_root);
}
