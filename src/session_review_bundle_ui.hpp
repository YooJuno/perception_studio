#pragma once

#include "session_review_bundle.hpp"

#include <memory>

namespace perception {
void OpenReviewedSceneExport(std::shared_ptr<const PreparedSession> session,
    const std::filesystem::path& labels, std::string scene);
void DrawReviewedSceneExport();
}
