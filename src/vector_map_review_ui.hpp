#pragma once

#include "perception/session.hpp"

#include <memory>

namespace perception {
void OpenVectorMapReview(const std::filesystem::path& path);
void DrawVectorMapReviewMenu(bool busy);
void DrawVectorMapReview(const std::shared_ptr<const PreparedSession>& session, const std::filesystem::path& reports_root);
void ReleaseVectorMapReview();
}
