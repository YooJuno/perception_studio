#pragma once

#include "perception/mapping_review.hpp"

#include <memory>

namespace perception {
void OpenMappingEvaluator(std::string scene, std::filesystem::path runs);
void OpenMappingReport(const std::filesystem::path& path, const PreparedSession& session);
void ShowMappingReportError(std::string message);
std::optional<Workspace> DrawMappingReview(const std::shared_ptr<const PreparedSession>& session, bool busy,
                                           void (*open_frame)(std::size_t, Workspace));
}
