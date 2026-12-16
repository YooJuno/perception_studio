#pragma once

#include "perception/mapping_review.hpp"

#include <memory>
#include <map>

namespace perception {
void OpenMappingEvaluator(std::string scene, std::filesystem::path runs);
void OpenMappingReport(const std::filesystem::path& path, const PreparedSession& session);
void ShowMappingReportError(std::string message);
void DrawMappingMetrics(const MappingReview& report, const char* name = nullptr,
                        const std::map<std::string, double>* mapping_seconds = nullptr);
std::optional<Workspace> DrawMappingReview(const std::shared_ptr<const PreparedSession>& session, bool busy,
                                           void (*open_frame)(std::size_t, Workspace));
}
