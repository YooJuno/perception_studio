#pragma once

#include "perception/session.hpp"

namespace perception {
struct ReviewedFrameSelection {
  std::size_t index, version, accepted;
};

std::vector<ReviewedFrameSelection> FindReviewedFrames(const PreparedSession& session,
    const std::filesystem::path& labels, std::string_view scene, const std::filesystem::path& track_revision = {});
void ExportReviewedScene(const PreparedSession& session, const std::filesystem::path& labels,
    std::string_view scene, const std::vector<ReviewedFrameSelection>& selection,
    const std::filesystem::path& output, const std::filesystem::path& track_revision = {},
    const std::filesystem::path& road_labels = {});
int ExportReviewedSceneCommand(const std::vector<std::string>& args);
}
