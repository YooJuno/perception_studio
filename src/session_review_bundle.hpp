#pragma once

#include "perception/session.hpp"

namespace perception {
struct ReviewedFrameSelection {
  std::size_t index, version, accepted;
};

std::vector<ReviewedFrameSelection> FindReviewedFrames(const PreparedSession& session,
    const std::filesystem::path& labels, std::string_view scene);
void ExportReviewedScene(const PreparedSession& session, const std::filesystem::path& labels,
    std::string_view scene, const std::vector<ReviewedFrameSelection>& selection,
    const std::filesystem::path& output);
int ExportReviewedSceneCommand(const std::vector<std::string>& args);
}
