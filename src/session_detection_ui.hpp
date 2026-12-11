#pragma once

#include "perception/session.hpp"

#include <memory>

namespace perception {
bool CanDetectScene(const PreparedSession& session, std::size_t frame);
void OpenSceneDetection(std::shared_ptr<const PreparedSession> session, std::size_t frame);
void DrawSceneDetection(const std::filesystem::path& cache);
}
