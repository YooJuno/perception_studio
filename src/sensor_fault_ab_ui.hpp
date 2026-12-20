#pragma once

#include "perception/session.hpp"

#include <memory>

namespace perception {
bool CanRunSensorFaultAB(const PreparedSession& session, std::size_t frame);
void OpenSensorFaultAB(std::shared_ptr<const PreparedSession> session, std::size_t frame);
void DrawSensorFaultAB(const std::filesystem::path& directory);
}
