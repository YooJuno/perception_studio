#pragma once

#include "perception/session.hpp"

#include <memory>

namespace perception {
struct SavedComparison;
enum class SensorFaultPreset { Auto, MiniOffline, TwoSweep, Detail, MiniVehicle };
bool CanRunSensorFaultAB(const PreparedSession& session, std::size_t frame);
void OpenSensorFaultAB(std::shared_ptr<const PreparedSession> session, std::size_t frame,
                       SensorFaultPreset preset = SensorFaultPreset::Auto);
void OpenSavedSensorFaultAB(const SavedComparison& comparison);
void DrawSensorFaultAB(const std::filesystem::path& directory);
}
