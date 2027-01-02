#pragma once
#include <filesystem>
#include <nlohmann/json_fwd.hpp>

namespace perception::surround
{
void ValidateParkingSequence(const nlohmann::json &report);
using PhotoRenderer = void (*)(const std::filesystem::path &, int, float, float);
void SequenceView(const std::filesystem::path &images, const nlohmann::json &report, int &index,
                  PhotoRenderer photo, bool show_analysis);
} // namespace perception::surround
