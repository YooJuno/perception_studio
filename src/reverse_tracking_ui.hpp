#pragma once
#include "parking_sequence_ui.hpp"

namespace perception::surround
{
int ReverseStart(const nlohmann::json &report);
void ReverseView(const std::filesystem::path &images, const nlohmann::json &report, int &index,
                 PhotoRenderer photo);
} // namespace perception::surround
