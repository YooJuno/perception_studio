#pragma once

#include <filesystem>
#include <nlohmann/json_fwd.hpp>

namespace perception::surround {
using AvmPhoto = void (*)(const std::filesystem::path&, int, float, float);
void AvmAlignmentView(const nlohmann::json& report, const std::filesystem::path& folder, AvmPhoto photo);
}
