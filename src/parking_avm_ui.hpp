#pragma once

#include <filesystem>
#include <functional>
#include <nlohmann/json_fwd.hpp>

namespace perception::surround {
using AvmPhoto = void (*)(const std::filesystem::path&, int, float, float);
void AvmAlignmentView(const nlohmann::json& report, const std::filesystem::path& folder,
                      const std::filesystem::path& measurementRoot, AvmPhoto photo, bool busy,
                      const std::function<void(int)>& openFrame, int requestedPair = -1);
}
