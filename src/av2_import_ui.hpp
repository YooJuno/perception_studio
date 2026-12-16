#pragma once

#include <filesystem>
#include <optional>
#include <string_view>

namespace perception {
void OpenArgoverse2Import();
const char* Argoverse2RecordingName(std::string_view log);
std::optional<std::filesystem::path> DrawArgoverse2Import(const std::filesystem::path& datasets, bool busy);
}
