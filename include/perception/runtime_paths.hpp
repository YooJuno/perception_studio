#pragma once

#include <filesystem>

namespace perception {

const std::filesystem::path& ToolsDirectory();
std::filesystem::path PythonExecutable();

} // namespace perception
