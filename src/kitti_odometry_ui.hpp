#pragma once

#include <filesystem>
#include <optional>

namespace perception
{
void OpenKittiOdometry();
std::optional<std::filesystem::path> DrawKittiOdometry(const std::filesystem::path &datasets, bool busy);
} // namespace perception
