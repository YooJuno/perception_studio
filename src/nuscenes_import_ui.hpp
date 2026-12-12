#pragma once

#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace perception {
void OpenNuScenesMiniDownload();
void OpenNuScenesImport(const std::filesystem::path& folder, bool start = false,
                        const std::string& release = {}, const std::vector<std::string>& scenes = {});
std::optional<std::filesystem::path> DrawNuScenesImport(const std::filesystem::path& cache, bool busy);
std::optional<std::filesystem::path> DrawImportedNuScenes(const std::filesystem::path& cache);
}
