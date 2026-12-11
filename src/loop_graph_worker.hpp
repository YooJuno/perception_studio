#pragma once

#include <filesystem>
#include <nlohmann/json.hpp>
#include <vector>

namespace perception {
struct LoopOptimizationResult {
  std::filesystem::path directory;
  nlohmann::json report;
};

LoopOptimizationResult RunLoopGraphTool(const char* script, const std::filesystem::path& source,
                                        const std::filesystem::path& runs, const char* output_directory,
                                        const std::vector<std::filesystem::path>& options = {});
LoopOptimizationResult ReadStoredLoopGraph(const std::filesystem::path& summary,
                                           const std::filesystem::path& review, std::size_t approved);
}
