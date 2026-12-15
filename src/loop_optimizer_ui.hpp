#pragma once

#include "loop_graph_worker.hpp"

#include <optional>
#include <vector>

namespace perception {
LoopOptimizationResult OptimizeLoopTrajectories(const std::filesystem::path& review,
                                                const std::vector<std::filesystem::path>& estimates);
LoopOptimizationResult AnalyzeLoopImpact(const std::filesystem::path& graph, int candidate);
void ResetLoopOptimizer();
void UseSearchTrajectory(const std::filesystem::path& trajectory);
bool LoopOptimizerBusy();
std::optional<int> DrawLoopOptimizer(const std::filesystem::path& saved_review, bool awaiting_export,
                                     std::size_t approved, int selected_approved);
}
