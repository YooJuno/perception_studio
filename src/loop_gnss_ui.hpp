#pragma once

#include "loop_graph_worker.hpp"
#include <optional>

namespace perception {
LoopOptimizationResult FuseLoopGnss(const std::filesystem::path& graph, const std::filesystem::path& observations,
                                   double outage_seconds, double minimum_sigma);
void ResetLoopGnss();
std::optional<LoopOptimizationResult> PollLoopGnss();
bool LoopGnssBusy();
void DrawLoopGnss(const std::filesystem::path& graph, bool disabled);
void DrawLoopGnssResult(const nlohmann::json& report);
}
