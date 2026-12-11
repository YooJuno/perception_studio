#pragma once

#include "loop_graph_worker.hpp"

namespace perception {
LoopOptimizationResult EvaluateLoopRpe(const std::filesystem::path& graph);
void ResetLoopRpe();
bool LoopRpeBusy();
void PollLoopRpe();
void DrawLoopRpe(const std::filesystem::path& graph, bool stale);
}
