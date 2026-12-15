#pragma once

#include <filesystem>

namespace perception {
void OpenNavsimTraining();
void DrawNavsimTraining(const std::filesystem::path& cache, bool busy);
}
