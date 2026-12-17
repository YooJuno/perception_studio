#pragma once

#include <filesystem>

namespace perception {
void OpenWaymaxReview(const std::filesystem::path& report);
void OpenWaymaxExample(const std::filesystem::path& cache, bool ppo = false);
void OpenWaymaxWorkspace();
void DrawWaymaxReviewMenu(bool busy);
void DrawWaymaxReview(const std::filesystem::path& cache);
}
