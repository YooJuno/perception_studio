#pragma once
#include <filesystem>
#include <nlohmann/json.hpp>

namespace perception {
inline constexpr const char* kGraspMethods[]{"source", "source_opening", "paired_depth", "paired_opening"};
inline constexpr const char* kGraspRoles[]{"source", "support", "test"};
inline constexpr const char* kGraspResults[]{"clear", "collision", "empty", "insufficient_target", "no_selection"};

nlohmann::json ReadGraspJson(const std::filesystem::path& path, const std::string& expected = {},
                             std::string* digest = nullptr);
void ValidateGraspFolds(const nlohmann::json& report);
void ValidateGraspStudy(const nlohmann::json& study);
const nlohmann::json& GraspView(const nlohmann::json& report, const nlohmann::json& fold, const char* role);
}
