#pragma once
#include <filesystem>
#include <nlohmann/json_fwd.hpp>

namespace perception {
void ResetGapReview();
void ReleaseGapImages();
bool DrawGapReview(const std::filesystem::path& folder, const nlohmann::json& tracks,
                   const std::string& digest, int track, int observation, bool allow_open, const std::filesystem::path& source,
                   void (*open_recording)(std::filesystem::path, std::string_view));
}
