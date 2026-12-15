#pragma once

#include "perception/session.hpp"
#include <memory>

namespace perception {
void OpenStaticResult(const std::filesystem::path& folder, std::string_view selected_track = {},
                      std::string_view selected_frame = {});
void OpenStaticMap(std::string scene, std::filesystem::path tracks, std::string_view profile,
                   std::filesystem::path runs);
void DrawStaticMap(const std::shared_ptr<const PreparedSession>& session, bool busy,
                   void (*open_recording)(std::filesystem::path, std::string_view));
}
