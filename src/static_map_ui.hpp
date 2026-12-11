#pragma once

#include "perception/session.hpp"
#include <memory>

namespace perception {
void OpenStaticMap(std::string scene, std::filesystem::path tracks, std::string_view profile,
                   std::filesystem::path runs);
void DrawStaticMap(const std::shared_ptr<const PreparedSession>& session, bool busy,
                   void (*open_recording)(std::filesystem::path));
}
