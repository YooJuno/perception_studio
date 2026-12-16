#pragma once

#include "track_world_path.hpp"

namespace perception {
std::optional<std::size_t> DrawWorldTrackPath(const WorldTrackPath& path, std::size_t selected);
}
