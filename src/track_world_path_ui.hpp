#pragma once

#include "track_world_path.hpp"

#include <filesystem>

namespace perception {
std::optional<std::size_t> DrawWorldTrackPath(const WorldTrackPath& path, std::size_t selected);
std::filesystem::path SaveWorldTrackCsv(const std::filesystem::path& folder, const TrackReview& review,
                                        const ReviewTrack& track, const WorldTrackPath& path);
}
