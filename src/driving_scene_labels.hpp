#pragma once

#include "track_review.hpp"

#include <future>

namespace perception {
struct SceneLabelAction {
  bool close{}, focus{};
  std::optional<std::size_t> frame;
  std::string camera;
};

// Recording indexes, never slider offsets. A recording may contain several scenes.
struct SceneTrackLabels {
  TrackReview review;
  std::map<std::size_t, std::vector<TrackReviewLocation>> frames;
  std::string selected, status;
  std::filesystem::path revision, output;
  std::future<std::filesystem::path> writing;
  std::optional<TrackDraftFocus> draft;
  bool dirty{}, focus{true}, selected_only{}, discard{};
  std::size_t accepted{};
  double max_gap_s = 1.;
  std::string join_id;
  void Reindex();

  static SceneTrackLabels Load(std::shared_ptr<const PreparedSession> session,
      const std::filesystem::path& tracklets, std::string preferred = {}, std::optional<TrackDraftFocus> draft = {});
  bool Matches(const PreparedSession& source, std::string_view scene) const;
  void Boxes(std::size_t frame, std::vector<ReviewBox>& boxes) const;
  SceneLabelAction Draw(std::optional<std::size_t> frame);
};
}
