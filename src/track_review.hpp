#pragma once

#include "session_labels.hpp"

#include <Eigen/Geometry>
#include <map>

namespace perception {
enum class TrackEvidence { Observed, Predicted, Interpolated, CameraAssisted };
inline constexpr char kCameraAssistedTracklets[] = "camera-assisted.jsonl";

struct TrackObservation {
  std::size_t frame{};
  ReviewBox box;
  TrackEvidence evidence = TrackEvidence::Observed;
  std::string source_id;
  std::optional<std::array<std::size_t, 2>> anchors;
  std::optional<double> model_score;
  std::vector<std::string> camera_support;
  std::size_t lidar_support{};
  nlohmann::json recovery;
};

struct ReviewTrack {
  std::string scene, id, profile, label, clock;
  std::vector<std::string> source_ids;
  std::vector<TrackObservation> observations;
  bool dataset_annotations{};
};

struct TrackReview {
  std::shared_ptr<const PreparedSession> session;
  std::filesystem::path source;
  std::filesystem::path revision_root;
  std::vector<ReviewTrack> tracks;
  std::vector<std::optional<Eigen::Isometry3d>> scan_poses;
  std::map<std::pair<std::string, std::string>, double> nominal_intervals_ns;
  std::size_t missing_boxes{};
};

struct TrackSwitchFocus {
  std::string scene, profile, previous_id, current_id;
  std::size_t previous_frame{}, current_frame{};
};

struct TrackReviewLocation {
  std::size_t track{}, observation{};
};

struct TrackClipFlag {
  std::size_t frame{};
  std::string reason;
};

struct TrackClipFocus {
  std::string linked_id;
  std::vector<std::size_t> proposed_frames, measured_frames;
  std::vector<TrackClipFlag> flags;
  bool appearance{};
};
enum class TrackClipAttachment { Unlinked, AlreadyLinked, Attached };

struct TrackDraftFocus {
  std::filesystem::path tracklets;
  std::string id;
  std::optional<TrackClipFocus> clip;
};

TrackReview ReadTrackReview(std::shared_ptr<const PreparedSession> session, const std::filesystem::path& path);
std::filesystem::path LatestTrackReviewFile(const std::filesystem::path& revisions);
std::filesystem::path DefaultTrackReviewFile(const PreparedSession& session);
std::vector<std::string> TrackProfilesForScene(const std::filesystem::path& path, std::string_view scene);
const char* TrackEvidenceName(TrackEvidence evidence);
std::array<TrackReviewLocation, 2> LocateTrackSwitch(const TrackReview& review, const TrackSwitchFocus& focus);
TrackReviewLocation LocateDatasetTrackObservation(const TrackReview& review, std::string_view id, std::size_t frame);
std::optional<std::size_t> ConflictingTrackFrame(const ReviewTrack& first, const ReviewTrack& second);
bool CanJoinTracks(const ReviewTrack& first, const ReviewTrack& second);
void JoinTracks(TrackReview& review, std::size_t target, std::size_t fragment);
std::size_t ProposeTrackGaps(const TrackReview& review, ReviewTrack& track, double max_gap_s);
std::size_t AddCameraAssistedTracks(TrackReview& review, const std::filesystem::path& source);
TrackClipAttachment AttachPedestrianClip(TrackReview& review, std::string_view source_id, const TrackClipFocus& clip);
std::size_t AcceptPedestrianClip(ReviewTrack& track, std::string_view source_id, const TrackClipFocus& clip);
std::optional<std::size_t> NextCameraHandoff(const ReviewTrack& track, std::size_t observation);
std::filesystem::path ExportApprovedTrackLabels(const std::filesystem::path& revision);
std::filesystem::path ExportTrackReview(const TrackReview& review);
std::filesystem::path SnapshotUnreviewedTracks(std::shared_ptr<const PreparedSession> session,
    const std::filesystem::path& source, const std::filesystem::path& runs);

void OpenTrackReview(std::shared_ptr<const PreparedSession> session, const std::filesystem::path& path,
                     std::optional<std::size_t> initial_frame = std::nullopt);
void OpenDatasetTrackObservation(std::shared_ptr<const PreparedSession> session, const std::filesystem::path& path,
                                 std::string id, std::size_t frame, void (*back)());
void OpenRunTrackReview(std::shared_ptr<const PreparedSession> session, const std::filesystem::path& tracklets,
                        const std::filesystem::path& revisions, std::optional<std::size_t> initial_frame,
                        void (*back)(), const char* back_label = "Return to evaluation",
                        std::optional<TrackDraftFocus> draft_focus = {});
void OpenTrackSwitchReview(std::shared_ptr<const PreparedSession> session, const std::filesystem::path& tracklets,
                           const std::filesystem::path& revisions, TrackSwitchFocus focus, void (*back)());
void ShowTrackReviewError(std::string message);
bool TrackReviewBusy();
void DrawTrackReview(const std::filesystem::path& trajectory_exports = {});
}
