#pragma once

#include "perception/session.hpp"

#include <memory>

namespace lidar_viewer {class TrainingJob;}

namespace perception {
struct TrackingMetricsRow {
  std::string profile, category;
  double hota{}, idf1{};
  std::size_t switches{}, missed{}, false_positives{};
};

struct TrackingSwitch {
  std::size_t previous{}, current{};
  std::string profile, category, reference_id, previous_id, current_id;
  double overlap{};
};

struct TrackingEvaluation {
  std::string scene;
  std::size_t replay_scans{}, labeled_scans{};
  std::vector<TrackingMetricsRow> metrics;
  std::vector<TrackingSwitch> switches;
  std::filesystem::path revision, baseline;
};

bool CanEvaluateTracking(const SessionFrame& frame);
TrackingEvaluation ReadTrackingEvaluation(const std::filesystem::path& path,
                                          const PreparedSession& session, std::string_view scene);
std::filesystem::path StartTrackingEvaluation(lidar_viewer::TrainingJob& job, const PreparedSession& session,
                                              std::string_view scene, const std::filesystem::path& data,
                                              const std::filesystem::path& executable);
void StartTrackingReviewExport(lidar_viewer::TrainingJob& job, const PreparedSession& session, std::string_view scene,
                               const std::filesystem::path& report, const std::filesystem::path& tracklets);
std::filesystem::path StartTrackingRevisionEvaluation(lidar_viewer::TrainingJob& job,
    const PreparedSession& session, std::string_view scene, const std::filesystem::path& baseline,
    const std::filesystem::path& revision, const std::filesystem::path& data);

void OpenTrackingEvaluation(const SessionFrame& frame, std::filesystem::path data);
std::optional<Workspace> DrawTrackingEvaluation(const std::shared_ptr<const PreparedSession>& session, bool busy,
                                                 void (*open_frame)(std::size_t, Workspace));
}
