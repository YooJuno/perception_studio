#pragma once

#include "perception/session.hpp"

#include <functional>
#include <map>
#include <memory>

namespace perception {
inline constexpr double DefaultSessionSkewMs = 20.;

enum class QualitySensor { Lidar, Camera, Ego };

struct SessionQualityIssue {
  std::size_t frame;
  QualitySensor sensor;
  std::string camera;
  std::string_view code;
  std::string_view detail;
  std::optional<double> offset_ms;
  std::optional<double> interval_ms;
  bool camera_overlay_available{};
};

struct SessionTimingQuality {
  std::size_t paired{};
  std::size_t above_limit{};
  std::optional<double> p95_ms;
  std::optional<double> maximum_ms;
  std::optional<std::size_t> maximum_overlay_frame;
};

struct SessionSceneQuality {
  std::size_t frames{};
  std::size_t affected_frames{};
  std::optional<double> maximum_scan_gap_ms;
  std::optional<double> typical_scan_interval_ms;
  std::map<std::string, SessionTimingQuality> cameras;
  SessionTimingQuality ego;
  std::vector<SessionQualityIssue> issues;
};

using SessionQuality = std::map<std::string, SessionSceneQuality>;

SessionQuality AnalyzeSessionQuality(const PreparedSession& session, double max_skew_ms);
std::filesystem::path SaveSessionQualityReport(const std::filesystem::path& folder, const PreparedSession& session,
                                               const SessionQuality& quality, double max_skew_ms);
int PrintSessionQuality(const std::vector<std::string>& args);

using QualityNavigation = std::function<void(std::shared_ptr<const PreparedSession>, std::size_t, Workspace,
                                              std::string_view)>;
bool SessionQualityBusy();
void OpenSessionQuality(std::shared_ptr<const PreparedSession> session);
void OpenSessionQuality(const std::filesystem::path& manifest);
void ResumeSessionQuality();
void ShowSessionQualityError(std::string error);
std::optional<Workspace> DrawSessionQuality(bool busy, const QualityNavigation& navigate,
                                            const std::filesystem::path& reports = {});
}
