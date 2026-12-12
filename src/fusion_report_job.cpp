#include "fusion_report_job.hpp"

#include <lidar_viewer/platform.hpp>

#include <chrono>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace perception {
namespace fs = std::filesystem;

void FusionReportJob::Start(const fs::path& manifest, const fs::path& reports_root, const fs::path& lcf3d_run)
{
  StartWithSource(manifest, reports_root, "--lcf3d-run", lcf3d_run);
}

void FusionReportJob::StartSubmission(const fs::path& manifest, const fs::path& reports_root,
                                      const fs::path& submission, const fs::path& comparison)
{
  StartWithSource(manifest, reports_root, "--submission", submission, comparison);
}

void FusionReportJob::StartWithSource(const fs::path& manifest, const fs::path& reports_root,
                                      const char* option, const fs::path& source, const fs::path& comparison)
{
  if (Active()) throw std::runtime_error("A comparison report is already being created.");
  const auto script = fs::u8path(PERCEPTION_TOOLS) / "fusion_comparison.py";
  if (!fs::is_regular_file(script)) throw std::runtime_error("The comparison helper is missing from this build.");
#ifdef _WIN32
  const auto* configured = _wgetenv(L"VISION_STUDIO_PYTHON");
#else
  const auto* configured = std::getenv("VISION_STUDIO_PYTHON");
#endif
  const auto python = configured && *configured ? fs::path(configured) : fs::u8path(PERCEPTION_PYTHON);
  if (reports_root.empty()) throw std::runtime_error("The Perception Studio data directory is unavailable.");
  fs::create_directories(reports_root);
  const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
  const auto job = reports_root / (std::to_string(stamp) + "-" + std::to_string(lidar_viewer::ProcessId()));
  if (!fs::create_directory(job)) throw std::runtime_error("Cannot create a separate report directory.");
  auto output = job / "result";
  std::vector<std::string> command{python.u8string(), "-u", script.u8string(), manifest.u8string(),
                                   "--output", output.u8string()};
  if (!source.empty()) command.insert(command.end(), {option, source.u8string()});
  if (!comparison.empty()) command.insert(command.end(), {option, comparison.u8string()});
  worker_.StartCommand(command, job / "run.log");
  output_ = std::move(output);
}

bool FusionReportJob::Active() const
{
  return !output_.empty();
}

std::optional<fs::path> FusionReportJob::Poll()
{
  if (!Active()) return std::nullopt;
  const bool cancelled = worker_.Stopping();
  worker_.Poll();
  if (worker_.Running()) return std::nullopt;
  const auto report = std::exchange(output_, {}) / "report.json";
  if (cancelled) return std::nullopt;
  if (worker_.ExitCode().value_or(1) == 0 && fs::is_regular_file(report)) return report;

  auto log = worker_.LogTail(1500);
  if (const auto last = log.find_last_not_of("\r\n "); last != std::string::npos) {
    log.resize(last + 1);
    if (const auto newline = log.find_last_of("\r\n"); newline != std::string::npos) log.erase(0, newline + 1);
    throw std::runtime_error(log);
  }
  throw std::runtime_error("The comparison helper did not publish a report.");
}

void FusionReportJob::Cancel()
{
  worker_.Cancel();
}
}
