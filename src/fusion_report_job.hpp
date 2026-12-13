#pragma once

#include <lidar_viewer/training_job.hpp>

#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace perception {
class FusionReportJob {
public:
  void Start(const std::filesystem::path& manifest, const std::filesystem::path& reports_root,
             const std::filesystem::path& lcf3d_run = {});
  void StartSubmission(const std::filesystem::path& manifest, const std::filesystem::path& reports_root,
                       const std::filesystem::path& submission, const std::filesystem::path& comparison = {},
                       const std::filesystem::path& current_report = {});
  void StartEvaluation(const std::filesystem::path& manifest, const std::filesystem::path& reports_root,
                       const std::filesystem::path& current_report, const std::filesystem::path& evaluation_directory);
  bool Active() const;
  std::optional<std::filesystem::path> Poll();
  void Cancel();

private:
  void StartReport(const std::filesystem::path& manifest, const std::filesystem::path& reports_root,
                   const std::vector<std::string>& options);
  lidar_viewer::TrainingJob worker_;
  std::filesystem::path output_;
};
}
