#pragma once

#include <lidar_viewer/training_job.hpp>

#include <filesystem>
#include <optional>

namespace perception {
class FusionReportJob {
public:
  void Start(const std::filesystem::path& manifest, const std::filesystem::path& reports_root,
             const std::filesystem::path& lcf3d_run = {});
  bool Active() const;
  std::optional<std::filesystem::path> Poll();
  void Cancel();

private:
  lidar_viewer::TrainingJob worker_;
  std::filesystem::path output_;
};
}
