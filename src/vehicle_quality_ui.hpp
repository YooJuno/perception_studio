#pragma once

#include "fusion_report_job.hpp"
#include <lidar_viewer/file_dialog.hpp>
#include <nlohmann/json.hpp>

namespace perception {
class VehicleQualityPanel {
public:
  bool Busy() const { return job_.Active() || picker_.Active(); }
  void Browse(const std::filesystem::path& draft, std::filesystem::path& effort, std::string& error);
  void Draw(const std::filesystem::path& effort, const std::string& draft_digest, std::string& error);
  bool Inspecting() const { return !cases_.empty(); }
  const nlohmann::json* Inspect(bool& proposed, bool& before);
  void Reset();
private:
  FusionReportJob job_;
  lidar_viewer::FileDialog picker_;
  std::filesystem::path output_;
  nlohmann::json results_;
  int method_{};
  std::vector<std::size_t> cases_;
  std::size_t current_{};
  bool proposed_{true}, before_{};
};
}
