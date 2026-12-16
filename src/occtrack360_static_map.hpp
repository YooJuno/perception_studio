#pragma once

#include "fusion_report_job.hpp"
#include "scene.hpp"

#include <filesystem>
#include <string>
#include <vector>

namespace perception {
class OccTrack360StaticMap {
public:
  void Reset(const std::filesystem::path& source = {});
  void Open(const std::filesystem::path& runs, const std::filesystem::path& cachedReport);
  void Poll();
  bool Active() const { return job_.Active(); }
  const std::string& Error() const { return error_; }
  const std::vector<studio::render::Vertex>& Background() const { return background_; }
  const std::filesystem::path& Report() const { return report_; }

private:
  void Load(const std::filesystem::path& report);
  FusionReportJob job_;
  std::filesystem::path source_;
  std::filesystem::path report_;
  std::vector<studio::render::Vertex> background_;
  std::string error_;
};
}
