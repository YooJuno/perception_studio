#pragma once

#include <lidar_viewer/learned_detector.hpp>
#include <filesystem>
#include <map>
#include <string>
#include <string_view>

namespace perception {
class FusionReportJob;

struct Argoverse2DetectionSetup {
  std::map<std::string_view,lidar_viewer::DetectorModelInstallation> installations;
  int model{}, comparison = -1;
  float score = .35f;
  bool running{};

  bool Installed(int index) const;
};

void DrawArgoverse2DetectionSetup(Argoverse2DetectionSetup& setup, const std::filesystem::path& manifest,
                                 const std::filesystem::path& reports_root, FusionReportJob& job, std::string& error);
void DrawArgoverse2Rescore(Argoverse2DetectionSetup& setup, const std::filesystem::path& manifest,
                           const std::filesystem::path& reports_root, const std::filesystem::path& saved,
                           float current, FusionReportJob& job, std::string& error);
}
