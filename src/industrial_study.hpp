#pragma once

#include "perception/industrial.hpp"

#include <string_view>

namespace perception::industrial {
inline bool IsGaussianCpuStudy(std::string_view operation)
{
  return operation == "train_gaussian_cpu" || operation == "render_gaussian_cpu";
}

Result RunDatasetStudy(const std::filesystem::path& job);
Result ReadDatasetStudy(Json report, const std::filesystem::path& report_folder = {});
Result ExportDatasetStudy(const Json& report, const std::filesystem::path& parent);
Result RunBopStudy(const Dataset& dataset, std::size_t view, int image, std::optional<int> instance, Json options);
Result EvaluateStudyRenders(const Json& report, const std::filesystem::path& folder, bool centered_colmap = false);
Result AnalyzePerceptionBenchmark(const std::filesystem::path& summary, const std::filesystem::path& reference,
                                  const std::string& expected_summary_hash);
Result ReadStudyBenchmarkCase(const Json& row);
void OpenStudyBenchmarkCase(const Json& row);
Result EvaluateStudyGuidance(const std::vector<std::filesystem::path>& reports, const std::filesystem::path& root,
                            double position_limit_m, double rotation_limit_deg);
Result RunXyzPoseValidation(int capture, double voxel_m, double correspondence_m);
Result RenderStudyBaseline(const Json& report, bool centered_colmap = false);
Result EvaluateStudyTsdf(const Json& report, double voxel_m);
void DrawDatasetStudyReport(const Json& report);
std::optional<Json> DatasetStudyProgress();
void CancelDatasetStudy();
struct DatasetStudyEntry {
  std::filesystem::path file;
  std::string operation;
};
std::vector<DatasetStudyEntry> RecentDatasetStudies();
struct DatasetRenderEntry {
  std::filesystem::path file;
  std::string label;
  bool same_export{};
};
std::vector<DatasetRenderEntry> ComparableStudyRenders(const Json& report);
bool StudyMatcherInstalled();
bool StudyNerfInstalled();
bool StudyResearchInstalled(const char* package);
Result RunFastFoundationStereo(const std::filesystem::path& manifest, int frame);
Result RunFastFoundationStereoEth3d();
Result TrainStudyNerf(const Json& report, int steps, bool use_training_depth = false);
Result TrainStudyGaussianCpu(const Json& report, int steps);
Result RenderStudyGaussianCpu(const Json& report, const std::filesystem::path& manifest = {});
Result RenderStudyNerf(const Json& report, const std::filesystem::path& manifest = {});
Result CompareStudyRenders(const Json& report, const std::filesystem::path& candidate);
Result ExtractStudyNerfSurface(const Json& report, double density_m_inv, int resolution);
Result EvaluateStudyNerfSurface(const Json& report, const std::filesystem::path& manifest = {});
Result PrepareStudy3dgsHoldout(const Json& report);
Result ImportStudy3dgsRenders(const Json& report, const std::filesystem::path& directory, const std::filesystem::path& manifest = {});
}
