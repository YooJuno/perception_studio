#include "industrial_study.hpp"
#include "industrial_consistency.hpp"
#include "industrial_model_io.hpp"
#include "industrial_segmentation.hpp"

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <mutex>
#include <fstream>
#include <algorithm>
#include <map>
#include <set>

namespace perception::industrial {
namespace {
std::mutex progress_mutex;
std::filesystem::path active_run;
std::filesystem::path StudyRoot()
{
  const auto cache = IndustrialCache();
  if (cache.empty()) throw std::runtime_error("The dataset study cache is unavailable");
  auto root = cache / "studies";
#ifdef _WIN32
  if (const auto* configured = _wgetenv(L"PERCEPTION_STUDY_CACHE"); configured && *configured) root = configured;
#else
  if (const auto* configured = std::getenv("PERCEPTION_STUDY_CACHE"); configured && *configured) root = configured;
#endif
  return root;
}

std::filesystem::path StudyDirectory()
{
  const auto root = StudyRoot();
  std::filesystem::create_directories(root);
  for (unsigned index = 1; index < 100000; ++index) {
    const auto path = root / ("run-" + std::to_string(index));
    if (std::filesystem::create_directory(path)) return path;
  }
  throw std::runtime_error("Choose a new dataset study cache");
}

std::vector<Vec3> Preview(const Json& rows)
{
  if (!rows.is_array() || rows.size() > 12000) throw std::runtime_error("Invalid saved dataset preview");
  std::vector<Vec3> points;
  for (const auto& row : rows) {
    if (!row.is_array() || row.size() != 3) throw std::runtime_error("Expected metric XYZ samples");
    const Eigen::Vector3d point(row.at(0).get<double>(), row.at(1).get<double>(), row.at(2).get<double>());
    if (!point.allFinite() || point.cwiseAbs().maxCoeff() > 1.e5) throw std::runtime_error("Invalid metric dataset preview");
    points.push_back({static_cast<float>(point.x()), static_cast<float>(point.y()), static_cast<float>(point.z())});
  }
  return points;
}

std::vector<std::filesystem::path> StudyReports(const std::filesystem::path& root)
{
  std::vector<std::filesystem::path> reports;
  std::error_code error;
  const auto directory = std::filesystem::absolute(root).lexically_normal();
  if (!std::filesystem::is_directory(directory, error)) return reports;
  for (const auto& entry : std::filesystem::directory_iterator(directory, error)) {
    const auto file = entry.path() / "report.json";
    if (std::filesystem::is_regular_file(file, error)) reports.push_back(file);
  }
  std::sort(reports.begin(), reports.end(), [](const auto& first, const auto& second) {
    std::error_code first_error, second_error;
    return std::filesystem::last_write_time(first, first_error) > std::filesystem::last_write_time(second, second_error);
  });
  return reports;
}

const Json* RenderEvaluation(const Json& study)
{
  const auto& metrics = study.at("metrics");
  const auto& render = metrics.contains("evaluation") ? metrics.at("evaluation") : metrics;
  return (render.contains("render_directory") || render.value("depth_only", false)) &&
         render.contains("export_manifest") && render.contains("views") ? &render : nullptr;
}

std::string RenderManifestHash(const Json& study, const Json& render)
{
  return render.value("export_manifest_sha256", study.at("metrics").value("export_manifest_sha256", ""));
}

std::set<std::string> RenderViewLabels(const Json& render)
{
  std::set<std::string> labels;
  for (const auto& row : render.at("views")) {
    auto name = row.at("view").get<std::string>();
    if (name.empty() || !labels.insert(std::move(name)).second) return {};
  }
  return labels;
}

struct RenderReferenceHint {
  Json heldout;
  std::string fitting_sensors;
};

std::optional<RenderReferenceHint> ReadRenderReferenceHint(const std::filesystem::path& path, bool depth_only,
                                                           const std::string& grid, const std::set<std::string>& labels)
{
  std::error_code error;
  if (std::filesystem::file_size(path, error) > 1024 * 1024 || error) return {};
  const auto manifest = ReadJson(path);
  if (manifest.value("type", "") != "DatasetNeuralExport" || manifest.value("units", "") != "meters") return {};
  const auto& frames = manifest.at("frames");
  if (!frames.is_array() || frames.size() > 64) return {};
  std::set<std::string> fitting, evaluated;
  RenderReferenceHint result{Json::object(), {}};
  for (const auto& frame : frames) {
    const auto sensor = frame.at("sensor").get<std::string>();
    if (sensor.empty()) return {};
    if (frame.at("split") == "train") {
      fitting.insert(sensor);
      continue;
    }
    if (frame.at("split") != "test") return {};
    const auto label = frame.at("source").get<std::string>();
    if (!labels.count(label) || !evaluated.insert(label).second) return {};
    const auto& hashes = frame.at("sha256");
    Json identity{sensor, frame.at("capture_id"), hashes.at("depth_file_path"), hashes.at("mask_path")};
    if (!depth_only) identity.push_back(hashes.at("file_path"));
    if (grid == "centered_colmap") {
      for (const auto* key : {"colmap_sha256", "source_to_colmap_homography", "colmap_camera_matrix"})
        identity.push_back(frame.at(key));
    }
    result.heldout[label] = std::move(identity);
  }
  if (fitting.empty() || evaluated != labels) return {};
  for (const auto& sensor : fitting) {
    if (!result.fitting_sensors.empty()) result.fitting_sensors += ", ";
    result.fitting_sensors += sensor;
  }
  return result;
}

std::string RenderSignature(const Json& render, const std::filesystem::path& fallback)
{
  const bool depth_only = render.value("depth_only", false);
  Json signature = Json::object();
  for (const auto& row : render.at("views")) {
    if (row.value("status", "") == "measured" && ((!depth_only && !row.contains("render_sha256")) ||
        ((depth_only || row.contains("depth_pixels")) && !row.contains("depth_sha256")))) return "file:" + fallback.u8string();
    const auto view = row.at("view").get<std::string>();
    if (view.empty() || signature.contains(view)) return "file:" + fallback.u8string();
    signature[view] = {row.value("status", ""), row.value("render_sha256", ""), row.value("depth_sha256", "")};
  }
  return signature.dump();
}

std::string RenderLabel(const Json& study, const Json& render)
{
  const auto& metrics = study.at("metrics");
  const auto operation = study.value("operation", "");
  if (render.value("depth_only", false)) {
    const std::string label = operation == "tsdf_holdout" ? "TSDF surface" : "NeRF density surface";
    return label + " · depth " + std::to_string(render.value("measured", 0)) + "/" + std::to_string(render.value("total", 0));
  }
  std::string label = operation == "render_baseline" ? "Depth baseline" :
    operation == "evaluate_3dgs_holdout" ? "Imported 3DGS-format RGB" : "Render evaluation";
  if (metrics.contains("settings")) {
    const auto& settings = metrics.at("settings");
    if (IsGaussianCpuStudy(operation)) label = "Gaussian Splatting CPU";
    else label = settings.value("depth_loss_weight", 0.) > 0 ? "NeRF RGB-D" : "NeRF RGB";
    label += " / " + std::to_string(settings.at("training_steps").get<int>()) + " steps";
  }
  label += " · RGB " + std::to_string(render.value("measured", 0)) + "/" + std::to_string(render.value("total", 0));
  if (render.value("depth_provided", 0) > 0)
    label += " · depth " + std::to_string(render.value("depth_measured", 0)) + "/" + std::to_string(render.at("depth_provided").get<int>());
  if (render.value("status", "") == "incomplete") label += " · partial";
  return label;
}
}

std::vector<DatasetStudyEntry> RecentDatasetStudies()
{
  static std::mutex cache_mutex;
  static std::filesystem::path cached_root;
  static std::chrono::steady_clock::time_point refresh_after;
  static std::vector<DatasetStudyEntry> cached;
  std::lock_guard<std::mutex> lock(cache_mutex);
  const auto root = StudyRoot();
  const auto now = std::chrono::steady_clock::now();
  if (root == cached_root && now < refresh_after) return cached;
  cached_root = root;
  refresh_after = now + std::chrono::seconds(2);
  cached.clear();
  const auto reports = StudyReports(root);
  std::set<std::string> operations;
  for (const auto& file : reports) {
    try {
      auto operation = ReadJson(file).at("dataset_study").at("operation").get<std::string>();
      if (operations.insert(IsGaussianCpuStudy(operation) ? "train_gaussian_cpu" : operation).second)
        cached.push_back({file, std::move(operation)});
      if (cached.size() == 8) break;
    } catch (const std::exception&) { }
  }
  return cached;
}

std::vector<DatasetRenderEntry> ComparableStudyRenders(const Json& report)
{
  const auto& current = report.at("dataset_study");
  const auto* render = RenderEvaluation(current);
  if (!render) return {};
  const auto source = std::filesystem::absolute(std::filesystem::u8path(current.at("output").get<std::string>()) / "report.json").lexically_normal();
  const auto manifest = std::filesystem::u8path(render->at("export_manifest").get<std::string>());
  const auto digest = RenderManifestHash(current, *render);
  const auto grid = render->value("render_grid", "dataset");
  const bool depth_only = render->value("depth_only", false);
  const auto labels = RenderViewLabels(*render);
  const auto signature = RenderSignature(*render, source);
  std::map<std::filesystem::path, std::optional<RenderReferenceHint>> references;
  const auto reference_hint = [&](const std::filesystem::path& path) -> const std::optional<RenderReferenceHint>& {
    auto [it, inserted] = references.try_emplace(path);
    if (inserted) {
      try { it->second = ReadRenderReferenceHint(path, depth_only, grid, labels); }
      catch (const std::exception&) { }
    }
    return it->second;
  };
  struct Choice { DatasetRenderEntry entry; std::string signature; bool model_settings{}, partial{}; };
  const auto preferred = [](const Choice& first, const Choice& second) {
    if (first.entry.same_export != second.entry.same_export) return first.entry.same_export;
    if (first.partial != second.partial) return !first.partial;
    return first.model_settings && !second.model_settings;
  };
  std::vector<Choice> choices;
  auto reports = StudyReports(StudyRoot());
  if (reports.size() > 96) reports.resize(96);
  for (const auto& file : reports) {
    if (file == source) continue;
    try {
      const auto saved = ReadJson(file);
      const auto& study = saved.at("dataset_study");
      if (saved.value("units", "") != "meters" || !study.value("dataset_only", false)) continue;
      const auto* candidate = RenderEvaluation(study);
      if (!candidate || candidate->value("depth_only", false) != depth_only || candidate->value("measured", 0) == 0 ||
          candidate->value("render_grid", "dataset") != grid) continue;
      const auto candidate_digest = RenderManifestHash(study, *candidate);
      const auto candidate_manifest = std::filesystem::u8path(candidate->at("export_manifest").get<std::string>());
      const bool same_export = digest == candidate_digest && (!digest.empty() || manifest == candidate_manifest);
      std::string fit_label;
      if (!same_export) {
        if (digest.empty() || candidate_digest.empty() || labels.empty() || (grid != "dataset" && grid != "centered_colmap") ||
            RenderViewLabels(*candidate) != labels) continue;
        const auto& a = reference_hint(manifest);
        const auto& b = reference_hint(candidate_manifest);
        if (!a || !b || a->heldout != b->heldout) continue;
        fit_label = " · fit " + b->fitting_sensors;
      }
      const auto candidate_signature = RenderSignature(*candidate, file);
      if (candidate_signature == signature || candidate_signature.rfind("file:", 0) == 0) continue;
      const bool settings = study.at("metrics").contains("settings");
      const bool partial = candidate->value("status", "") == "incomplete";
      const auto duplicate = std::find_if(choices.begin(), choices.end(), [&](const Choice& row) { return row.signature == candidate_signature; });
      Choice choice{{file, RenderLabel(study, *candidate) + fit_label + " · " + file.parent_path().filename().u8string(),
                     same_export}, candidate_signature, settings, partial};
      if (duplicate == choices.end()) choices.push_back(std::move(choice));
      else if (preferred(choice, *duplicate)) *duplicate = std::move(choice);
    } catch (const std::exception&) { }
  }
  std::stable_sort(choices.begin(), choices.end(), preferred);
  const auto other = std::count_if(choices.begin(), choices.end(), [](const Choice& row) { return !row.entry.same_export; });
  const auto same_limit = 12 - static_cast<std::size_t>(std::min<std::ptrdiff_t>(4, other));
  std::vector<DatasetRenderEntry> results;
  for (const auto& row : choices) {
    if (row.entry.same_export && results.size() == same_limit) continue;
    results.push_back(row.entry);
    if (results.size() == 12) break;
  }
  return results;
}

Result ReadDatasetStudy(Json report, const std::filesystem::path& report_folder)
{
  const auto& study_data = report.at("dataset_study");
  const auto* frame = study_data.value("operation", "") == "fast_foundationstereo" ? "rectified_left_optical" : "dataset_world";
  if (report.value("schema_version", 0) != 1 || report.value("units", "") != "meters" ||
      !study_data.value("dataset_only", false) || report.at("study_preview").at("frame") != frame) {
    throw std::runtime_error("Expected a saved dataset-only study report in meters");
  }
  if (report.at("dataset_study").value("result_bundle", false) && !report_folder.empty()) {
    const auto previous = report.at("dataset_study").at("output").get<std::string>();
    const auto current = std::filesystem::absolute(report_folder).lexically_normal().u8string();
    const auto relocate = [&](auto&& self, Json& value) -> void {
      if (value.is_string()) {
        const auto text = value.get<std::string>();
        if (text == previous || text.rfind(previous + "/", 0) == 0 || text.rfind(previous + "\\", 0) == 0)
          value = current + text.substr(previous.size());
      } else if (value.is_object() || value.is_array()) for (auto& child : value) self(self, child);
    };
    if (!previous.empty()) relocate(relocate, report);
    if (previous != current) report["dataset_study"]["bundle_previous_output"] = previous;
  }
  const auto& preview = report.at("study_preview");
  auto points = Preview(preview.at("points_m"));
  auto comparison = Preview(preview.at("comparison_m"));
  return {std::move(report), std::move(points), std::move(comparison)};
}

static Json RunStudyWorker(const char* name, const std::filesystem::path& job, const std::filesystem::path& run)
{
  struct ProgressGuard {
    ProgressGuard(const std::filesystem::path& path) { std::lock_guard<std::mutex> lock(progress_mutex); active_run = path; }
    ~ProgressGuard() { std::lock_guard<std::mutex> lock(progress_mutex); active_run.clear(); }
  } guard(run);
  const auto worker = std::filesystem::u8path(PERCEPTION_INDUSTRIAL_TOOLS) / "python" / name;
  std::filesystem::path python = std::filesystem::u8path(PERCEPTION_PYTHON);
#ifdef _WIN32
  if (const auto* configured = _wgetenv(L"VISION_STUDIO_PYTHON"); configured && *configured) python = configured;
#else
  if (const auto* configured = std::getenv("VISION_STUDIO_PYTHON"); configured && *configured) python = configured;
#endif
  studio::runtime::ModelProcess process;
  process.Open(python, {"-B", "-u", worker, std::filesystem::absolute(job), "--output", run, "--worker"}, run / "worker.log");
#ifndef _WIN32
  process.SetDeadline(std::chrono::seconds(600));
#endif
  auto reply = ReceiveModelJson(process);
  if (reply.contains("error")) throw std::runtime_error(reply.at("error").get<std::string>());
  return reply;
}

static Result RunStudyAt(const std::filesystem::path& job, const std::filesystem::path& run)
{
  const auto reply = RunStudyWorker("dataset_study.py", job, run);
  const auto path = std::filesystem::u8path(reply.at("report").get<std::string>());
  if (std::filesystem::weakly_canonical(path) != std::filesystem::weakly_canonical(run / "report.json")) {
    throw std::runtime_error("Dataset worker returned a report outside its run folder");
  }
  return ReadDatasetStudy(ReadJson(path), path.parent_path());
}

Result ExportDatasetStudy(const Json& report, const std::filesystem::path& parent)
{
  const auto run = StudyDirectory();
  SaveReport(run / "source.json", report);
  SaveReport(run / "job.json", {{"source_report", (run / "source.json").u8string()}, {"parent", std::filesystem::absolute(parent).u8string()}});
  const auto reply = RunStudyWorker("study_export.py", run / "job.json", run);
  const auto path = std::filesystem::u8path(reply.at("report").get<std::string>());
  if (path.filename() != "report.json" || std::filesystem::weakly_canonical(path.parent_path().parent_path()) != std::filesystem::weakly_canonical(parent))
    throw std::runtime_error("Result export did not use the selected folder");
  return ReadDatasetStudy(ReadJson(path), path.parent_path());
}

std::optional<Json> DatasetStudyProgress()
{
  std::lock_guard<std::mutex> lock(progress_mutex);
  if (active_run.empty()) return {};
  try { return ReadJson(active_run / "progress.json"); }
  catch (const std::exception&) { return Json{{"message", "Preparing dataset worker"}, {"fraction", nullptr}}; }
}

void CancelDatasetStudy()
{
  std::lock_guard<std::mutex> lock(progress_mutex);
  if (!active_run.empty()) { std::ofstream cancel(active_run / "cancel.request"); cancel << "cancel\n"; }
}

Result RunDatasetStudy(const std::filesystem::path& job)
{
  return RunStudyAt(job, StudyDirectory());
}

Result RunBopStudy(const Dataset& dataset, std::size_t index, int image, std::optional<int> instance, Json options)
{
  const auto& view = dataset.views.at(index);
  options["root"] = std::filesystem::absolute(dataset.root).u8string();
  options["scene"] = std::filesystem::relative(view.scene, dataset.root).generic_u8string();
  options["sensor"] = view.sensor.empty() ? "default" : view.sensor.substr(1);
  options["image"] = image;
  options["model_cache"] = IndustrialCache().u8string();
  if (instance) options["instance"] = *instance;
  const auto job = StudyDirectory() / "job.json";
  SaveReport(job, {{"schema_version", 1}, {"units", "meters"}, {"dataset_study", std::move(options)}});
  return RunStudyAt(job, job.parent_path());
}

bool StudyMatcherInstalled()
{
  const auto directory = IndustrialCache() / "lightglue-superpoint";
  std::error_code error;
  for (const auto* file : {"SOURCE.json", "source.zip", "superpoint_v1.pth", "superpoint_lightglue.pth"}) {
    if (!std::filesystem::is_regular_file(directory / file, error)) return false;
  }
#ifdef _WIN32
  return std::filesystem::is_regular_file(directory / "runtime/Scripts/python.exe", error);
#else
  return std::filesystem::is_regular_file(directory / "runtime/bin/python", error);
#endif
}

bool StudyNerfInstalled()
{
  const auto directory = IndustrialCache() / "nerf-pytorch-cpu";
  std::error_code error;
  if (!std::filesystem::is_regular_file(directory / "SOURCE.json", error) ||
      !std::filesystem::is_regular_file(directory / "source.zip", error)) return false;
#ifdef _WIN32
  return std::filesystem::is_regular_file(directory / "runtime/Scripts/python.exe", error);
#else
  return std::filesystem::is_regular_file(directory / "runtime/bin/python", error);
#endif
}

bool StudyResearchInstalled(const char* package)
{
  const auto directory = IndustrialCache() / package;
  std::error_code error;
  if (!std::filesystem::is_regular_file(directory / "SOURCE.json", error)) return false;
#ifdef _WIN32
  return std::filesystem::is_regular_file(directory / "runtime/Scripts/python.exe", error);
#else
  return std::filesystem::is_regular_file(directory / "runtime/bin/python", error);
#endif
}

static Result RunStereoStudy(Json options)
{
  options["operation"] = "fast_foundationstereo";
  options["model_cache"] = IndustrialCache().u8string();
  const auto job = StudyDirectory() / "job.json";
  SaveReport(job, {{"schema_version", 1}, {"units", "meters"}, {"dataset_study", std::move(options)}});
  return RunStudyAt(job, job.parent_path());
}

Result RunFastFoundationStereo(const std::filesystem::path& manifest, int frame)
{
  Json options{{"stereo_frame", frame}};
  if (!manifest.empty()) options["stereo_manifest"] = std::filesystem::absolute(manifest).u8string();
  return RunStereoStudy(std::move(options));
}

Result RunFastFoundationStereoEth3d()
{
  return RunStereoStudy({{"eth3d_case", "delivery_area_1l"}});
}

Result TrainStudyNerf(const Json& report, int steps, bool use_training_depth)
{
  const auto& study = report.at("dataset_study");
  const auto manifest = std::filesystem::u8path(study.at("output").get<std::string>()) / "neural-manifest.json";
  const auto job = StudyDirectory() / "job.json";
  SaveReport(job, {{"schema_version", 1}, {"units", "meters"}, {"dataset_study", {
    {"operation", "train_nerf"}, {"export_manifest", manifest.u8string()}, {"training_steps", steps},
    {"depth_loss_weight", use_training_depth ? .1 : 0.}, {"opacity_loss_weight", use_training_depth ? .05 : 0.},
    {"model_cache", IndustrialCache().u8string()}}}});
  return RunStudyAt(job, job.parent_path());
}

Result TrainStudyGaussianCpu(const Json& report, int steps)
{
  const auto& study = report.at("dataset_study");
  const auto manifest = std::filesystem::u8path(study.at("output").get<std::string>()) / "neural-manifest.json";
  const auto job = StudyDirectory() / "job.json";
  SaveReport(job, {{"schema_version", 1}, {"units", "meters"}, {"dataset_study", {
    {"operation", "train_gaussian_cpu"}, {"export_manifest", manifest.u8string()},
    {"training_steps", steps}, {"model_cache", IndustrialCache().u8string()}}}});
  return RunStudyAt(job, job.parent_path());
}

Result RunXyzPoseValidation(int capture, double voxel_m, double correspondence_m)
{
  const auto root = IndustrialCache() / "xyzibd-multiview/xyzibd";
  const auto dataset = OpenBop(root);
  const auto run = StudyDirectory();
  std::vector<std::filesystem::path> reports;
  std::vector<Pose> references;
  for (const std::string sensor : {"_photoneo", "_realsense", "_xyz"}) {
    const auto view = std::find_if(dataset.views.begin(), dataset.views.end(), [&](const auto& entry) {
      return entry.sensor == sensor && entry.scene.filename() == "000030";
    });
    if (view == dataset.views.end()) throw std::runtime_error("Download the calibrated XYZ-IBD captures");
    auto report = XyzBopCapture(dataset, static_cast<std::size_t>(view - dataset.views.begin()), capture, 2);
    const auto world_camera = ReadPose(report.at("T_base_camera_at_capture"), "BOP camera pose");
    references.push_back(world_camera * ReadPose(report.at("reference").at("T_camera_object"), "BOP object label"));
    reports.push_back(run / (sensor.substr(1) + ".json"));
    SaveReport(reports.back(), report);
  }
  auto result = PoseConsistencyResult(reports, kDefaultViewPositionM, kDefaultViewRotationDeg,
                                      true, voxel_m, correspondence_m, true);
  // Read the object labels for evaluation only. No reference pose enters fusion or ICP.
  const auto& first = references.front();
  for (const auto& reference : references) {
    if ((reference.translation() - first.translation()).norm() > .002 ||
        PoseRotationDifferenceDegrees(reference, first) > 1.) {
      throw std::runtime_error("XYZ-IBD references disagree on the selected object instance");
    }
  }
  auto& validation = result.report.at("held_out_pose_validation");
  for (auto& fold : validation.at("folds")) {
    const auto& reference = references.at(fold.at("held_out_view").get<std::size_t>());
    for (const auto* candidate : {"initial", "refined"}) {
      if (!fold.contains(candidate)) continue;
      auto& row = fold.at(candidate);
      const auto pose = ReadPose(row.at("T_base_object"), "estimated BOP world pose");
      row["bop_reference"] = {{"position_error_m", (pose.translation() - reference.translation()).norm()},
                              {"rotation_error_deg", PoseRotationDifferenceDegrees(pose, reference)}};
    }
  }
  const auto output = run / "xyzibd-pose-validation.json";
  result.report["xyzibd_example"] = {{"capture", capture}, {"scene", "000030"}, {"instance", 2},
    {"coordinate_frame", "bop_world"}, {"mask_source", "BOP visible annotation"}, {"report", output.u8string()}};
  SaveReport(output, result.report);
  return result;
}

Result EvaluateStudyGuidance(const std::vector<std::filesystem::path>& reports, const std::filesystem::path& root,
                            double position_limit_m, double rotation_limit_deg)
{
  if (reports.size() < 3 || reports.size() > 8) throw std::runtime_error("Choose pose reports from three to eight sensors");
  const auto dataset = OpenBop(root);
  std::string scene_id;
  int image{}, instance{-1};
  Pose object_tcp = Pose::Identity();
  Json views = Json::array();
  for (const auto& path : reports) {
    const auto report = ReadJson(path);
    if (!report.contains("guidance") || !report.at("guidance").contains("T_object_tcp"))
      throw std::runtime_error("Choose saved pose reports with an explicit object-to-TCP transform");
    const auto tcp = ReadPose(report.at("guidance").at("T_object_tcp"), "T_object_tcp");
    std::string sensor, view_scene;
    int view_image{};
    Json entry{{"report", std::filesystem::absolute(path).u8string()}};
    if (report.contains("dataset")) {
      const auto& recorded = report.at("dataset");
      sensor = recorded.at("sensor").get<std::string>();
      view_scene = recorded.at("scene").get<std::string>();
      view_image = recorded.at("image").get<int>();
      const int view_instance = recorded.at("instance").get<int>();
      if (instance < 0) instance = view_instance;
      entry["instance"] = view_instance;
    } else {
      // Older pose reports only saved the depth file provenance. The study still checks all input hashes.
      const auto depth = std::filesystem::u8path(
        report.at("inference").at("inputs").at("files").at("depth").at("path").get<std::string>());
      const auto channel = depth.parent_path().filename().u8string();
      const auto frame = depth.stem().u8string();
      if ((channel != "depth" && channel.rfind("depth_", 0) != 0) || frame.size() != 6 ||
          !std::all_of(frame.begin(), frame.end(), [](char digit) { return digit >= '0' && digit <= '9'; }))
        throw std::runtime_error("The legacy report does not identify a BOP depth frame");
      sensor = channel == "depth" ? "default" : channel.substr(6);
      view_scene = depth.parent_path().parent_path().filename().u8string();
      view_image = std::stoi(frame);
    }
    if (views.empty()) {
      scene_id = view_scene;
      image = view_image;
      object_tcp = tcp;
    } else if (view_scene != scene_id || view_image != image || !tcp.matrix().isApprox(object_tcp.matrix(), 1e-8)) {
      throw std::runtime_error("Choose reports from the same scene and capture with the same object-to-TCP transform");
    }
    entry["sensor"] = std::move(sensor);
    views.push_back(std::move(entry));
  }
  if (instance < 0) throw std::runtime_error("At least one saved BOP report must identify its annotated instance");
  std::set<std::filesystem::path> candidate_scenes;
  for (const auto& view : dataset.views) {
    const auto name = view.sensor.empty() ? "default" : view.sensor.substr(1);
    if (view.scene.filename().u8string() == scene_id && views.front().at("sensor") == name &&
        std::binary_search(view.images.begin(), view.images.end(), image))
      candidate_scenes.insert(view.scene);
  }
  if (candidate_scenes.size() != 1)
    throw std::runtime_error("The selected BOP folder must contain exactly one matching scene and capture");
  const auto scene = candidate_scenes.begin()->lexically_relative(dataset.root);
  const auto job = StudyDirectory() / "job.json";
  SaveReport(job, {{"schema_version", 1}, {"units", "meters"}, {"dataset_study", {
    {"operation", "evaluate_guidance"}, {"root", dataset.root.u8string()}, {"scene", scene.generic_u8string()},
    {"image", image}, {"instance", instance}, {"T_object_tcp", WritePose(object_tcp)}, {"views", std::move(views)},
    {"max_position_difference_m", position_limit_m}, {"max_rotation_difference_deg", rotation_limit_deg}}}});
  return RunStudyAt(job, job.parent_path());
}

Result RenderStudyGaussianCpu(const Json& report, const std::filesystem::path& manifest)
{
  const auto source = std::filesystem::u8path(report.at("dataset_study").at("output").get<std::string>()) / "report.json";
  Json options{{"operation", "render_gaussian_cpu"}, {"source_report", source.u8string()},
               {"model_cache", IndustrialCache().u8string()}};
  if (!manifest.empty()) options["export_manifest"] = std::filesystem::absolute(manifest).u8string();
  const auto job = StudyDirectory() / "job.json";
  SaveReport(job, {{"schema_version", 1}, {"units", "meters"}, {"dataset_study", std::move(options)}});
  return RunStudyAt(job, job.parent_path());
}

Result RenderStudyNerf(const Json& report, const std::filesystem::path& manifest)
{
  const auto& study = report.at("dataset_study");
  const auto& metrics = study.at("metrics");
  const auto& settings = metrics.at("settings");
  const auto checkpoint = std::filesystem::u8path(study.at("output").get<std::string>()) /
    std::filesystem::u8path(metrics.at("checkpoint_file").get<std::string>());
  const auto job = StudyDirectory() / "job.json";
  SaveReport(job, {{"schema_version", 1}, {"units", "meters"}, {"dataset_study", {
    {"operation", "render_nerf"}, {"export_manifest", manifest.empty() ? study.at("inputs").at("export_manifest") : Json(manifest.u8string())},
    {"training_steps", settings.at("training_steps")}, {"training_rays", settings.at("training_rays")},
    {"ray_samples", settings.at("ray_samples")}, {"seed", settings.at("seed")},
    {"depth_loss_weight", settings.value("depth_loss_weight", 0.)}, {"opacity_loss_weight", settings.value("opacity_loss_weight", 0.)},
    {"render_checkpoint", checkpoint.u8string()}, {"checkpoint_sha256", metrics.at("checkpoint_sha256")},
    {"model_cache", IndustrialCache().u8string()}}}});
  return RunStudyAt(job, job.parent_path());
}

Result CompareStudyRenders(const Json& report, const std::filesystem::path& candidate)
{
  const auto& study = report.at("dataset_study");
  const auto baseline = std::filesystem::u8path(study.at("output").get<std::string>()) / "report.json";
  const auto* evaluation = RenderEvaluation(study);
  const char* operation = evaluation && evaluation->value("depth_only", false) ? "compare_surface_depth" : "compare_renders";
  const auto job = StudyDirectory() / "job.json";
  SaveReport(job, {{"schema_version", 1}, {"units", "meters"}, {"dataset_study", {
    {"operation", operation}, {"baseline_report", baseline.u8string()}, {"candidate_report", std::filesystem::absolute(candidate).u8string()}}}});
  return RunStudyAt(job, job.parent_path());
}

Result ExtractStudyNerfSurface(const Json& report, double density_m_inv, int resolution)
{
  const auto source = std::filesystem::u8path(report.at("dataset_study").at("output").get<std::string>()) / "report.json";
  const auto job = StudyDirectory() / "job.json";
  SaveReport(job, {{"schema_version", 1}, {"units", "meters"}, {"dataset_study", {
    {"operation", "nerf_surface"}, {"source_report", source.u8string()}, {"density_threshold_m_inv", density_m_inv},
    {"surface_resolution", resolution}, {"model_cache", IndustrialCache().u8string()}}}});
  return RunStudyAt(job, job.parent_path());
}

Result EvaluateStudyNerfSurface(const Json& report, const std::filesystem::path& manifest)
{
  const auto& study = report.at("dataset_study");
  const auto source = std::filesystem::u8path(study.at("output").get<std::string>()) / "report.json";
  Json options{{"operation", "nerf_surface_holdout"}, {"source_report", source.u8string()}};
  if (!manifest.empty()) options["export_manifest"] = std::filesystem::absolute(manifest).u8string();
  const auto job = StudyDirectory() / "job.json";
  SaveReport(job, {{"schema_version", 1}, {"units", "meters"}, {"dataset_study", std::move(options)}});
  return RunStudyAt(job, job.parent_path());
}

Result PrepareStudy3dgsHoldout(const Json& report)
{
  const auto& study = report.at("dataset_study");
  const auto input = std::filesystem::u8path(study.at("output").get<std::string>()) / "neural-manifest.json";
  const auto job = StudyDirectory() / "job.json";
  SaveReport(job, {{"schema_version", 1}, {"units", "meters"}, {"dataset_study", {
    {"operation", "prepare_3dgs_holdout"}, {"export_manifest", input.u8string()}}}});
  return RunStudyAt(job, job.parent_path());
}

Result ImportStudy3dgsRenders(const Json& report, const std::filesystem::path& directory, const std::filesystem::path& manifest)
{
  const auto& study = report.at("dataset_study");
  const auto plan = std::filesystem::u8path(study.at("output").get<std::string>()) / "3dgs-render-plan.json";
  Json options{{"operation", "evaluate_3dgs_holdout"}, {"render_plan", plan.u8string()},
               {"render_plan_sha256", study.at("metrics").at("render_plan_sha256")},
               {"render_directory", std::filesystem::absolute(directory).u8string()}};
  if (!manifest.empty()) options["export_manifest"] = std::filesystem::absolute(manifest).u8string();
  const auto job = StudyDirectory() / "job.json";
  SaveReport(job, {{"schema_version", 1}, {"units", "meters"}, {"dataset_study", std::move(options)}});
  return RunStudyAt(job, job.parent_path());
}

Result EvaluateStudyRenders(const Json& report, const std::filesystem::path& folder, bool centered_colmap)
{
  const auto& study = report.at("dataset_study");
  const auto source = std::filesystem::u8path(study.at("output").get<std::string>()) / "neural-manifest.json";
  const auto job = StudyDirectory() / "job.json";
  SaveReport(job, {{"schema_version", 1}, {"units", "meters"}, {"dataset_study", {
    {"operation", "evaluate_render"}, {"export_manifest", source.u8string()}, {"render_directory", folder.u8string()},
    {"render_grid", centered_colmap ? "centered_colmap" : "dataset"}}}});
  return RunStudyAt(job, job.parent_path());
}

Result EvaluateStudyTsdf(const Json& report, double voxel_m)
{
  const auto& study = report.at("dataset_study");
  const auto manifest = std::filesystem::u8path(study.at("output").get<std::string>()) / "neural-manifest.json";
  const auto job = StudyDirectory() / "job.json";
  SaveReport(job, {{"schema_version", 1}, {"units", "meters"}, {"dataset_study", {
    {"operation", "tsdf_holdout"}, {"export_manifest", manifest.u8string()}, {"voxel_m", voxel_m}}}});
  return RunStudyAt(job, job.parent_path());
}

Result AnalyzePerceptionBenchmark(const std::filesystem::path& summary, const std::filesystem::path& reference,
                                  const std::string& expected_summary_hash)
{
  Json options{{"operation", "analyze_perception"}, {"benchmark_summary", summary.u8string()}};
  if (!reference.empty()) options["reference_summary"] = reference.u8string();
  if (!expected_summary_hash.empty()) options["benchmark_sha256"] = expected_summary_hash;
  const auto job = StudyDirectory() / "job.json";
  SaveReport(job, {{"schema_version", 1}, {"units", "meters"}, {"dataset_study", std::move(options)}});
  return RunStudyAt(job, job.parent_path());
}

Result ReadStudyBenchmarkCase(const Json& row)
{
  const auto run = StudyDirectory();
  struct Cleanup {
    std::filesystem::path path;
    ~Cleanup() { std::error_code error; std::filesystem::remove_all(path, error); }
  } cleanup{run};
  const auto job = run / "job.json";
  SaveReport(job, row);
  const auto reply = RunStudyWorker("study_analysis.py", job, run);
  const auto path = std::filesystem::u8path(reply.at("report").get<std::string>());
  if (std::filesystem::weakly_canonical(path) != std::filesystem::weakly_canonical(run / "case-report.json"))
    throw std::runtime_error("Benchmark worker returned a report outside its run folder");
  auto report = ReadJson(path);
  if (report.contains("observation") && report.value("object", Json::object()).contains("T_camera_object"))
    return RestoreObservedPose(std::move(report));
  return {std::move(report), {}, {}};
}

Result RenderStudyBaseline(const Json& report, bool centered_colmap)
{
  const auto source = std::filesystem::u8path(report.at("dataset_study").at("output").get<std::string>()) / "neural-manifest.json";
  const auto job = StudyDirectory() / "job.json";
  SaveReport(job, {{"schema_version", 1}, {"units", "meters"}, {"dataset_study", {
    {"operation", "render_baseline"}, {"export_manifest", source.u8string()},
    {"render_grid", centered_colmap ? "centered_colmap" : "dataset"}}}});
  return RunStudyAt(job, job.parent_path());
}
}
