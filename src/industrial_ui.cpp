#include "industrial_cuda_setup_ui.hpp"
#include "industrial_mask_preview.hpp"
#include "industrial_consistency.hpp"
#include "industrial_study.hpp"
#include "grasp_review_ui.hpp"
#include "dataset_download.hpp"

#include <imgui.h>
#include <lidar_viewer/file_dialog.hpp>
#include <perception/workspace.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <future>
#include <memory>
#include <stdexcept>
#include <utility>

namespace perception::industrial {
namespace {
enum class Pick {Job, Dataset, Export, Predictions, Guidance, PoseReport, ConsistencyExport, Renders, OriginalGsRenders, StudyExport,
                  Benchmark, BenchmarkReference, ModelInputs, NerfSurfaceInputs, OriginalGsInputs, RenderReference, GuidanceDataset,
                  StereoStudy};
constexpr const char* kTitle = "3D Machine Vision";
constexpr const char* kPublishedPoses[]{"3PTv2", "CIPE-6D++", "FoundationPose-SRTP", "WAPR-v2.1"};
constexpr ImU32 kScan = IM_COL32(90, 215, 241, 180);
constexpr ImU32 kCad = IM_COL32(255, 181, 93, 190);
struct Example { const char* title; const char* path; bool calibration; };
constexpr Example kExamples[] = {
  {"ITODD", "itodd", false}, {"XYZ-IBD", "xyzibd", false}, {"YCB-Video", "ycbv", false},
  {"T-LESS", "tless", false}, {"LM-O", "lmo", false}, {"IPD", "ipd", false},
  {"ITODD-MV", "itoddmv", false},
  {"Fixed poses · ITODD", "pose-baseline-14/itodd", false},
  {"Fixed poses · XYZ-IBD", "pose-baseline-14/xyzibd", false},
  {"XYZ-IBD · four calibrated captures", "xyzibd-multiview/xyzibd", false},
  {"Fixed poses · T-LESS", "pose-baseline-14/tless", false},
  {"Fixed poses · LM-O", "pose-baseline-14/lmo", false},
  {"Fixed poses · YCB-Video", "pose-baseline-14/ycbv", false},
  {"USDA DS1 · Sony", "usda-handeye/ds1-camera0.json", true},
  {"USDA DS8 · JAI 1", "usda-handeye/ds8-camera0.json", true},
  {"USDA DS8 · JAI 2", "usda-handeye/ds8-camera1.json", true},
  {"USDA DS8 · Senz3D", "usda-handeye/ds8-camera2.json", true},
};
std::unique_ptr<studio::DatasetDownload> downloader;
studio::DatasetDownloadSnapshot download_status;
bool awaiting_download{};
lidar_viewer::FileDialog picker;
Pick selection{};
std::future<Dataset> loading_dataset;
std::future<Result> running;
std::future<Result> checking_consistency;
std::future<SegmentedFrame> segmenting;
std::optional<SegmentedFrame> segmented;
std::vector<int> cad_models;
MaskMethod mask_method = MaskMethod::Depth;
bool automatic{}, initial_automatic{}, compare_after_segmentation{}, mask_preview_dirty{};
bool point_mask_mode{};
bool comparing_foundationpose{};
bool applying_guidance{};
int candidate_index{}, model_index{};
std::optional<Dataset> dataset;
std::optional<Result> result;
std::optional<Result> study_result;
std::optional<Result> consistency_result;
std::optional<Result> held_out_preview;
int held_out_fold = 0;
bool check_held_out_pose = false;
std::vector<std::filesystem::path> consistency_paths;
double consistency_position_mm = 1000 * kDefaultViewPositionM;
double consistency_rotation_deg = kDefaultViewRotationDeg;
double fusion_voxel_mm = 1., fusion_tolerance_mm = 5.;
bool reviewing_consistency{}, reviewing_grasps{};
bool reviewing_study{};
int study_operation{}, study_max_frames = 6;
int study_feature_method{};
int study_render_grid{};
int study_nerf_steps = 500;
int study_gaussian_steps = 200;
int study_nerf_signal{};
float study_density_m_inv = 100.f;
int study_surface_resolution = 64;
int study_stereo_frame = 1;
bool study_part = true;
bool study_extrinsics_known{};
bool study_single_sensor{};
std::string study_evaluation_sensor;
double study_voxel_mm = 2.;
double study_tsdf_check_voxel_mm = 2.;
std::vector<Instance> instances;
std::filesystem::path opened, pose_file;
std::filesystem::path gs_render_directory;
int pose_rank = 1;
std::string error, saved;
bool open_window{}, fit_first_frame{};
bool opening_job{};
std::optional<std::filesystem::path> opening_benchmark_case;
int view_index{}, image_index{}, instance_index{}, projection{};
ImVec2 pan{};
float zoom = 1, yaw = -.35f, pitch = .45f;
bool show_scan = true, show_cad = true;
bool show_baseline_pose{};

std::filesystem::path InitialFolder()
{
  if (!opened.empty()) return std::filesystem::is_directory(opened) ? opened : opened.parent_path();
  const auto path = IndustrialCache();
  return !path.empty() && std::filesystem::is_directory(path) ? path : std::filesystem::current_path();
}

void ResetPreview()
{
  result.reset();
  comparing_foundationpose = false;
  applying_guidance = false;
  show_baseline_pose = false;
  error.clear();
  saved.clear();
  pan = {};
  zoom = 1;
  yaw = -.35f;
  pitch = .45f;
}

void SelectImage()
{
  study_extrinsics_known = false;
  ResetPreview();
  instance_index = 0;
  candidate_index = 0;
  segmented.reset();
  mask_preview_dirty = true;
  instances.clear();
  try {
    const auto& view = dataset->views.at(view_index);
    const auto image = view.images.at(image_index);
    instances = BopInstances(view, image);
    const auto camera = ReadJson(view.scene / ("scene_camera" + view.sensor + ".json")).at(std::to_string(image));
    study_extrinsics_known = (camera.contains("R_w2c") || camera.contains("cam_R_w2c")) &&
                             (camera.contains("t_w2c") || camera.contains("cam_t_w2c"));
    if (instances.empty()) automatic = true;
  } catch (const std::exception& problem) {
    error = problem.what();
  }
}

void StartFit(bool foundationpose = false)
{
  ResetPreview();
  const auto view = static_cast<std::size_t>(view_index);
  const int image = dataset->views.at(view).images.at(image_index);
  const int instance = instances.at(instance_index).id;
  comparing_foundationpose = foundationpose;
  running = std::async(std::launch::async, [view, image, instance, foundationpose] {
    return foundationpose ? CompareFoundationPose(*dataset, view, image, instance) :
                            FitBop(*dataset, view, image, instance);
  });
}

void StartComparison()
{
  ResetPreview();
  const auto view = static_cast<std::size_t>(view_index);
  const int image = dataset->views.at(view).images.at(image_index), instance = instances.at(instance_index).id;
  running = std::async(std::launch::async, [view, image, instance] {
    return CompareBop(*dataset, view, image, instance, *segmented);
  });
}

void StartSegmentation(bool compare = false)
{
  ResetPreview();
  segmented.reset();
  candidate_index = 0;
  compare_after_segmentation = compare;
  const auto view = static_cast<std::size_t>(view_index);
  const int image = dataset->views.at(view).images.at(image_index);
  const auto method = mask_method;
  segmenting = std::async(std::launch::async, [view, image, method] {
    return SegmentBop(*dataset, view, image, method);
  });
}

void StartPrompt(std::optional<cv::Point> point = {})
{
  ResetPreview();
  candidate_index = 0;
  if (segmented) {
    segmented->candidates.clear();
    segmented->details.erase("prompt_pixel");
    mask_preview_dirty = true;
  }
  const auto view = static_cast<std::size_t>(view_index);
  const int image = dataset->views.at(view).images.at(image_index);
  const auto model = cad_models.empty() ? std::optional<int>{} : cad_models.at(model_index);
  const auto method = mask_method;
  compare_after_segmentation = false;
  segmenting = std::async(std::launch::async, [view, image, method, point, model] {
    return PromptBop(*dataset, view, image, method, point, model);
  });
}

void StartCandidateFit(bool compare_poses = false)
{
  ResetPreview();
  const auto view = static_cast<std::size_t>(view_index), candidate = static_cast<std::size_t>(candidate_index);
  const int image = dataset->views.at(view).images.at(image_index), model = cad_models.at(model_index);
  comparing_foundationpose = compare_poses;
  running = std::async(std::launch::async, [view, image, candidate, model, compare_poses] {
    return compare_poses ? CompareFoundationPoseCandidate(*dataset, view, image, model, *segmented, candidate) :
                           FitBopCandidate(*dataset, view, image, model, *segmented, candidate);
  });
}

void StartPredictionReview()
{
  ResetPreview();
  const auto view = static_cast<std::size_t>(view_index), rank = static_cast<std::size_t>(pose_rank - 1);
  const int image = dataset->views.at(view).images.at(image_index), instance = instances.at(instance_index).id;
  const auto file = pose_file;
  running = std::async(std::launch::async, [view, image, instance, file, rank] {
    return ReviewBopPrediction(*dataset, view, image, instance, file, rank);
  });
}

bool Busy()
{
  return GraspReviewBusy() || picker.Active() || loading_dataset.valid() || running.valid() || segmenting.valid() ||
         checking_consistency.valid() || download_status.active;
}

void OpenConsistencyResult(Result completed)
{
  const auto& report = completed.report;
  const auto& comparison = report.at("pose_consistency");
  consistency_paths.clear();
  for (const auto& view : comparison.at("views")) {
    consistency_paths.push_back(std::filesystem::u8path(view.at("path").get<std::string>()));
  }
  consistency_position_mm = comparison.at("max_position_difference_m").get<double>() * 1000;
  consistency_rotation_deg = comparison.at("max_rotation_difference_deg").get<double>();
  if (report.contains("fusion")) {
    fusion_voxel_mm = report.at("fusion").at("voxel_m").get<double>() * 1000;
    fusion_tolerance_mm = report.at("fusion").at("correspondence_m").get<double>() * 1000;
  }
  consistency_result = std::move(completed);
  check_held_out_pose = consistency_result->report.contains("held_out_pose_validation");
  held_out_preview.reset();
  held_out_fold = 0;
  reviewing_consistency = true;
  show_baseline_pose = false;
  pan = {};
  zoom = 1;
  error.clear();
  saved.clear();
}

void Poll()
{
  try {
    if (awaiting_download) {
      download_status = downloader->Get();
      if (!download_status.active) {
        awaiting_download = false;
        if (download_status.complete) {
          if (download_status.dataset_id == "efficient-sam" || download_status.dataset_id == "sam2.1-tiny" ||
              download_status.dataset_id == "sam2.1-meta-tiny") {
            mask_method = ParseMaskMethod(download_status.dataset_id);
            if (!SupportsPointPrompts(mask_method)) point_mask_mode = false;
            segmented.reset();
            ResetPreview();
          } else if (download_status.dataset_id == "bop-ycbv-poses") {
            saved = "YCB-Video research predictions are ready";
          } else if (download_status.dataset_id == "foundationpose") {
            saved = "FoundationPose is ready";
          } else if (download_status.dataset_id == "lightglue-superpoint") {
            study_feature_method = 2;
            saved = "SuperPoint + LightGlue is ready for dataset studies";
          } else if (download_status.dataset_id == "nerf-pytorch-cpu") {
            saved = "NeRF-pytorch CPU training runtime is ready";
          } else if (download_status.dataset_id == "fast-foundationstereo") {
            saved = "Fast-FoundationStereo is ready in Dataset lab";
          } else if (download_status.dataset_id == "eth3d-stereo-training") {
            saved = "ETH3D stereo data is ready in Dataset lab";
          } else if (download_status.dataset_id == "mapanything-apache") {
            saved = "MapAnything is ready in Dataset lab";
          } else if (download_status.dataset_id == "pose-baseline-14") {
            OpenDataset(download_status.result_path / "itodd");
          } else if (download_status.dataset_id == "xyzibd-multiview") {
            if (reviewing_consistency || reviewing_grasps) saved = "XYZ-IBD calibrated captures are ready";
            else OpenDataset(download_status.result_path / "xyzibd");
          } else if (download_status.dataset_id == "usda-handeye") {
            OpenJob(download_status.result_path / "ds1-camera0.json");
          } else {
            OpenDataset(download_status.result_path);
          }
          open_window = false;
        } else if (!download_status.error.empty()) {
          error = download_status.error;
        }
      }
    }
    if (auto picked = picker.Poll()) {
      if (!picked->error.empty()) throw std::runtime_error(picked->error);
      if (!picked->path.empty()) {
        if (selection == Pick::Job) {
          OpenJob(picked->path);
        } else if (selection == Pick::Dataset) {
          OpenDataset(picked->path);
          open_window = false;
        } else if (selection == Pick::Predictions) {
          pose_file = picked->path;
          pose_rank = 1;
          ResetPreview();
        } else if (selection == Pick::Benchmark || selection == Pick::BenchmarkReference) {
          const bool compare = selection == Pick::BenchmarkReference;
          const auto metrics = compare ? study_result->report.at("dataset_study").at("metrics") : Json::object();
          const auto source = compare ? std::filesystem::u8path(metrics.at("benchmark_summary").get<std::string>()) : picked->path;
          const auto checksum = metrics.value("benchmark_sha256", "");
          const auto reference = compare ? picked->path : std::filesystem::path{};
          error.clear();
          saved.clear();
          reviewing_study = true;
          reviewing_consistency = false;
          running = std::async(std::launch::async, AnalyzePerceptionBenchmark, source, reference, checksum);
        } else if (selection == Pick::Guidance) {
          error.clear();
          saved.clear();
          applying_guidance = true;
          running = std::async(std::launch::async, ApplyFoundationPoseGuidance, *result, picked->path);
        } else if (selection == Pick::GuidanceDataset) {
          error.clear(); saved.clear();
          running = std::async(std::launch::async, EvaluateStudyGuidance, consistency_paths, picked->path,
                               consistency_position_mm * .001, consistency_rotation_deg);
        } else if (selection == Pick::Renders) {
          error.clear();
          saved.clear();
          running = std::async(std::launch::async, EvaluateStudyRenders, study_result->report, picked->path, study_render_grid == 1);
        } else if (selection == Pick::StereoStudy) {
          error.clear(); saved.clear();
          running = std::async(std::launch::async, RunFastFoundationStereo, picked->path, study_stereo_frame);
        } else if (selection == Pick::OriginalGsRenders) {
          error.clear(); saved.clear();
          const auto& inputs = study_result->report.at("dataset_study").at("inputs");
          const auto manifest = std::filesystem::u8path(inputs.at("export_manifest").get<std::string>());
          std::error_code status;
          if (std::filesystem::is_regular_file(manifest, status)) {
            running = std::async(std::launch::async, ImportStudy3dgsRenders, study_result->report, picked->path, std::filesystem::path{});
          } else {
            gs_render_directory = picked->path;
            selection = Pick::OriginalGsInputs;
            picker.OpenFile(InitialFolder());
            saved = "Select the original neural-manifest.json";
          }
        } else if (selection == Pick::OriginalGsInputs) {
          error.clear(); saved.clear();
          running = std::async(std::launch::async, ImportStudy3dgsRenders, study_result->report,
                               std::exchange(gs_render_directory, {}), picked->path);
        } else if (selection == Pick::ModelInputs) {
          error.clear(); saved.clear();
          const auto& operation = study_result->report.at("dataset_study").at("operation").get_ref<const std::string&>();
          const auto replay = IsGaussianCpuStudy(operation) ? RenderStudyGaussianCpu : RenderStudyNerf;
          running = std::async(std::launch::async, replay, study_result->report, picked->path);
        } else if (selection == Pick::NerfSurfaceInputs) {
          error.clear(); saved.clear();
          running = std::async(std::launch::async, EvaluateStudyNerfSurface, study_result->report, picked->path);
        } else if (selection == Pick::RenderReference) {
          error.clear(); saved.clear();
          running = std::async(std::launch::async, CompareStudyRenders, study_result->report, picked->path);
        } else if (selection == Pick::PoseReport) {
          if (std::find(consistency_paths.begin(), consistency_paths.end(), picked->path) == consistency_paths.end()) {
            consistency_paths.push_back(picked->path);
            consistency_result.reset();
            error.clear();
            saved.clear();
          }
        } else if (selection == Pick::StudyExport) {
          error.clear();
          saved.clear();
          running = std::async(std::launch::async, ExportDatasetStudy, study_result->report, picked->path);
        } else {
          const bool consistency = selection == Pick::ConsistencyExport;
          const std::string base = consistency ? "pose-consistency" : "industrial-report";
          auto file = picked->path / (base + ".json");
          for (unsigned copy = 1; std::filesystem::exists(file); ++copy) {
            file = picked->path / (base + "-" + std::to_string(copy) + ".json");
          }
          SaveReport(file, consistency ? consistency_result->report : result->report);
          saved = file.u8string();
        }
      }
    }
    if (loading_dataset.valid() && loading_dataset.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
      dataset = loading_dataset.get();
      view_index = image_index = model_index = 0;
      cad_models = BopModels(*dataset);
      SelectImage();
      if (std::exchange(initial_automatic, false)) {
        if (point_mask_mode) StartPrompt();
        else StartSegmentation(true);
      } else if (std::exchange(fit_first_frame, false) && !instances.empty()) {
        StartFit();
      }
    }
    if (segmenting.valid() && segmenting.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
      segmented = segmenting.get();
      mask_preview_dirty = true;
      if (std::exchange(compare_after_segmentation, false) && !instances.empty()) StartComparison();
    }
    if (checking_consistency.valid() && checking_consistency.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
      OpenConsistencyResult(checking_consistency.get());
    }
    if (running.valid() && running.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
      auto completed = running.get();
      opening_job = false;
      applying_guidance = false;
      if (opening_benchmark_case) {
        opened = *opening_benchmark_case;
        opening_benchmark_case.reset();
        reviewing_study = false;
        reviewing_consistency = false;
        dataset.reset();
        segmented.reset();
        ResetPreview();
      }
      if (completed.report.contains("pose_consistency")) {
        OpenConsistencyResult(std::move(completed));
        return;
      }
      if (completed.report.contains("dataset_study")) {
        study_result = std::move(completed);
        if (study_result->report.at("dataset_study").value("operation", "") == "nerf_surface") {
          const auto& metrics = study_result->report.at("dataset_study").at("metrics");
          study_density_m_inv = metrics.at("density_threshold_m_inv").get<float>();
          study_surface_resolution = metrics.value("surface_resolution", 64);
        }
        if (study_result->report.at("dataset_study").value("result_bundle", false))
          saved = "Result bundle: " + study_result->report.at("dataset_study").at("output").get<std::string>();
        reviewing_study = true;
        reviewing_consistency = false;
        pan = {};
        zoom = 1;
        return;
      }
      result = std::move(completed);
      if (result->report.contains("mask_comparison") && result->report["mask_comparison"].contains("candidate")) {
        candidate_index = result->report["mask_comparison"]["candidate"].get<int>();
        const int object = result->report.at("dataset").at("object_id").get<int>();
        const auto model = std::find(cad_models.begin(), cad_models.end(), object);
        if (model != cad_models.end()) model_index = static_cast<int>(model - cad_models.begin());
        mask_preview_dirty = true;
      }
    }
  } catch (const std::exception& problem) {
    opening_job = false;
    opening_benchmark_case.reset();
    applying_guidance = false;
    const std::string message = problem.what();
    if (message.rfind("Dataset study cancelled", 0) == 0) {
      error.clear();
      saved = "Study canceled";
    } else error = message;
  }
}

void PickPath(Pick type)
{
  selection = type;
  try {
    if (type == Pick::Export || type == Pick::ConsistencyExport || type == Pick::StudyExport || type == Pick::Dataset ||
        type == Pick::Renders || type == Pick::OriginalGsRenders || type == Pick::GuidanceDataset) picker.OpenDirectory(InitialFolder());
    else if (type == Pick::PoseReport && !consistency_paths.empty()) picker.OpenFile(consistency_paths.back().parent_path());
    else picker.OpenFile(InitialFolder());
  } catch (const std::exception& problem) {
    error = problem.what();
  }
}

std::string ViewName(const DatasetView& view)
{
  return view.scene.parent_path().filename().u8string() + " / " + view.scene.filename().u8string() +
         (view.sensor.empty() ? "" : " · " + view.sensor.substr(1));
}

std::string InstanceName(const Instance& row)
{
  auto label = "Object " + std::to_string(row.model) + " / Instance " + std::to_string(row.id);
  if (row.visibility >= 0) label += " / " + std::to_string(static_cast<int>(row.visibility * 100)) + "% visible";
  return label;
}

void StartDownload(const char* id)
{
  try {
    const auto cache = IndustrialCache();
    if (!downloader) downloader = std::make_unique<studio::DatasetDownload>(
      std::filesystem::u8path(PERCEPTION_INDUSTRIAL_TOOLS), std::filesystem::path{},
      studio::DatasetDownloadOptions{}, cache);
    error.clear();
    const std::string_view key(id);
    std::uint64_t limit = key == "nerf-pytorch-cpu" ? 2'000'000 : key == "lightglue-superpoint" ? 120'000'000 : key == "sam2.1-meta-tiny" ? 250'000'000 : key == "foundationpose" ? 200'000'000 :
      (key == "efficient-sam" || key == "sam2.1-tiny" ? 95'000'000 : 1'900'000'000);
    if (key == "fast-foundationstereo") limit = 130'000'000;
    if (key == "eth3d-stereo-training") limit = 35'000'000;
    if (key == "xyzibd-multiview") limit = 400'000'000;
    if (key == "mapanything-apache") limit = 6'000'000'000;
    awaiting_download = downloader->Start(id, cache, limit);
    download_status = downloader->Get();
    if (!awaiting_download) error = download_status.error;
  } catch (const std::exception& problem) {
    error = problem.what();
  }
}

void PoseSetupHint()
{
  if (FoundationPoseInstalled() || !ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) return;
  if (!NvidiaFoundationPoseSelected()) ImGui::SetTooltip("Choose Install CPU model next to Pose backend");
#ifdef __APPLE__
  else ImGui::SetTooltip("Select FoundationPose · ONNX CPU on macOS");
#else
  else ImGui::SetTooltip("Choose Set up CUDA next to Pose backend");
#endif
}

void DrawReferenceOptions(bool comparing)
{
  if (instances.empty()) return;
  ImGui::SetNextItemWidth(285);
  if (ImGui::BeginCombo("Reference instance", InstanceName(instances.at(instance_index)).c_str())) {
    for (std::size_t i = 0; i < instances.size(); ++i) {
      ImGui::PushID(static_cast<int>(i));
      if (ImGui::Selectable(InstanceName(instances[i]).c_str(), i == static_cast<std::size_t>(instance_index))) {
        instance_index = static_cast<int>(i);
        ResetPreview();
      }
      ImGui::PopID();
    }
    ImGui::EndCombo();
  }
  ImGui::SameLine();
  if (comparing) {
    if (ImGui::Button("Compare with reference")) StartComparison();
  } else {
    if (ImGui::Button("Fit CAD")) StartFit();
    ImGui::SameLine();
    ImGui::BeginDisabled(!FoundationPoseInstalled());
    if (ImGui::Button("Compare poses")) StartFit(true);
    ImGui::EndDisabled();
    PoseSetupHint();
  }
}

std::string CandidateName(int index)
{
  return "Candidate " + std::to_string(index + 1);
}

void DrawAutomaticOptions()
{
  struct Option { MaskMethod method; bool point; const char* label; };
  constexpr Option options[]{
    {MaskMethod::Depth, false, "Depth geometry"},
    {MaskMethod::EfficientSam, false, "Depth + EfficientSAM"},
    {MaskMethod::MetaSam21, false, "Depth + SAM 2.1 (Meta PyTorch)"},
    {MaskMethod::MetaSam21, true, "Point prompt (Meta PyTorch)"},
    {MaskMethod::Sam21, false, "Depth + SAM 2.1 (ONNX)"},
    {MaskMethod::Sam21, true, "Point prompt (ONNX)"},
  };
  const auto selected = std::find_if(std::begin(options), std::end(options), [](const auto& option) {
    return option.method == mask_method && option.point == point_mask_mode;
  });
  ImGui::SetNextItemWidth(280);
  if (ImGui::BeginCombo("##Segmentation method", selected->label)) {
    for (const auto& option : options) {
      if (!ImGui::Selectable(option.label, &option == selected)) continue;
      mask_method = option.method;
      point_mask_mode = option.point;
      segmented.reset();
      ResetPreview();
      if (point_mask_mode && MaskModelInstalled(mask_method)) StartPrompt();
    }
    ImGui::EndCombo();
  }
  if (!MaskModelInstalled(mask_method)) {
    ImGui::SameLine();
    if (ImGui::Button("Download model")) StartDownload(MaskMethodId(mask_method));
  } else if (point_mask_mode) {
    if (!segmented && !segmenting.valid()) {
      ImGui::SameLine();
      if (ImGui::Button("Show image")) StartPrompt();
    }
  } else {
    ImGui::SameLine();
    if (ImGui::Button("Segment scene")) StartSegmentation();
  }
  if (!segmented) return;
  const bool has_masks = !segmented->candidates.empty();
  if (!has_masks && !point_mask_mode) {
    ImGui::TextDisabled("No object candidates");
    DrawReferenceOptions(true);
    return;
  }
  if (has_masks) {
    ImGui::SetNextItemWidth(145);
    if (ImGui::BeginCombo("##Candidate", CandidateName(candidate_index).c_str())) {
      for (std::size_t i = 0; i < segmented->candidates.size(); ++i) {
        if (ImGui::Selectable(CandidateName(static_cast<int>(i)).c_str(), i == static_cast<std::size_t>(candidate_index))) {
          candidate_index = static_cast<int>(i);
          mask_preview_dirty = true;
          ResetPreview();
        }
      }
      ImGui::EndCombo();
    }
  }
  if (!cad_models.empty()) {
    if (has_masks) ImGui::SameLine();
    ImGui::SetNextItemWidth(135);
    const auto model = "CAD " + std::to_string(cad_models.at(model_index));
    if (ImGui::BeginCombo("##CAD model", model.c_str())) {
      for (std::size_t i = 0; i < cad_models.size(); ++i) {
        const auto label = "CAD " + std::to_string(cad_models[i]);
        const bool selected = i == static_cast<std::size_t>(model_index);
        if (ImGui::Selectable(label.c_str(), selected) && !selected) {
          model_index = static_cast<int>(i);
          ResetPreview();
          if (point_mask_mode && segmented->details.contains("prompt_pixel")) {
            const auto& p = segmented->details.at("prompt_pixel");
            StartPrompt(cv::Point(p.at(0), p.at(1)));
          }
        }
      }
      ImGui::EndCombo();
    }
    if (has_masks && !segmenting.valid()) {
      ImGui::SameLine();
      if (ImGui::Button("Fit candidate")) StartCandidateFit();
      ImGui::SameLine();
      ImGui::BeginDisabled(!FoundationPoseInstalled());
      if (ImGui::Button("Compare poses")) StartCandidateFit(true);
      ImGui::EndDisabled();
      PoseSetupHint();
    }
  }
  if (point_mask_mode) {
    if (!has_masks && segmented->details.contains("prompt_pixel")) ImGui::TextDisabled("No mask with usable depth");
    ImGui::TextDisabled("Click an object to generate masks");
  } else {
    DrawReferenceOptions(true);
  }
  const int previous = candidate_index;
  if (const auto point = DrawMaskPreview(*segmented, candidate_index, mask_preview_dirty, point_mask_mode)) {
    StartPrompt(point);
  }
  if (previous != candidate_index) ResetPreview();
}

void ComparePublishedPoses(const std::filesystem::path& directory)
{
  ResetPreview();
  const auto view = static_cast<std::size_t>(view_index);
  const int image = dataset->views.at(view).images.at(image_index), instance = instances.at(instance_index).id;
  running = std::async(std::launch::async, [view, image, instance, directory] {
    Result result;
    result.report = {{"schema_version", 1}, {"units", "meters"}, {"image", image}, {"instance", instance},
                     {"scene", dataset->views.at(view).scene.filename().u8string()},
                     {"published_comparison", Json::array()}};
    auto& entries = result.report["published_comparison"];
    for (const auto* name : kPublishedPoses) {
      const auto file = directory / (std::string(name) + ".csv");
      try {
        auto row = ReviewBopPrediction(*dataset, view, image, instance, file, 0).report;
        entries.push_back({{"method", name}, {"reference", std::move(row.at("reference"))}});
      } catch (const std::exception& problem) {
        entries.push_back({{"method", name}, {"error", problem.what()}});
      }
    }
    return result;
  });
}

void DrawPredictionOptions()
{
  if (ImGui::Button("Open pose CSV…")) PickPath(Pick::Predictions);
  if (dataset->root.filename() == "ycbv") {
    ImGui::SameLine();
    const auto directory = IndustrialCache() / "bop-ycbv-poses";
    if (std::filesystem::is_directory(directory)) {
      ImGui::SetNextItemWidth(ImGui::CalcTextSize("Published YCB-V results").x +
                              ImGui::GetFrameHeight() + 2 * ImGui::GetStyle().FramePadding.x);
      if (ImGui::BeginCombo("##Published pose files", "Published YCB-V results")) {
        for (const auto* name : kPublishedPoses) {
          const auto path = directory / (std::string(name) + ".csv");
          if (std::filesystem::is_regular_file(path) && ImGui::Selectable(name, path == pose_file)) {
            pose_file = path;
            pose_rank = 1;
            ResetPreview();
          }
        }
        ImGui::EndCombo();
      }
      SameLineIfFits("Compare published poses");
      if (ImGui::Button("Compare published poses")) ComparePublishedPoses(directory);
    } else if (ImGui::Button("Download YCB-V results")) {
      StartDownload("bop-ycbv-poses");
    }
  }
  if (pose_file.empty()) return;
  ImGui::TextUnformatted(pose_file.filename().u8string().c_str());
  ImGui::SetNextItemWidth(130);
  ImGui::InputInt("Score rank", &pose_rank);
  pose_rank = std::max(1, pose_rank);
  ImGui::SameLine();
  if (ImGui::Button("Review prediction")) StartPredictionReview();
}

void DrawDataset()
{
  const auto select_frame = [] {
    SelectImage();
    if (automatic && point_mask_mode && MaskModelInstalled(mask_method)) StartPrompt();
  };
  std::size_t frames = 0;
  for (const auto& view : dataset->views) frames += view.images.size();
  ImGui::Text("%s   |   %zu views   |   %zu depth frames", dataset->root.filename().u8string().c_str(),
              dataset->views.size(), frames);
  ImGui::BeginDisabled(Busy());
  ImGui::SetNextItemWidth(185);
  if (ImGui::BeginCombo("View", ViewName(dataset->views.at(view_index)).c_str())) {
    for (std::size_t i = 0; i < dataset->views.size(); ++i) {
      if (ImGui::Selectable(ViewName(dataset->views[i]).c_str(), i == static_cast<std::size_t>(view_index))) {
        view_index = static_cast<int>(i);
        image_index = 0;
        select_frame();
      }
    }
    ImGui::EndCombo();
  }
  const auto& images = dataset->views.at(view_index).images;
  ImGui::SameLine();
  ImGui::SetNextItemWidth(195);
  const auto image_text = std::to_string(images.at(image_index));
  if (ImGui::SliderInt("Image", &image_index, 0, static_cast<int>(images.size() - 1), image_text.c_str(),
                       ImGuiSliderFlags_NoInput | ImGuiSliderFlags_AlwaysClamp)) select_frame();
  ImGui::BeginDisabled(instances.empty());
  if (ImGui::RadioButton("Annotated fit", !automatic)) {
    automatic = false;
    ResetPreview();
  }
  ImGui::EndDisabled();
  ImGui::SameLine();
  if (ImGui::RadioButton("Automatic segmentation", automatic)) {
    automatic = true;
    ResetPreview();
  }
  if (automatic) DrawAutomaticOptions();
  else {
    DrawReferenceOptions(false);
    if (!instances.empty() && ImGui::TreeNode("Pose CSV and published results")) {
      DrawPredictionOptions();
      ImGui::TreePop();
    }
  }
  ImGui::EndDisabled();
}

void DrawClouds(const Result& preview, const char* observed_label = "Measured", const char* model_label = "Aligned CAD",
                const char* aligned_label = "FoundationPose", const char* baseline_label = "PCL CAD fit",
                bool frame_cad = false)
{
  if (preview.observed.empty()) return;
  if (!preview.baseline_model.empty() && !preview.aligned_model.empty()) {
    if (ImGui::RadioButton(aligned_label, !show_baseline_pose)) show_baseline_pose = false;
    ImGui::SameLine();
    if (ImGui::RadioButton(baseline_label, show_baseline_pose)) show_baseline_pose = true;
  } else if (!preview.baseline_model.empty()) {
    ImGui::TextUnformatted(baseline_label);
  } else if (preview.report.contains("pose_comparison")) {
    ImGui::TextUnformatted("FoundationPose");
  }
  const auto& cad = (show_baseline_pose && !preview.baseline_model.empty()) || preview.aligned_model.empty() ?
                    preview.baseline_model : preview.aligned_model;
  const auto& report = preview.report;
  std::optional<Pose> tcp, symmetric_tcp;
  bool virtual_tcp = false;
  const bool unconfirmed_tcp = report.contains("T_base_tcp_candidate");
  const auto* tcp_key = unconfirmed_tcp ? "T_base_tcp_candidate" : "T_base_tcp_goal";
  if (!show_baseline_pose && report.contains(tcp_key)) {
    const auto base_camera = ReadPose(report.at("T_base_camera_at_capture"), "T_base_camera_at_capture");
    tcp = base_camera.inverse() * ReadPose(report.at(tcp_key), tcp_key);
  }
  if (const auto symmetry = report.find("cad_symmetry");
      !show_baseline_pose && symmetry != report.end() && report.contains("object") &&
      report.at("object").contains("T_camera_object") && ImGui::TreeNodeEx("CAD symmetry", ImGuiTreeNodeFlags_DefaultOpen)) {
    try {
      Pose object_tcp = Pose::Identity();
      if (report.contains("guidance") && report.at("guidance").contains("T_object_tcp")) {
        object_tcp = ReadPose(report.at("guidance").at("T_object_tcp"), "T_object_tcp");
      } else {
        static float offset_mm[]{30.f, 0.f, 0.f};
        ImGui::SetNextItemWidth(215.f);
        ImGui::DragFloat3("Virtual TCP in CAD (mm)", offset_mm, .5f, -500.f, 500.f, "%.1f", ImGuiSliderFlags_AlwaysClamp);
        object_tcp.translation() = .001 * Eigen::Vector3d(offset_mm[0], offset_mm[1], offset_mm[2]);
        virtual_tcp = true;
      }
      const auto range = BopTcpSymmetryRange(*symmetry, object_tcp);
      ImGui::Text("Maximum TCP shift %.2f mm  ·  Maximum rotation %.1f°",
                  range.max_translation_m * 1000., range.max_rotation_deg);
      const auto camera_object = ReadPose(report.at("object").at("T_camera_object"), "T_camera_object");
      if (virtual_tcp) tcp = camera_object * object_tcp;
      if (tcp) symmetric_tcp = camera_object * range.alternate;
    } catch (const std::exception& problem) { ImGui::TextWrapped("%s", problem.what()); }
    ImGui::TreePop();
  }
  ImGui::PushStyleColor(ImGuiCol_Text, kScan);
  ImGui::Checkbox(observed_label, &show_scan);
  ImGui::PopStyleColor();
  if (!cad.empty()) {
    ImGui::SameLine();
    ImGui::PushStyleColor(ImGuiCol_Text, kCad);
    ImGui::Checkbox(model_label, &show_cad);
    ImGui::PopStyleColor();
  }
  ImGui::SameLine();
  ImGui::SetNextItemWidth(130);
  const char* views[] = {"3D", "Front XY", "Top XZ", "Side YZ"};
  const bool projection_changed = ImGui::Combo("##Projection", &projection, views, 4);
  ImGui::SameLine();
  if (ImGui::SmallButton("Fit view") || projection_changed) {
    zoom = 1;
    pan = {};
    yaw = -.35f;
    pitch = .45f;
  }

  const auto origin = ImGui::GetCursorScreenPos();
  const float width = ImGui::GetContentRegionAvail().x;
  const float height = std::clamp(std::min(width * .42f, ImGui::GetContentRegionAvail().y - 100.f), 200.f, 455.f);
  ImGui::InvisibleButton("Cloud match", {width, height},
                         ImGuiButtonFlags_MouseButtonLeft | ImGuiButtonFlags_MouseButtonRight);
  const auto& mouse = ImGui::GetIO();
  if (ImGui::IsItemHovered() && mouse.MouseWheel != 0) {
    zoom = std::clamp(zoom * std::exp(.17f * mouse.MouseWheel), .25f, 24.f);
  }
  if (ImGui::IsItemActive()) {
    if (projection == 0 && ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
      yaw += .008f * mouse.MouseDelta.x;
      pitch = std::clamp(pitch + .008f * mouse.MouseDelta.y, -1.55f, 1.55f);
    } else {
      pan.x += mouse.MouseDelta.x;
      pan.y += mouse.MouseDelta.y;
    }
  }
  const float cos_yaw = std::cos(yaw), sin_yaw = std::sin(yaw);
  const float cos_pitch = std::cos(pitch), sin_pitch = std::sin(pitch);
  const auto project = [&](const Vec3& p) -> ImVec2 {
    if (projection == 0) {
      const float depth = -p.x * sin_yaw + p.z * cos_yaw;
      return {p.x * cos_yaw + p.z * sin_yaw, p.y * cos_pitch - depth * sin_pitch};
    }
    if (projection == 2) return {p.x, p.z};
    if (projection == 3) return {p.z, p.y};
    return {p.x, p.y};
  };
  ImVec2 min{}, max{};
  bool have_bounds{};
  const auto include = [&](const Vec3& point) {
    const auto p = project(point);
    if (!have_bounds) { min = max = p; have_bounds = true; return; }
    min.x = std::min(min.x, p.x); min.y = std::min(min.y, p.y);
    max.x = std::max(max.x, p.x); max.y = std::max(max.y, p.y);
  };
  if (frame_cad && !cad.empty()) {
    std::for_each(preview.aligned_model.begin(), preview.aligned_model.end(), include);
    std::for_each(preview.baseline_model.begin(), preview.baseline_model.end(), include);
  } else {
    if (show_scan || !show_cad) std::for_each(preview.observed.begin(), preview.observed.end(), include);
    if (show_cad) std::for_each(cad.begin(), cad.end(), include);
  }
  Vec3 tcp_axes[4];
  if (tcp) {
    const auto length = std::clamp(.18f * std::max(max.x - min.x, max.y - min.y), .005f, .06f);
    for (int i = 0; i < 4; ++i) {
      Eigen::Vector3d point = Eigen::Vector3d::Zero();
      if (i > 0) point[i - 1] = length;
      point = *tcp * point;
      tcp_axes[i] = {static_cast<float>(point.x()), static_cast<float>(point.y()), static_cast<float>(point.z())};
      include(tcp_axes[i]);
    }
  }
  Vec3 symmetric_point;
  if (symmetric_tcp) {
    const auto point = symmetric_tcp->translation().cast<float>().eval();
    symmetric_point = {point.x(), point.y(), point.z()};
    include(symmetric_point);
  }
  const float scale = zoom * .88f * std::min(width / std::max(.001f, max.x - min.x),
                                            height / std::max(.001f, max.y - min.y));
  const ImVec2 finish{origin.x + width, origin.y + height};
  auto* draw = ImGui::GetWindowDrawList();
  draw->AddRectFilled(origin, finish, IM_COL32(13, 22, 31, 255), 6);
  draw->PushClipRect(origin, finish, true);
  const auto pixel = [&](const Vec3& point) -> ImVec2 {
    const auto p = project(point);
    return {origin.x + width / 2 + pan.x + (p.x - (min.x + max.x) / 2) * scale,
            origin.y + height / 2 + pan.y + (p.y - (min.y + max.y) / 2) * scale};
  };
  const auto plot = [&](const std::vector<Vec3>& points, ImU32 color) {
    for (const auto& point : points) {
      const auto at = pixel(point);
      if (at.x < origin.x || at.x >= finish.x || at.y < origin.y || at.y >= finish.y) continue;
      draw->AddRectFilled(at, {at.x + 1.6f, at.y + 1.6f}, color);
    }
  };
  if (show_cad) plot(cad, kCad);
  if (show_scan) plot(preview.observed, kScan);
  if (tcp) {
    const auto at = pixel(tcp_axes[0]);
    constexpr ImU32 colors[]{IM_COL32(255, 100, 105, 255), IM_COL32(96, 224, 133, 255), IM_COL32(111, 159, 255, 255)};
    for (int i = 0; i < 3; ++i) {
      const auto end = pixel(tcp_axes[i + 1]);
      draw->AddLine(at, end, IM_COL32(13, 22, 31, 255), 5.f);
      draw->AddLine(at, end, colors[i], 2.5f);
    }
    draw->AddCircleFilled(at, 3.f, IM_COL32_WHITE);
    const ImVec2 label{at.x + 8, at.y + 8};
    const auto* title = virtual_tcp ? "Virtual TCP" : unconfirmed_tcp ? "TCP candidate" : "TCP";
    const auto text_size = ImGui::CalcTextSize(title);
    draw->AddRectFilled({label.x - 4, label.y - 2}, {label.x + text_size.x + 4, label.y + text_size.y + 2},
                        IM_COL32(13, 22, 31, 240), 3);
    draw->AddText(label, IM_COL32_WHITE, title);
  }
  if (tcp && symmetric_tcp) {
    const auto at = pixel(symmetric_point);
    const auto nominal = pixel(tcp_axes[0]);
    constexpr ImU32 color = IM_COL32(255, 190, 104, 255);
    draw->AddLine(nominal, at, color, 1.5f);
    draw->AddCircle(at, 6.f, color, 0, 2.f);
    if ((nominal.x - at.x) * (nominal.x - at.x) + (nominal.y - at.y) * (nominal.y - at.y) > 24.f * 24.f)
      draw->AddText({at.x + 8.f, at.y - 16.f}, color, "Equivalent TCP");
  }
  draw->PopClipRect();
}

void DrawMatrix(const Json& report, const char* name)
{
  if (!report.contains(name) || !ImGui::TreeNode(name)) return;
  for (const auto& row : report.at(name)) {
    ImGui::Text("% .6f    % .6f    % .6f    % .6f", row[0].get<double>(), row[1].get<double>(),
                row[2].get<double>(), row[3].get<double>());
  }
  ImGui::TreePop();
}

void DrawPublishedComparison(const Json& report)
{
  const auto& entries = report.at("published_comparison");
  if (!ImGui::BeginTable("Published pose comparison", 3, ImGuiTableFlags_RowBg)) return;
  ImGui::TableSetupColumn("Method");
  ImGui::TableSetupColumn("Position error (mm)");
  ImGui::TableSetupColumn("Rotation error (°)");
  ImGui::TableHeadersRow();
  for (const auto& entry : entries) {
    ImGui::TableNextRow();
    ImGui::TableSetColumnIndex(0);
    ImGui::TextUnformatted(entry.at("method").get_ref<const std::string&>().c_str());
    ImGui::TableSetColumnIndex(1);
    if (entry.contains("error")) {
      ImGui::TextDisabled("Unavailable");
      if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", entry.at("error").get_ref<const std::string&>().c_str());
      continue;
    }
    const auto& reference = entry.at("reference");
    ImGui::Text("%.2f", 1000 * reference.value("symmetry_translation_error_m", reference.at("translation_error_m").get<double>()));
    ImGui::TableSetColumnIndex(2);
    ImGui::Text("%.2f", reference.value("symmetry_rotation_error_deg", reference.at("rotation_error_deg").get<double>()));
  }
  ImGui::EndTable();
}

void DrawFoundationPoseComparison(const Json& report)
{
  const auto& comparison = report.at("pose_comparison");
  if (report.contains("inference") && report.at("inference").contains("inputs")) {
    const auto& inputs = report.at("inference").at("inputs");
    if (inputs.contains("cad_texture") && inputs.at("cad_texture").at("sha256").is_null())
      ImGui::TextWrapped("Missing CAD texture %s. Restore it beside the mesh or download the dataset again.",
                         inputs.at("cad_texture").at("name").get_ref<const std::string&>().c_str());
  }
  const auto& baseline = comparison.at("pcl");
  const bool has_reference = report.contains("within_20mm_15deg");
  if (has_reference) {
    ImGui::TextUnformatted("Error limits  ·  20 mm / 15°");
  } else if (comparison.contains("between_methods")) {
    const auto& difference = comparison.at("between_methods");
    ImGui::Text("Pose difference  %.2f mm / %.2f°", 1000 * difference.at("translation_m").get<double>(),
                difference.at("rotation_deg").get<double>());
  }
  if (!ImGui::BeginTable("FoundationPose comparison", has_reference ? 5 : 3, ImGuiTableFlags_RowBg)) return;
  ImGui::TableSetupColumn("Method");
  if (has_reference) {
    ImGui::TableSetupColumn("Position (mm)");
    ImGui::TableSetupColumn("Rotation (°)");
  }
  ImGui::TableSetupColumn("Time (s)");
  ImGui::TableSetupColumn("Result");
  ImGui::TableHeadersRow();
  const auto row = [has_reference](const char* method, const Json& entry) {
    ImGui::TableNextRow();
    ImGui::TableSetColumnIndex(0);
    ImGui::TextUnformatted(method);
    const bool measured = entry.contains("reference");
    if (measured) {
      ImGui::TableSetColumnIndex(1);
      const auto& ref = entry.at("reference");
      ImGui::Text("%.2f", 1000 * ref.value("symmetry_translation_error_m", ref.at("translation_error_m").get<double>()));
      ImGui::TableSetColumnIndex(2);
      ImGui::Text("%.2f", ref.value("symmetry_rotation_error_deg", ref.at("rotation_error_deg").get<double>()));
    }
    ImGui::TableSetColumnIndex(has_reference ? 3 : 1);
    ImGui::Text("%.2f", entry.at("wall_ms").get<double>() * .001);
    ImGui::TableSetColumnIndex(has_reference ? 4 : 2);
    const auto& object = entry.at("object");
    const auto error = object.value("error", "");
    const char* status = "No pose";
    if (measured) status = entry.at("within_20mm_15deg").get<bool>() ? "Within limits" : "Outside limits";
    else if (object.contains("T_camera_object")) status = object.value("status", "") == "low_fit" ? "Low overlap" : "Estimated";
    ImGui::TextUnformatted(status);
    if (!error.empty() && ImGui::IsItemHovered()) ImGui::SetTooltip("%s", error.c_str());
  };
  row("PCL CAD fit", baseline);
  const auto backend = report.value("inference", Json::object()).value("backend", "");
  row(backend.rfind("NVIDIA ", 0) == 0 ? "FoundationPose (CUDA)" : "FoundationPose (CPU)", report);
  ImGui::EndTable();
}

void DrawResult()
{
  const auto& report = result->report;
  if (report.contains("published_comparison")) DrawPublishedComparison(report);
  if (report.contains("pose_comparison")) DrawFoundationPoseComparison(report);
  if (report.contains("recording")) {
    const auto& recording = report.at("recording");
    if (recording.is_object() && recording.contains("name") && recording.at("name").is_string()) {
      ImGui::TextUnformatted(recording.at("name").get_ref<const std::string&>().c_str());
      if (recording.contains("camera") && recording.at("camera").is_number_integer()) {
        ImGui::SameLine();
        ImGui::TextDisabled("Camera %d", recording.at("camera").get<int>());
      }
    }
  }
  if (report.contains("calibration")) {
    const auto& calibration = report.at("calibration");
    const auto& fit = calibration.at("fit");
    const auto& held_out = calibration.at("held_out");
    const bool has_held_out = held_out.at("samples").get<int>() > 0;
    if (calibration.value("method", "") == "provided") {
      ImGui::TextUnformatted(calibration.at("accepted").get<bool>() ? "Hand-eye · Provided transform" :
                                                                    "Hand-eye · Rejected transform");
    } else {
      const auto label = calibration.at("accepted").get<bool>() ?
        (has_held_out ? "Accepted" : "Fit only") : "Outside limits";
      ImGui::Text("Hand-eye   %s   |   %d poses   |   %.2f mm / %.2f° RMS",
                  label, fit.at("samples").get<int>(), fit.at("translation_rmse_m").get<double>() * 1000,
                  fit.at("rotation_rmse_deg").get<double>());
      if (ImGui::IsItemHovered() && calibration.contains("fitting_motion")) {
        const auto& motion = calibration.at("fitting_motion");
        ImGui::SetTooltip("Fitting rotation energy along the second axis (rad²)\nRobot %.4g  ·  Target %.4g  ·  Minimum %.4g",
          motion.at("robot_rotation_energy_rad2").at(1).get<double>(),
          motion.at("target_rotation_energy_rad2").at(1).get<double>(),
          motion.at("second_axis_threshold_rad2").get<double>());
      }
    }
    if (has_held_out) {
      ImGui::Text("Held-out   %d poses   |   %.2f mm / %.2f° RMS", held_out.at("samples").get<int>(),
                  held_out.at("translation_rmse_m").get<double>() * 1000, held_out.at("rotation_rmse_deg").get<double>());
    }
    if (!calibration.at("observations").empty() && ImGui::TreeNode("Per-capture error")) {
      const auto flags = ImGuiTableFlags_RowBg | ImGuiTableFlags_ScrollY;
      if (ImGui::BeginTable("Calibration captures", 5, flags, {0, 245})) {
        ImGui::TableSetupColumn("Capture");
        ImGui::TableSetupColumn("Split");
        ImGui::TableSetupColumn("Position (mm)");
        ImGui::TableSetupColumn("Rotation (°)");
        ImGui::TableSetupColumn("Reprojection (px)");
        ImGui::TableSetupScrollFreeze(0, 1);
        ImGui::TableHeadersRow();
        for (const auto& row : calibration.at("observations")) {
          ImGui::TableNextRow();
          ImGui::TableSetColumnIndex(0);
          if (row.contains("image")) ImGui::TextUnformatted(row.at("image").get_ref<const std::string&>().c_str());
          else ImGui::Text("%d", row.at("sample").get<int>());
          ImGui::TableSetColumnIndex(1);
          ImGui::TextUnformatted(row.at("held_out").get<bool>() ? "Held-out" : "Fit");
          ImGui::TableSetColumnIndex(2);
          ImGui::Text("%.2f", row.at("translation_error_m").get<double>() * 1000);
          ImGui::TableSetColumnIndex(3);
          ImGui::Text("%.2f", row.at("rotation_error_deg").get<double>());
          ImGui::TableSetColumnIndex(4);
          if (row.contains("reprojection_rmse_px")) ImGui::Text("%.2f", row.at("reprojection_rmse_px").get<double>());
        }
        ImGui::EndTable();
      }
      ImGui::TreePop();
    }
  }
  if (report.contains("mask_comparison")) {
    const auto& comparison = report.at("mask_comparison");
    const auto& baseline = comparison.at("reference_fit");
    ImGui::Text("Mask IoU %.1f%%   |   Reference used for scoring and association",
                100 * comparison.at("iou").get<double>());
    if (baseline.contains("reference")) {
      const auto& reference = baseline.at("reference");
      ImGui::Text("Annotated mask pose error   %.2f mm / %.2f°",
                  1000 * reference.value("symmetry_translation_error_m", reference.at("translation_error_m").get<double>()),
                  reference.value("symmetry_rotation_error_deg", reference.at("rotation_error_deg").get<double>()));
    } else {
      ImGui::TextDisabled("Annotated mask pose unavailable");
    }
    if (!comparison.contains("candidate")) ImGui::TextDisabled("No automatic candidate overlaps this reference");
  }
  if (report.contains("prediction")) {
    const auto& p = report.at("prediction");
    ImGui::Text("Imported pose   |   Score %.3f   |   Rank %zu of %zu",
                p.at("score").get<double>(), p.at("rank").get<std::size_t>() + 1, p.at("count").get<std::size_t>());
  }
  if (report.contains("object")) {
    const auto& object = report.at("object");
    if (object.contains("overlap")) {
      ImGui::Text("CAD fit   %s   |   %.1f%% overlap", object.at("accepted").get<bool>() ? "Overlap passed" : "Low overlap",
                  100 * object.at("overlap").get<double>());
      if (object.contains("inlier_rmse_m")) {
        ImGui::SameLine();
        ImGui::Text("|   %.2f mm RMS", object.at("inlier_rmse_m").get<double>() * 1000);
      }
    } else if (object.value("pose_method", "") == "foundationpose") {
      ImGui::Text("FoundationPose · %.1f%% depth inliers", 100 * report.at("inference").at("depth_inlier_score").get<double>());
    } else if (object.contains("error")) {
      ImGui::TextWrapped("%s", object.at("error").get_ref<const std::string&>().c_str());
    } else if (object.value("status", "") == "no_target_candidate") {
      ImGui::TextDisabled("No automatic mask covers the selected image point");
    } else if (object.value("status", "") != "external_pose") {
      ImGui::TextUnformatted("CAD fit   No initial match");
    }
    if (report.contains("reference") && !report.contains("pose_comparison")) {
      const auto& record = report.at("reference");
      const bool symmetry = record.contains("symmetry_rotation_error_deg");
      ImGui::Text("%s   %.2f mm / %.2f°", report.contains("mask_comparison") ? "Automatic mask pose error" :
                    (symmetry ? "Symmetry-adjusted reference" : "Reference error"),
                  record.at(symmetry ? "symmetry_translation_error_m" : "translation_error_m").get<double>() * 1000,
                  record.at(symmetry ? "symmetry_rotation_error_deg" : "rotation_error_deg").get<double>());
    }
    if (report.contains("guidance")) {
      const auto& guidance = report.at("guidance");
      const auto status = guidance.at("status").get<std::string>();
      const char* message = guidance.contains("tcp_validation") ? "TCP goal matches reference" : "TCP target calculated";
      if (status == "object_pose_ready") message = "Object pose calculated in robot base";
      else if (status == "calibration_outside_limits") message = "Hand-eye calibration outside limits";
      else if (status == "pose_outside_limits") message = "Object pose outside fit limits";
      else if (status == "missing_tool_pose_at_capture") message = "Wrist camera requires the robot tool pose at capture";
      else if (status == "capture_time_mismatch") message = "Camera and tool timestamps exceed the configured tolerance";
      else if (status == "tcp_reference_mismatch") message = "TCP candidate outside reference tolerance";
      ImGui::TextUnformatted(message);
      if (guidance.contains("tcp_validation")) {
        const auto& check = guidance.at("tcp_validation");
        ImGui::Text("Reference error   %.2f / %.2f mm   |   %.2f / %.2f°",
                    1000 * check.at("position_error_m").get<double>(), 1000 * check.at("max_position_error_m").get<double>(),
                    check.at("rotation_error_deg").get<double>(), check.at("max_rotation_error_deg").get<double>());
      }
    }
    DrawClouds(*result);
  }
  if ((report.contains("object") || report.contains("calibration")) && ImGui::TreeNode("Transforms")) {
    if (report.contains("calibration")) {
      DrawMatrix(report.at("calibration"), "T_tool_camera");
      if (!report.contains("T_base_camera_at_capture")) DrawMatrix(report.at("calibration"), "T_base_camera");
    }
    if (report.contains("object")) DrawMatrix(report.at("object"), "T_camera_object");
    for (const auto* key : {"T_base_camera_at_capture", "T_base_object", "T_base_tcp_goal", "T_base_tcp_candidate"}) {
      DrawMatrix(report, key);
    }
    ImGui::TreePop();
  }
}
}

void OpenJob(const std::filesystem::path& file)
{
  reviewing_grasps = false;
  reviewing_consistency = false;
  reviewing_study = false;
  opened = file;
  dataset.reset();
  segmented.reset();
  ResetPreview();
  open_window = true;
  opening_job = true;
  running = std::async(std::launch::async, RunJob, file);
}

void OpenStudyBenchmarkCase(const Json& row)
{
  if (Busy()) return;
  error.clear();
  saved.clear();
  opening_benchmark_case = std::filesystem::u8path(row.at("report").get<std::string>());
  opening_job = true;
  running = std::async(std::launch::async, ReadStudyBenchmarkCase, row);
}

void OpenDataset(const std::filesystem::path& folder, bool fit_first)
{
  reviewing_grasps = false;
  reviewing_consistency = false;
  study_result.reset();
  opened = folder;
  dataset.reset();
  pose_file.clear();
  pose_rank = 1;
  segmented.reset();
  automatic = initial_automatic = point_mask_mode = false;
  ResetPreview();
  open_window = true;
  fit_first_frame = fit_first;
  loading_dataset = std::async(std::launch::async, OpenBop, folder);
}

void OpenAutomaticDataset(const std::filesystem::path& folder, std::string_view method)
{
  const bool meta_point = method == "sam2.1-meta-point";
  const bool point = meta_point || method == "sam2.1-point";
  const auto requested = meta_point ? MaskMethod::MetaSam21 : point ? MaskMethod::Sam21 : ParseMaskMethod(method);
  OpenDataset(folder);
  automatic = initial_automatic = true;
  point_mask_mode = point;
  mask_method = requested;
}

void OpenWindow()
{
  open_window = true;
}

void WaitForIndustrialTasks()
{
  CancelDatasetStudy();
  const auto wait = [](auto& task) {
    if (!task.valid()) return;
    while (task.wait_for(std::chrono::milliseconds(50)) == std::future_status::timeout) CancelDatasetStudy();
    task.wait();
  };
  wait(loading_dataset);
  wait(segmenting);
  wait(checking_consistency);
  wait(running);
}

namespace {
void ContinueActionRow(float widget_width)
{
  const float right_edge = ImGui::GetCursorScreenPos().x + ImGui::GetContentRegionAvail().x;
  if (ImGui::GetItemRectMax().x + ImGui::GetStyle().ItemSpacing.x + widget_width <= right_edge)
    ImGui::SameLine();
}

bool RowAction(const char* label)
{
  SameLineIfFits(label);
  return ImGui::Button(label);
}

void FitLabeledInput(float preferred_width, const char* label)
{
  const float label_width = ImGui::CalcTextSize(label).x + ImGui::GetStyle().ItemInnerSpacing.x;
  ImGui::SetNextItemWidth(std::min(preferred_width, std::max(1.f, ImGui::GetContentRegionAvail().x - label_width)));
}

void DrawRecentStudies()
{
  if (ImGui::BeginPopup("Industrial results")) {
    const auto studies = RecentDatasetStudies();
    if (!studies.empty()) {
      ImGui::TextDisabled("Latest study per tool");
      for (const auto& entry : studies) {
        try {
          const auto& file = entry.file;
          auto operation = entry.operation;
          if (operation == "registration") operation = "Registration";
          else if (operation == "tsdf") operation = "TSDF surface";
          else if (operation == "tsdf_holdout") operation = "TSDF held-out depth";
          else if (operation == "calibration") operation = "Sensor calibration";
          else if (operation == "export_neural") operation = "Neural export";
          else if (operation == "evaluate_render") operation = "Render evaluation";
          else if (operation == "analyze_perception") operation = "Perception review";
          else if (operation == "evaluate_guidance") operation = "Virtual TCP evaluation";
          else if (operation == "bundle_adjustment") operation = "Bundle adjustment";
          else if (operation == "train_nerf") operation = "NeRF CPU training";
          else if (operation == "render_nerf") operation = "Saved NeRF render";
          else if (operation == "compare_renders") operation = "Render comparison";
          else if (operation == "compare_surface_depth") operation = "Surface depth comparison";
          else if (operation == "nerf_surface") operation = "NeRF density surface";
          else if (operation == "nerf_surface_holdout") operation = "NeRF surface held-out depth";
          else if (operation == "prepare_3dgs_holdout") operation = "3DGS held-out cameras";
          else if (operation == "evaluate_3dgs_holdout") operation = "3DGS render evaluation";
          else if (IsGaussianCpuStudy(operation)) operation = "Gaussian Splatting CPU";
          else if (operation == "render_baseline") operation = "Depth render baseline";
          else if (operation == "fast_foundationstereo") operation = "Fast-FoundationStereo";
          else if (operation == "mapanything_reconstruction") operation = "MapAnything reconstruction";
          const auto label = operation + " / " + file.parent_path().filename().u8string();
          if (ImGui::Selectable(label.c_str())) OpenJob(file);
        } catch (const std::exception&) { }
      }
    }
    if (studies.empty()) ImGui::TextDisabled("No saved studies yet");
    ImGui::EndPopup();
  }
}

void DrawDownloadStatus();

void DrawSources()
{
  ImGui::BeginDisabled(Busy());
  const auto examples = IndustrialCache();
  if (PrimaryAction("Open…")) ImGui::OpenPopup("Industrial open");
  if (!examples.empty()) {
    if (RowAction("Downloads…")) ImGui::OpenPopup("Industrial downloads");
    if (RowAction("Local examples")) ImGui::OpenPopup("Industrial examples");
    if (RowAction("Recent results")) ImGui::OpenPopup("Industrial results");
  }
  if (ImGui::BeginPopup("Industrial open")) {
    if (ImGui::MenuItem("Job or saved report…")) PickPath(Pick::Job);
    if (ImGui::MenuItem("BOP dataset folder…")) PickPath(Pick::Dataset);
    if (ImGui::MenuItem("Perception benchmark summary…")) PickPath(Pick::Benchmark);
    ImGui::EndPopup();
  }
  if (!examples.empty()) {
    if (ImGui::BeginPopup("Industrial examples")) {
      bool available = false;
      for (const auto& item : kExamples) {
        const auto path = examples / item.path;
        const bool exists = item.calibration ? std::filesystem::is_regular_file(path) :
                                              std::filesystem::is_directory(path);
        if (!exists) continue;
        available = true;
        if (ImGui::Selectable(item.title, path == opened)) {
          if (item.calibration) OpenJob(path);
          else OpenDataset(path);
          open_window = false;
        }
      }
      if (!available) ImGui::TextDisabled("No local examples");
      ImGui::EndPopup();
    }
    DrawRecentStudies();
    if (ImGui::BeginPopup("Industrial downloads")) {
      ImGui::TextDisabled("Datasets");
      if (ImGui::MenuItem("Fixed 14 pose cases")) StartDownload("pose-baseline-14");
      if (ImGui::MenuItem("XYZ-IBD · four calibrated captures")) StartDownload("xyzibd-multiview");
      for (const auto& item : kExamples) {
        if (!item.calibration && std::string_view(item.path).find('/') == std::string_view::npos &&
            ImGui::MenuItem(item.title)) StartDownload(item.path);
      }
      ImGui::Separator();
      if (ImGui::MenuItem("USDA robot calibration")) StartDownload("usda-handeye");
      if (ImGui::MenuItem("ETH3D stereo training data · 29 MB")) StartDownload("eth3d-stereo-training");
      ImGui::Separator();
      ImGui::TextDisabled("Models");
      if (ImGui::MenuItem("EfficientSAM-Ti   ·   41 MB")) StartDownload("efficient-sam");
      const char* meta = MaskModelInstalled(MaskMethod::MetaSam21) ? "Verify SAM 2.1 Tiny (Meta PyTorch)" :
                                                                  "SAM 2.1 Tiny (Meta PyTorch)";
      if (ImGui::MenuItem(meta)) StartDownload("sam2.1-meta-tiny");
      if (ImGui::IsItemHovered()) ImGui::SetTooltip("Meta source and checkpoint · 212 MB + Python runtime");
      if (ImGui::MenuItem("SAM 2.1 Tiny (ONNX)   ·   62 MB")) StartDownload("sam2.1-tiny");
      if (ImGui::MenuItem("FoundationPose ONNX CPU   ·   132 MB + runtime")) {
        StartDownload("foundationpose");
      }
      if (ImGui::MenuItem("SuperPoint + LightGlue CPU   ·   59 MB + runtime")) StartDownload("lightglue-superpoint");
      if (ImGui::MenuItem("NeRF and Gaussian CPU runtime")) StartDownload("nerf-pytorch-cpu");
      if (ImGui::MenuItem("Fast-FoundationStereo   ·   109 MB + runtime")) StartDownload("fast-foundationstereo");
      if (ImGui::MenuItem("MapAnything Apache   ·   4.9 GB + runtime")) StartDownload("mapanything-apache");
      ImGui::EndPopup();
    }
  }
  ImGui::EndDisabled();
  DrawDownloadStatus();
}

void DrawDownloadStatus()
{
  if (download_status.active) {
    if (download_status.phase == "downloading") ImGui::Text("Downloading %s", download_status.dataset_id.c_str());
    else ImGui::TextWrapped("%s", download_status.message.c_str());
    const auto megabytes = download_status.downloaded_bytes / 1'000'000.0;
    ImGui::Text("%.1f MB received", megabytes);
    ImGui::SameLine();
    if (ImGui::Button("Cancel download")) downloader->Cancel();
  } else if (download_status.cancelled) {
    ImGui::TextDisabled("Download cancelled. Existing verified files are kept.");
  }
}

void DrawPoseJobs()
{
  if (dataset) {
    ImGui::BeginDisabled(Busy());
    int backend = NvidiaFoundationPoseSelected() ? 1 : 0;
    ImGui::SetNextItemWidth(ImGui::CalcTextSize("FoundationPose · NVIDIA CUDA").x +
                            ImGui::GetFrameHeight() + 2 * ImGui::GetStyle().FramePadding.x);
    if (ImGui::Combo("Pose backend", &backend, "FoundationPose · ONNX CPU\0FoundationPose · NVIDIA CUDA\0")) {
      SetFoundationPoseBackend(backend ? "nvidia-cuda" : "onnx-cpu");
      ResetPreview();
    }
    const bool ready = FoundationPoseInstalled();
    if (!backend && !ready) {
      SameLineIfFits("Install CPU model");
      if (ImGui::Button("Install CPU model")) StartDownload("foundationpose");
      ImGui::SetItemTooltip("FoundationPose ONNX CPU · 132 MB plus runtime");
    }
    ImGui::EndDisabled();
    if (backend && DrawCudaSetup(Busy(), ready)) {
      ResetPreview();
      saved = "FoundationPose CUDA is ready";
    }
    DrawDataset();
  }
  if (loading_dataset.valid()) ImGui::TextUnformatted("Indexing dataset…");
  if (segmenting.valid()) ImGui::TextUnformatted(point_mask_mode ? "Preparing point masks…" : "Segmenting depth frame…");
  if (running.valid()) {
    ImGui::TextUnformatted(applying_guidance ? "Calculating robot coordinates…" :
                           comparing_foundationpose ? "Comparing PCL CAD fit and FoundationPose…" :
                                                       "Aligning CAD or processing job…");
  }
  if (!dataset && !result && !loading_dataset.valid() && !running.valid()) {
    ImGui::Spacing();
    ImGui::TextUnformatted("Open a job or choose an example to begin");
    ImGui::TextDisabled("1. Select a frame and part   2. Fit or compare poses   3. Apply robot setup and save");
  }
  if (result) {
    ImGui::Separator();
    DrawResult();
    ImGui::BeginDisabled(Busy());
    const auto& report = result->report;
    if (report.contains("inference") && report.contains("object") && report.at("object").contains("T_camera_object")) {
      if (ImGui::Button("Apply robot setup…")) PickPath(Pick::Guidance);
      ImGui::SameLine();
    }
    if (ImGui::Button("Save report…")) PickPath(Pick::Export);
    ImGui::SameLine();
    if (ImGui::Button("Copy JSON")) ImGui::SetClipboardText(result->report.dump(2).c_str());
    ImGui::EndDisabled();
  }
}


void DrawStereoStudyInputs()
{
  ImGui::SetNextItemOpen(true, ImGuiCond_Once);
  if (!ImGui::CollapsingHeader("Stereo depth · Fast-FoundationStereo")) return;
  std::error_code status;
  const bool eth3d_installed = std::filesystem::is_regular_file(IndustrialCache() / "eth3d-stereo-training/SOURCE.json", status);
  if (!StudyResearchInstalled("fast-foundationstereo")) {
    if (PrimaryAction("Download Fast-FoundationStereo")) StartDownload("fast-foundationstereo");
    if (!eth3d_installed && RowAction("Download ETH3D data (29 MB)")) StartDownload("eth3d-stereo-training");
    return;
  }
  if (eth3d_installed) {
    if (PrimaryAction("Evaluate ETH3D sample")) {
      error.clear(); saved.clear();
      running = std::async(std::launch::async, RunFastFoundationStereoEth3d);
    }
  } else if (PrimaryAction("Download ETH3D data (29 MB)")) {
    StartDownload("eth3d-stereo-training");
  }
  if (RowAction("Run author demo")) {
    error.clear(); saved.clear();
    running = std::async(std::launch::async, RunFastFoundationStereo, std::filesystem::path{}, 1);
  }
  if (ImGui::Button("Run stereo.json…")) PickPath(Pick::StereoStudy);
  if (ImGui::IsItemHovered()) ImGui::SetTooltip("Open a calibrated stereo.json file and run the selected frame.");
  constexpr float frame_width = 100.f;
  const auto& style = ImGui::GetStyle();
  const float frame_total_width = frame_width + style.ItemInnerSpacing.x + ImGui::CalcTextSize("Frame").x;
  ContinueActionRow(frame_total_width);
  ImGui::SetNextItemWidth(frame_width);
  if (ImGui::InputInt("Frame", &study_stereo_frame)) study_stereo_frame = std::max(1, study_stereo_frame);
  if (ImGui::IsItemHovered()) ImGui::SetTooltip("One-based frame in the selected stereo.json file.");
}

void DrawDatasetLab()
{
  ImGui::TextWrapped("Dataset geometry, reconstruction and sensor calibration. All inputs come from saved datasets.");
  ImGui::BeginDisabled(Busy());
  DrawStereoStudyInputs();
  if (dataset) {
    const bool have_report = study_result.has_value() && !opening_job;
    static std::string inputs_for_run;
    if (have_report) {
      const auto run = study_result->report.at("dataset_study").at("output").get<std::string>();
      if (run != inputs_for_run) {
        ImGui::SetNextItemOpen(false);
        inputs_for_run = run;
      }
    }
    const bool show_inputs = !have_report || ImGui::TreeNode("Study inputs");
    if (show_inputs) {
      ImGui::TextDisabled("%s", dataset->root.filename().u8string().c_str());
      FitLabeledInput(230.f, "View");
      if (ImGui::BeginCombo("View", ViewName(dataset->views.at(view_index)).c_str())) {
        for (std::size_t i = 0; i < dataset->views.size(); ++i) {
          if (ImGui::Selectable(ViewName(dataset->views[i]).c_str(), i == static_cast<std::size_t>(view_index))) {
            view_index = static_cast<int>(i);
            image_index = 0;
            SelectImage();
          }
        }
        ImGui::EndCombo();
      }
      const auto& source_view = dataset->views.at(view_index);
      const auto& images = source_view.images;
      ContinueActionRow(170.f + ImGui::GetStyle().ItemInnerSpacing.x + ImGui::CalcTextSize("Capture").x);
      FitLabeledInput(170.f, "Capture");
      const auto frame = std::to_string(images.at(image_index));
      if (ImGui::SliderInt("Capture", &image_index, 0, static_cast<int>(images.size() - 1), frame.c_str(),
                          ImGuiSliderFlags_NoInput | ImGuiSliderFlags_AlwaysClamp)) SelectImage();
      FitLabeledInput(300.f, "Study");
      ImGui::Combo("Study", &study_operation,
        "Robust multi-view registration\0TSDF surface reconstruction\0RGB-D sensor calibration\0NeRF / Gaussian Splatting export\0Multi-view bundle adjustment\0MapAnything reconstruction\0");
      const bool neural_export = study_operation == 3;
      const bool mapanything = study_operation == 5;
      const int max_views = mapanything ? 8 : study_operation == 4 ? 12 : 24;
      std::vector<std::string> evaluation_sensors;
      if (neural_export) {
        for (const auto& view : dataset->views)
          if (view.scene == source_view.scene && view.sensor != source_view.sensor)
            evaluation_sensors.push_back(view.sensor.empty() ? "default" : view.sensor.substr(1));
        if (std::find(evaluation_sensors.begin(), evaluation_sensors.end(), study_evaluation_sensor) == evaluation_sensors.end())
          study_evaluation_sensor.clear();
      }
      const bool matching = study_operation == 2 || study_operation == 4;
      if (matching) {
        FitLabeledInput(240.f, "Image features");
        ImGui::Combo("Image features", &study_feature_method, "SIFT\0ORB\0SuperPoint + LightGlue (CPU)\0");
      }
      const bool matcher_missing = matching && study_feature_method == 2 && !StudyMatcherInstalled();
      if (matcher_missing) {
        ImGui::TextWrapped("Get the learned feature model before running this study.");
        if (ImGui::Button("Download feature model")) StartDownload("lightglue-superpoint");
      }
      const bool mapanything_missing = mapanything && !StudyResearchInstalled("mapanything-apache");
      if (mapanything_missing) {
        if (PrimaryAction("Download MapAnything")) StartDownload("mapanything-apache");
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("4.9 GB of model files plus Python runtime");
      }
      if (!mapanything && !instances.empty()) {
        ImGui::Checkbox("Selected part (annotation mask)", &study_part);
        if (study_part) {
          const float instance_width = std::min(280.f, ImGui::GetContentRegionAvail().x);
          ContinueActionRow(instance_width);
          ImGui::SetNextItemWidth(instance_width);
          if (ImGui::BeginCombo("##Study instance", InstanceName(instances.at(instance_index)).c_str())) {
            for (std::size_t i = 0; i < instances.size(); ++i) {
              if (ImGui::Selectable(InstanceName(instances[i]).c_str(), i == static_cast<std::size_t>(instance_index)))
                instance_index = static_cast<int>(i);
            }
            ImGui::EndCombo();
          }
        }
      }
      if (ImGui::TreeNode("Study settings")) {
        if (study_operation != 2 && study_operation != 4 && !mapanything) {
          ImGui::SetNextItemWidth(100);
          ImGui::InputDouble("Voxel (mm)", &study_voxel_mm, 0., 0., "%.2f");
        }
        ImGui::SetNextItemWidth(100);
        ImGui::InputInt("Maximum views", &study_max_frames);
        study_max_frames = std::clamp(study_max_frames, 2, max_views);
        if (study_operation != 2) {
          if (!evaluation_sensors.empty()) {
            ImGui::SetNextItemWidth(240);
            if (ImGui::BeginCombo("Evaluation sensor", study_evaluation_sensor.empty() ? "Capture split only" : study_evaluation_sensor.c_str())) {
              if (ImGui::Selectable("Capture split only", study_evaluation_sensor.empty())) study_evaluation_sensor.clear();
              for (const auto& sensor : evaluation_sensors)
                if (ImGui::Selectable(sensor.c_str(), study_evaluation_sensor == sensor)) study_evaluation_sensor = sensor;
              ImGui::EndCombo();
            }
          }
          const bool sensor_holdout = neural_export && !study_evaluation_sensor.empty();
          ImGui::Checkbox(sensor_holdout ? "Fit selected sensor only" : "Selected sensor only", &study_single_sensor);
          if (ImGui::IsItemHovered()) ImGui::SetTooltip(sensor_holdout ? "Fit the current View sensor and evaluate the separate sensor above." :
            "Use the current View sensor across captures.");
        }
        ImGui::PushStyleColor(ImGuiCol_Text, ImGui::GetStyle().Colors[ImGuiCol_TextDisabled]);
        ImGui::TextWrapped("%s", mapanything ? "Uses 2–8 images of the full scene with dataset camera priors." :
          "Uses calibrated views of the same scene. Dataset poses remain the input reference.");
        ImGui::PopStyleColor();
        ImGui::TreePop();
      }
      if (!study_extrinsics_known) ImGui::TextWrapped("This study needs dataset camera extrinsics. The XYZ-IBD examples include calibrated poses.");
      ImGui::BeginDisabled(!study_extrinsics_known || matcher_missing || mapanything_missing);
      if (PrimaryAction(mapanything ? "Run MapAnything" : "Run study")) {
        constexpr const char* operations[]{"registration", "tsdf", "calibration", "export_neural", "bundle_adjustment",
                                           "mapanything_reconstruction"};
        constexpr const char* feature_methods[]{"sift", "orb", "lightglue"};
        const bool sensor_holdout = neural_export && !study_evaluation_sensor.empty();
        Json options{{"operation", operations[study_operation]}, {"voxel_m", study_voxel_mm * .001},
                     {"max_frames", std::clamp(study_max_frames, 2, max_views)}, {"feature_method", feature_methods[study_feature_method]},
                     {"selected_sensor_only", study_operation != 2 && study_single_sensor && !sensor_holdout}};
        if (sensor_holdout) {
          options["neural_evaluation_sensor"] = study_evaluation_sensor;
          if (study_single_sensor)
            options["neural_fit_sensors"] = {source_view.sensor.empty() ? "default" : source_view.sensor.substr(1)};
        }
        const auto source = *dataset;
        const auto view = static_cast<std::size_t>(view_index);
        const auto image = images.at(image_index);
        const std::optional<int> instance = !mapanything && study_part && !instances.empty() ?
          std::optional<int>(instances.at(instance_index).id) : std::nullopt;
        study_result.reset();
        error.clear();
        saved.clear();
        running = std::async(std::launch::async, RunBopStudy, source, view, image, instance, options);
      }
      ImGui::EndDisabled();
    }
    if (show_inputs && have_report) ImGui::TreePop();
  } else if (!study_result) {
    ImGui::TextDisabled("Choose a calibrated BOP dataset from Open or Local examples.");
  }
  ImGui::EndDisabled();
  if (loading_dataset.valid()) ImGui::TextDisabled("Indexing dataset...");
  if (study_result && !opening_job) {
    DrawDatasetStudyReport(study_result->report);
    const auto operation = study_result->report.at("dataset_study").at("operation").get<std::string>();
    const bool training_prior = operation == "render_baseline" || operation == "train_nerf" ||
                                operation == "render_nerf" || operation == "export_neural";
    const bool surface_evaluation = operation == "tsdf_holdout" || operation == "nerf_surface_holdout";
    if (IsGaussianCpuStudy(operation)) {
      if (ImGui::TreeNode("Gaussian centers")) {
        DrawClouds(*study_result, "Fitted centers", "Initial centers");
        ImGui::TreePop();
      }
    } else if (training_prior || operation == "calibration" || operation == "bundle_adjustment" || surface_evaluation) {
      if (ImGui::TreeNode(training_prior ? "Training depth prior" : surface_evaluation ? "3D surface preview" : "3D observations")) {
        DrawClouds(*study_result, training_prior ? "Training points" : operation == "tsdf_holdout" ? "Fused surface" :
          operation == "nerf_surface_holdout" ? "Learned density surface" : operation == "bundle_adjustment" ? "Optimized landmarks" : "Matched depth",
          operation == "tsdf_holdout" ? "Fitting depth" : "Initial");
        ImGui::TreePop();
      }
    } else {
      const char* label = operation == "registration" ? "Optimized" : operation == "nerf_surface" ? "Learned density surface" :
        operation == "fast_foundationstereo" ? "Predicted stereo points" :
        operation == "mapanything_reconstruction" ? "Reconstructed points" : "Result";
      DrawClouds(*study_result, label,
                 operation == "tsdf" || operation == "mapanything_reconstruction" ? "Measured depth" : "Initial");
    }
    ImGui::BeginDisabled(Busy());
    if (operation == "export_neural") {
      ImGui::SetNextItemWidth(210);
      ImGui::Combo("Render grid", &study_render_grid, "Dataset / Nerfstudio\0Centered COLMAP / 3DGS\0");
      if (ImGui::Button("Render depth baseline")) {
        error.clear();
        running = std::async(std::launch::async, RenderStudyBaseline, study_result->report, study_render_grid == 1);
      }
      ImGui::SameLine();
      if (ImGui::Button("Evaluate rendered views...")) PickPath(Pick::Renders);
      if (ImGui::TreeNode("TSDF held-out depth")) {
        ImGui::TextWrapped("Fuse the fitting captures, then score the mesh against depth in the held-out captures.");
        ImGui::SetNextItemWidth(105);
        ImGui::InputDouble("Voxel (mm)", &study_tsdf_check_voxel_mm, .5, 1., "%.2f");
        study_tsdf_check_voxel_mm = std::clamp(study_tsdf_check_voxel_mm, .5, 50.);
        if (ImGui::Button("Fuse and evaluate")) {
          error.clear();
          saved.clear();
          running = std::async(std::launch::async, EvaluateStudyTsdf, study_result->report, study_tsdf_check_voxel_mm * .001);
        }
        ImGui::TreePop();
      }
      if (ImGui::TreeNode("NeRF CPU training")) {
        ImGui::TextWrapped("Train a small NeRF-pytorch network on the training captures, then render the held-out views. Select one part and prepare a fresh neural export.");
        ImGui::SetNextItemWidth(110);
        ImGui::InputInt("Training steps", &study_nerf_steps);
        study_nerf_steps = std::clamp(study_nerf_steps, 100, 3000);
        ImGui::SetNextItemWidth(220);
        ImGui::Combo("Training signal", &study_nerf_signal, "RGB only\0RGB + training depth\0");
        if (study_nerf_signal) ImGui::TextWrapped("Fit measured training depth and ignore background hidden behind nearer observations. Evaluation depth stays outside fitting.");
        if (!StudyNerfInstalled()) {
          if (ImGui::Button("Download training runtime")) StartDownload("nerf-pytorch-cpu");
        } else if (ImGui::Button("Train NeRF on CPU")) {
          error.clear(); saved.clear();
          running = std::async(std::launch::async, TrainStudyNerf, study_result->report, study_nerf_steps, study_nerf_signal != 0);
        }
        ImGui::TreePop();
      }
      if (ImGui::TreeNode("Gaussian Splatting")) {
        ImGui::TextWrapped("Fit a compact Gaussian model to the training captures and render the held-out views.");
        ImGui::SetNextItemWidth(130);
        ImGui::InputInt("Training steps##gaussian", &study_gaussian_steps, 25, 100);
        study_gaussian_steps = std::clamp(study_gaussian_steps, 10, 1000);
        if (!StudyNerfInstalled()) {
          if (ImGui::Button("Download CPU model environment")) StartDownload("nerf-pytorch-cpu");
        } else if (ImGui::Button("Train small Gaussian model")) {
          error.clear(); saved.clear();
          running = std::async(std::launch::async, TrainStudyGaussianCpu, study_result->report, study_gaussian_steps);
        }
        ImGui::Separator();
        ImGui::TextDisabled("Original 3DGS in a separate CUDA environment");
        if (ImGui::Button("Prepare original held-out cameras")) {
          error.clear(); saved.clear();
          running = std::async(std::launch::async, PrepareStudy3dgsHoldout, study_result->report);
        }
        ImGui::TreePop();
      }
    }
    ImGui::EndDisabled();
  }
}

void DrawStudyProgressRow(const Json& progress)
{
  const auto& style = ImGui::GetStyle();
  const float available = ImGui::GetContentRegionAvail().x;
  const float button_width = ImGui::CalcTextSize("Cancel study").x + 2 * style.FramePadding.x;
  const float bar_width = std::min(120.f, std::max(40.f, available * .18f));
  const float message_width = std::max(1.f, available - button_width - bar_width - 2 * style.ItemSpacing.x);
  const auto origin = ImGui::GetCursorScreenPos();
  const auto& message = progress.at("message").get_ref<const std::string&>();
  ImGui::Dummy({message_width, ImGui::GetFrameHeight()});
  if (ImGui::IsItemHovered() && ImGui::CalcTextSize(message.c_str()).x > message_width)
    ImGui::SetTooltip("%s", message.c_str());
  auto* draw = ImGui::GetWindowDrawList();
  draw->PushClipRect(origin, {origin.x + message_width, origin.y + ImGui::GetFrameHeight()}, true);
  draw->AddText({origin.x, origin.y + style.FramePadding.y}, ImGui::GetColorU32(ImGuiCol_Text), message.c_str());
  draw->PopClipRect();
  ImGui::SameLine();
  if (progress.contains("fraction") && !progress.at("fraction").is_null())
    ImGui::ProgressBar(progress.at("fraction").get<float>(), {bar_width, 0});
  else ImGui::Dummy({bar_width, ImGui::GetFrameHeight()});
  ImGui::SameLine();
  if (ImGui::Button("Cancel study", {button_width, 0})) CancelDatasetStudy();
}

void DrawStudyActions()
{
  const auto& study = study_result->report.at("dataset_study");
  const auto& operation = study.at("operation").get_ref<const std::string&>();
  const auto& metrics = study.at("metrics");
  const bool gaussian_model = IsGaussianCpuStudy(operation);
  const bool nerf_model = operation == "train_nerf" || operation == "render_nerf" || operation == "nerf_surface";
  ImGui::BeginDisabled(Busy());
  if ((gaussian_model || nerf_model) && metrics.contains("checkpoint_file")) {
    const bool runtime = StudyNerfInstalled();
    const bool has_grid = metrics.contains("grid_sha256") && metrics.contains("surface_resolution");
    if (ImGui::Button("Saved model...")) ImGui::OpenPopup("Saved model actions");
    if (ImGui::BeginPopup("Saved model actions")) {
      if (!runtime && ImGui::Selectable("Download CPU model runtime")) StartDownload("nerf-pytorch-cpu");
      if (metrics.contains("checkpoint_transforms_sha256")) {
        const auto& inputs = study.at("inputs");
        std::error_code status;
        const bool available = std::filesystem::is_regular_file(
          std::filesystem::u8path(inputs.at("export_manifest").get<std::string>()), status);
        ImGui::BeginDisabled(!runtime);
        const char* render_action = gaussian_model ? "Re-render saved Gaussian model" : "Re-render saved NeRF";
        if (ImGui::Selectable(available ? render_action : "Locate inputs and re-render...")) {
          error.clear(); saved.clear();
          const auto replay = gaussian_model ? RenderStudyGaussianCpu : RenderStudyNerf;
          if (available) running = std::async(std::launch::async, replay, study_result->report, std::filesystem::path{});
          else PickPath(Pick::ModelInputs);
        }
        if (available && ImGui::Selectable("Choose input export…")) PickPath(Pick::ModelInputs);
        ImGui::EndDisabled();
        if (nerf_model) ImGui::Separator();
      }
      if (nerf_model) {
        ImGui::TextUnformatted("Learned density surface");
        ImGui::SetNextItemWidth(110);
        ImGui::InputFloat("Density (1/m)", &study_density_m_inv, 10.f, 100.f, "%.1f");
        study_density_m_inv = std::clamp(study_density_m_inv, .01f, 100000.f);
        ImGui::SetNextItemWidth(110);
        ImGui::InputInt("Grid resolution", &study_surface_resolution, 16, 16);
        study_surface_resolution = std::clamp(study_surface_resolution, 16, 96);
        const bool reuse_grid = has_grid && metrics.at("surface_resolution").get<int>() == study_surface_resolution;
        if (reuse_grid) ImGui::TextDisabled("Reuse saved density samples. No model runtime needed.");
        ImGui::BeginDisabled(!runtime && !reuse_grid);
        if (ImGui::Selectable("Extract density surface")) {
          error.clear(); saved.clear();
          running = std::async(std::launch::async, ExtractStudyNerfSurface, study_result->report,
                               static_cast<double>(study_density_m_inv), study_surface_resolution);
        }
        ImGui::EndDisabled();
      }
      ImGui::EndPopup();
    }
    ImGui::SameLine();
  }
  if (operation == "analyze_perception") {
    if (ImGui::Button("Compare with benchmark...")) PickPath(Pick::BenchmarkReference);
    ImGui::SameLine();
  }
  if (operation == "prepare_3dgs_holdout") {
    if (ImGui::Button("Import numbered renders…")) PickPath(Pick::OriginalGsRenders);
    ImGui::SameLine();
  }
  if (operation == "nerf_surface") {
    const auto& metrics = study_result->report.at("dataset_study").at("metrics");
    const bool mesh = metrics.value("status", "") == "ready";
    if (mesh && metrics.contains("mesh_validation")) {
      std::error_code status;
      const auto manifest = std::filesystem::u8path(metrics.at("mesh_validation").at("export_manifest").get<std::string>());
      const bool available = std::filesystem::is_regular_file(manifest, status);
      if (ImGui::Button(available ? "Evaluate held-out depth" : "Locate evaluation inputs…")) {
        error.clear(); saved.clear();
        if (available) running = std::async(std::launch::async, EvaluateStudyNerfSurface, study_result->report, std::filesystem::path{});
        else PickPath(Pick::NerfSurfaceInputs);
      }
      ImGui::SameLine();
    }
  }
  const bool paired_surface = operation == "tsdf_holdout" || operation == "nerf_surface_holdout";
  if (paired_surface || operation == "train_nerf" || operation == "render_nerf" || operation == "render_baseline" ||
      operation == "evaluate_render" || operation == "evaluate_3dgs_holdout" || gaussian_model) {
    if (ImGui::Button(paired_surface ? "Compare surface depth…" : "Compare with saved render...")) ImGui::OpenPopup("Compare saved renders");
    if (ImGui::BeginPopup("Compare saved renders")) {
      static std::vector<DatasetRenderEntry> comparable;
      if (ImGui::IsWindowAppearing()) {
        try { comparable = ComparableStudyRenders(study_result->report); }
        catch (const std::exception& problem) { error = problem.what(); comparable.clear(); }
      }
      ImGui::TextDisabled("Current result is A");
      if (comparable.empty()) ImGui::TextDisabled("No recent candidates");
      std::optional<bool> group;
      for (const auto& entry : comparable) {
        if (!group || *group != entry.same_export) {
          if (group) ImGui::Separator();
          group = entry.same_export;
          ImGui::TextDisabled("%s", entry.same_export ? "Same export" : "Other fitting exports");
          if (!entry.same_export && ImGui::IsItemHovered()) ImGui::SetTooltip("Held-out inputs and camera calibration are verified when selected.");
        }
        if (ImGui::Selectable(entry.label.c_str())) {
          error.clear(); saved.clear();
          running = std::async(std::launch::async, CompareStudyRenders, study_result->report, entry.file);
        }
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", entry.file.u8string().c_str());
      }
      ImGui::Separator();
      if (ImGui::Selectable("Browse saved reports...")) PickPath(Pick::RenderReference);
      if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", paired_surface ?
        "Other exports can be compared when the held-out depth, masks and cameras match." :
        "Other exports can be compared when the held-out views and pixel grid match.");
      ImGui::EndPopup();
    }
    ImGui::SameLine();
  }
  if (ImGui::Button("Export results...")) PickPath(Pick::StudyExport);
  ImGui::EndDisabled();
}

const char* HeldOutFoldStatus(const Json& fold)
{
  const auto& status = fold.at("status");
  if (status == "measured") return "Measured";
  if (status == "fit_views_disagree") return "Fitting poses disagree";
  if (status == "fit_outside_limits") return "Correction exceeds fit limits";
  if (status == "icp_failed") return "ICP did not converge";
  return "Insufficient points";
}

void DrawHeldOutPoseValidation(const Json& validation, const Json& views)
{
  if (!ImGui::CollapsingHeader("Held-out depth check", ImGuiTreeNodeFlags_DefaultOpen)) return;
  const auto& folds = validation.at("folds");
  if (folds.empty()) {
    ImGui::TextDisabled("%s", validation.at("status") == "too_many_views" ?
      "Use up to 12 calibrated capture reports." : "Add three distinct captures with the same saved CAD and depth samples.");
  } else {
    const auto view_label = [&](const Json& fold) -> const std::string& {
      return views.at(fold.at("held_out_view").get<std::size_t>()).at("label").get_ref<const std::string&>();
    };
    const auto& selected = folds.at(held_out_fold);
    ImGui::SetNextItemWidth(std::min(360.f, ImGui::GetContentRegionAvail().x * .6f));
    if (ImGui::BeginCombo("Held-out capture", view_label(selected).c_str())) {
      for (std::size_t i = 0; i < folds.size(); ++i) {
        ImGui::PushID(static_cast<int>(i));
        if (ImGui::Selectable(view_label(folds.at(i)).c_str(), held_out_fold == static_cast<int>(i))) {
          held_out_fold = static_cast<int>(i);
          held_out_preview.reset();
        }
        ImGui::PopID();
      }
      ImGui::EndCombo();
    }
    const auto& fold = folds.at(held_out_fold);
    const auto initial = fold.find("initial");
    ImGui::TextDisabled("%zu fitting views · %s", fold.at("fit_views").size(), HeldOutFoldStatus(fold));
    if (initial != fold.end()) {
      const auto& before = initial->at("held_out");
      if (const auto refined = fold.find("refined"); refined != fold.end()) {
        const auto& after = refined->at("held_out");
        ImGui::Text("Held-out RMSE %.2f to %.2f mm   |   Inliers %.1f to %.1f%%",
          before.at("cad_sample_rmse_m").get<double>() * 1000, after.at("cad_sample_rmse_m").get<double>() * 1000,
          before.at("inlier_fraction").get<double>() * 100, after.at("inlier_fraction").get<double>() * 100);
        ImGui::TextDisabled("Pose correction %.2f mm / %.2f deg · Inlier tolerance %.2f mm",
          refined->at("position_change_m").get<double>() * 1000, refined->at("rotation_change_deg").get<double>(),
          validation.at("correspondence_m").get<double>() * 1000);
        if (refined->contains("bop_reference")) {
          const auto& before_pose = initial->at("bop_reference");
          const auto& after_pose = refined->at("bop_reference");
          ImGui::Text("BOP pose error %.2f to %.2f mm   |   %.2f to %.2f deg",
            before_pose.at("position_error_m").get<double>() * 1000, after_pose.at("position_error_m").get<double>() * 1000,
            before_pose.at("rotation_error_deg").get<double>(), after_pose.at("rotation_error_deg").get<double>());
        }
      } else {
        ImGui::Text("Initial held-out RMSE %.2f mm", before.at("cad_sample_rmse_m").get<double>() * 1000);
      }
      if (!held_out_preview) {
        try { held_out_preview = HeldOutPosePreview(validation, held_out_fold); }
        catch (const std::exception& problem) { held_out_preview = Result{}; error = problem.what(); }
        show_baseline_pose = false;
      }
      ImGui::PushID("Held-out overlay");
      DrawClouds(*held_out_preview, "Held-out depth", "CAD surface", "Refined pose", "Initial pose", true);
      ImGui::PopID();
    }
  }
  if (!validation.at("excluded").empty() && ImGui::TreeNode("Unavailable depth views")) {
    for (const auto& exclusion : validation.at("excluded")) {
      const auto index = exclusion.at("view").get<std::size_t>();
      ImGui::TextWrapped("%s — %s", views.at(index).at("label").get_ref<const std::string&>().c_str(),
                         exclusion.at("reason").get_ref<const std::string&>().c_str());
    }
    ImGui::TreePop();
  }
}

void DrawXyzPoseValidationExample()
{
  if (!ImGui::TreeNode("XYZ-IBD example")) return;
  std::error_code status;
  if (!std::filesystem::is_regular_file(IndustrialCache() / "xyzibd-multiview/SOURCE.json", status)) {
    if (ImGui::Button("Download calibrated captures")) StartDownload("xyzibd-multiview");
  } else if (!FoundationPoseInstalled()) {
    if (NvidiaFoundationPoseSelected()) {
      if (ImGui::Button("Use ONNX CPU")) SetFoundationPoseBackend("onnx-cpu");
    } else if (ImGui::Button("Install FoundationPose ONNX CPU")) StartDownload("foundationpose");
  } else {
    static int capture_index = 1;
    constexpr int captures[]{0, 12, 25, 37};
    ImGui::SetNextItemWidth(115);
    ImGui::Combo("Capture", &capture_index, "0\0" "12\0" "25\0" "37\0");
    if (ImGui::Button("Run XYZ-IBD pose check")) {
      error.clear();
      saved.clear();
      checking_consistency = std::async(std::launch::async, RunXyzPoseValidation, captures[capture_index],
                                        fusion_voxel_mm * .001, fusion_tolerance_mm * .001);
    }
  }
  ImGui::TreePop();
}

void DrawConsistencyPage()
{
  ImGui::BeginDisabled(Busy());
  if (!consistency_result) {
    ImGui::TextWrapped("Compare depth captures of the same stationary part in a shared coordinate frame.");
    DrawXyzPoseValidationExample();
    if (ImGui::Button("Add pose report…")) PickPath(Pick::PoseReport);
    if (!consistency_paths.empty()) {
      ImGui::SameLine();
      if (ImGui::Button("Clear reports")) {
        consistency_paths.clear();
        consistency_result.reset();
        error.clear();
        saved.clear();
      }
    }
    ImGui::SetNextItemWidth(95);
    bool changed = ImGui::InputDouble("Position limit (mm)", &consistency_position_mm, 0., 0., "%.2f");
    ImGui::SameLine();
    ImGui::SetNextItemWidth(95);
    changed |= ImGui::InputDouble("Rotation limit (deg)", &consistency_rotation_deg, 0., 0., "%.2f");
    ImGui::SetNextItemWidth(95);
    changed |= ImGui::InputDouble("Fusion voxel (mm)", &fusion_voxel_mm, 0., 0., "%.2f");
    ImGui::SameLine();
    ImGui::SetNextItemWidth(95);
    changed |= ImGui::InputDouble("CAD tolerance (mm)", &fusion_tolerance_mm, 0., 0., "%.2f");
    ImGui::Checkbox("Check held-out depth", &check_held_out_pose);
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Refine with the other views and score each omitted capture. Requires 3–12 distinct captures.");
    if (changed) {
      consistency_result.reset();
      error.clear();
      saved.clear();
    }
  }
  if (!consistency_result) {
    for (std::size_t i = 0; i < consistency_paths.size(); ++i) {
      ImGui::PushID(static_cast<int>(i));
      const bool remove = ImGui::SmallButton("Remove");
      ImGui::SameLine();
      ImGui::TextUnformatted(consistency_paths[i].filename().u8string().c_str());
      if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", consistency_paths[i].u8string().c_str());
      ImGui::PopID();
      if (remove) {
        consistency_paths.erase(consistency_paths.begin() + i);
        break;
      }
    }
    ImGui::BeginDisabled(consistency_paths.size() < 2);
    if (ImGui::Button("Compare and fuse")) {
      error.clear();
      saved.clear();
      checking_consistency = std::async(std::launch::async, PoseConsistencyResult, consistency_paths,
        consistency_position_mm * .001, consistency_rotation_deg, true, fusion_voxel_mm * .001,
        fusion_tolerance_mm * .001, check_held_out_pose);
    }
    ImGui::EndDisabled();
  } else {
    if (ImGui::Button("Edit reports / settings")) consistency_result.reset();
    else {
      ImGui::SameLine();
      if (ImGui::Button("Save report…")) PickPath(Pick::ConsistencyExport);
      ImGui::TextDisabled("Limits %.1f mm / %.1f deg · Voxel %.2f mm · CAD tolerance %.2f mm",
        consistency_position_mm, consistency_rotation_deg, fusion_voxel_mm, fusion_tolerance_mm);
    }
  }
  if (consistency_paths.size() >= 3 && !(consistency_result && consistency_result->report.contains("xyzibd_example"))) {
    if (ImGui::Button("Score virtual TCP…")) PickPath(Pick::GuidanceDataset);
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Select the source BOP dataset for these reports. Uses their shared object-to-TCP transform.");
  }
  ImGui::EndDisabled();
  if (checking_consistency.valid()) ImGui::TextUnformatted("Comparing poses and accumulating observed points…");
  if (consistency_result) {
    const auto& report = consistency_result->report;
    if (report.contains("held_out_pose_validation")) {
      if (const auto source = report.find("xyzibd_example"); source != report.end()) {
        ImGui::TextDisabled("XYZ-IBD · BOP world · Capture %d · Object instance 2", source->at("capture").get<int>());
      }
      DrawHeldOutPoseValidation(report.at("held_out_pose_validation"), report.at("pose_consistency").at("views"));
      if (!ImGui::CollapsingHeader("Multi-view fusion results")) return;
    }
    DrawPoseConsistency(report);
    DrawClouds(*consistency_result);
  }
}
}

void DrawWindow()
{
  Poll();
  if (PollGraspReview()) {
    reviewing_grasps = true;
    reviewing_consistency = reviewing_study = false;
    open_window = true;
    saved.clear();
    error.clear();
  }
  const auto progress = DatasetStudyProgress();
  if (progress) { reviewing_study = true; reviewing_consistency = false; }
  if (std::exchange(open_window, false)) ImGui::OpenPopup(kTitle);
  const auto display = ImGui::GetIO().DisplaySize;
  static ImVec2 last_dialog_viewport{};
  const bool viewport_changed = display.x != last_dialog_viewport.x || display.y != last_dialog_viewport.y;
  if (viewport_changed)
    ImGui::SetNextWindowPos({display.x * .5f, display.y * .5f}, ImGuiCond_Always, {.5f, .5f});
  const ImVec2 available{std::max(1.f, display.x - 32), std::max(1.f, display.y - 32)};
  ImGui::SetNextWindowSizeConstraints({0.f, 0.f}, available);
  ImGui::SetNextWindowSize({std::min(1000.f, available.x), std::min(820.f, available.y)},
                           viewport_changed ? ImGuiCond_Always : ImGuiCond_Appearing);
  ImGui::SetNextWindowBgAlpha(1.f);
  if (!ImGui::BeginPopupModal(kTitle, nullptr)) return;
  last_dialog_viewport = display;
  ImGui::BeginDisabled(Busy());
  const int page = reviewing_grasps ? 3 : reviewing_study ? 2 : reviewing_consistency ? 1 : 0;
  const char* tasks[]{"Calibration and pose", "Multi-view fusion", "Dataset lab", "Grasp review"};
  for (int i = 0; i < 4; ++i) {
    if (i) SameLineIfFits(tasks[i]);
    ImGui::PushStyleColor(ImGuiCol_Button, i == page ? ImGui::GetStyleColorVec4(ImGuiCol_HeaderActive) : ImVec4{});
    if (ImGui::Button(tasks[i]) && i != page) {
      reviewing_grasps = i == 3;
      reviewing_study = i == 2;
      reviewing_consistency = i == 1;
      error.clear();
      saved.clear();
    }
    ImGui::PopStyleColor();
  }
  ImGui::EndDisabled();
  ImGui::Separator();
  ImGui::BeginChild("Industrial workspace", {0, -ImGui::GetFrameHeightWithSpacing() * (progress ? 3 : 2)}, false);
  if (reviewing_grasps) {
    const auto cache = IndustrialCache();
    if (download_status.active) DrawDownloadStatus();
    else if (DrawGraspReview(cache.empty() ? cache : cache.parent_path().parent_path() / "grasp-review"))
      StartDownload("xyzibd-multiview");
  } else {
    if (!reviewing_consistency) DrawSources();
    if (reviewing_study) DrawDatasetLab();
    else if (reviewing_consistency) DrawConsistencyPage();
    else DrawPoseJobs();
  }
  ImGui::EndChild();
  ImGui::Separator();
  if (progress) DrawStudyProgressRow(*progress);
  if (!error.empty()) {
    const auto line = error.substr(0, std::min<std::size_t>(error.find('\n'), 105));
    ImGui::TextColored({1.f, .65f, .42f, 1.f}, "%s%s", line.c_str(), line.size() < error.size() ? "…" : "");
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", error.c_str());
  } else if (!saved.empty()) {
    const auto line = saved.substr(0, 105);
    ImGui::TextDisabled("%s%s", line.c_str(), line.size() < saved.size() ? "…" : "");
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", saved.c_str());
  }
  ImGui::BeginDisabled(Busy());
  if (ImGui::Button("Close")) ImGui::CloseCurrentPopup();
  ImGui::EndDisabled();
  if (reviewing_study && study_result && !opening_job) {
    ImGui::SameLine();
    DrawStudyActions();
  }
  ImGui::EndPopup();
}
}
