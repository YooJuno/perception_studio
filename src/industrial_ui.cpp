#include "industrial_mask_preview.hpp"
#include "industrial_consistency.hpp"
#include "dataset_download.hpp"

#include <imgui.h>
#include <lidar_viewer/file_dialog.hpp>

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
enum class Pick {Job, Dataset, Export, Predictions, Guidance, PoseReport, ConsistencyExport};
constexpr const char* kTitle = "3D Machine Vision";
constexpr const char* kPublishedPoses[]{"3PTv2", "CIPE-6D++", "FoundationPose-SRTP", "WAPR-v2.1"};
constexpr ImU32 kScan = IM_COL32(90, 215, 241, 180);
constexpr ImU32 kCad = IM_COL32(255, 181, 93, 190);
struct Example { const char* title; const char* path; bool calibration; };
constexpr Example kExamples[] = {
  {"ITODD", "itodd", false}, {"XYZ-IBD", "xyzibd", false}, {"YCB-Video", "ycbv", false},
  {"T-LESS", "tless", false}, {"LM-O", "lmo", false}, {"IPD", "ipd", false},
  {"ITODD-MV", "itoddmv", false},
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
std::future<Json> checking_consistency;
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
std::optional<Json> consistency_result;
std::vector<std::filesystem::path> consistency_paths;
double consistency_position_mm = 1000 * kDefaultViewPositionM;
double consistency_rotation_deg = kDefaultViewRotationDeg;
bool reviewing_consistency{};
std::vector<Instance> instances;
std::filesystem::path opened, pose_file;
int pose_rank = 1;
std::string error, saved;
bool open_window{}, fit_first_frame{};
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
  ResetPreview();
  instance_index = 0;
  candidate_index = 0;
  segmented.reset();
  mask_preview_dirty = true;
  instances.clear();
  try {
    const auto& view = dataset->views.at(view_index);
    instances = BopInstances(view, view.images.at(image_index));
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
  return picker.Active() || loading_dataset.valid() || running.valid() || segmenting.valid() ||
         checking_consistency.valid() || download_status.active;
}

void OpenConsistencyResult(Json report)
{
  const auto& comparison = report.at("pose_consistency");
  consistency_paths.clear();
  for (const auto& view : comparison.at("views")) {
    consistency_paths.push_back(std::filesystem::u8path(view.at("path").get<std::string>()));
  }
  consistency_position_mm = comparison.at("max_position_difference_m").get<double>() * 1000;
  consistency_rotation_deg = comparison.at("max_rotation_difference_deg").get<double>();
  consistency_result = std::move(report);
  reviewing_consistency = true;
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
        } else if (selection == Pick::Guidance) {
          error.clear();
          saved.clear();
          applying_guidance = true;
          running = std::async(std::launch::async, ApplyFoundationPoseGuidance, *result, picked->path);
        } else if (selection == Pick::PoseReport) {
          if (std::find(consistency_paths.begin(), consistency_paths.end(), picked->path) == consistency_paths.end()) {
            consistency_paths.push_back(picked->path);
            consistency_result.reset();
            error.clear();
            saved.clear();
          }
        } else {
          const bool consistency = selection == Pick::ConsistencyExport;
          const std::string base = consistency ? "pose-consistency" : "industrial-report";
          auto file = picked->path / (base + ".json");
          for (unsigned copy = 1; std::filesystem::exists(file); ++copy) {
            file = picked->path / (base + "-" + std::to_string(copy) + ".json");
          }
          SaveReport(file, consistency ? *consistency_result : result->report);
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
      applying_guidance = false;
      if (completed.report.contains("pose_consistency")) {
        OpenConsistencyResult(std::move(completed.report));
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
    applying_guidance = false;
    error = problem.what();
  }
}

void PickPath(Pick type)
{
  selection = type;
  try {
    if (type == Pick::Export || type == Pick::ConsistencyExport || type == Pick::Dataset) picker.OpenDirectory(InitialFolder());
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
  const std::uint64_t limit = key == "sam2.1-meta-tiny" ? 250'000'000 : key == "foundationpose" ? 200'000'000 :
      (key == "efficient-sam" || key == "sam2.1-tiny" ? 95'000'000 : 1'900'000'000);
    awaiting_download = downloader->Start(id, cache, limit);
    download_status = downloader->Get();
    if (!awaiting_download) error = download_status.error;
  } catch (const std::exception& problem) {
    error = problem.what();
  }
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
    if (FoundationPoseInstalled()) {
      if (ImGui::Button("Compare FoundationPose")) StartFit(true);
    } else {
      if (ImGui::Button("Install FoundationPose")) StartDownload("foundationpose");
      if (ImGui::IsItemHovered()) ImGui::SetTooltip("Research weights · 132 MB + Python runtime");
    }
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
      if (FoundationPoseInstalled()) {
        if (ImGui::Button("Compare poses")) StartCandidateFit(true);
      } else if (ImGui::Button("Install FoundationPose")) {
        StartDownload("foundationpose");
      }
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
  if (instances.empty() || !dataset->views.at(view_index).sensor.empty()) return;
  if (ImGui::Button("Open pose CSV…")) PickPath(Pick::Predictions);
  if (dataset->root.filename() == "ycbv") {
    ImGui::SameLine();
    const auto directory = IndustrialCache() / "bop-ycbv-poses";
    if (std::filesystem::is_directory(directory)) {
      ImGui::SetNextItemWidth(195);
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
      ImGui::SameLine();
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
    DrawPredictionOptions();
  }
  ImGui::EndDisabled();
}

void DrawClouds()
{
  if (result->observed.empty()) return;
  if (!result->baseline_model.empty() && !result->aligned_model.empty()) {
    if (ImGui::RadioButton("FoundationPose", !show_baseline_pose)) show_baseline_pose = false;
    ImGui::SameLine();
    if (ImGui::RadioButton("PCL CAD fit", show_baseline_pose)) show_baseline_pose = true;
  } else if (!result->baseline_model.empty()) {
    ImGui::TextUnformatted("PCL CAD fit");
  } else if (result->report.contains("pose_comparison")) {
    ImGui::TextUnformatted("FoundationPose");
  }
  const auto& cad = show_baseline_pose || result->aligned_model.empty() ? result->baseline_model : result->aligned_model;
  const auto& report = result->report;
  std::optional<Pose> tcp;
  const bool unconfirmed_tcp = report.contains("T_base_tcp_candidate");
  const auto* tcp_key = unconfirmed_tcp ? "T_base_tcp_candidate" : "T_base_tcp_goal";
  if (!show_baseline_pose && report.contains(tcp_key)) {
    const auto base_camera = ReadPose(report.at("T_base_camera_at_capture"), "T_base_camera_at_capture");
    tcp = base_camera.inverse() * ReadPose(report.at(tcp_key), tcp_key);
  }
  ImGui::PushStyleColor(ImGuiCol_Text, kScan);
  ImGui::Checkbox("Measured", &show_scan);
  ImGui::PopStyleColor();
  ImGui::SameLine();
  ImGui::PushStyleColor(ImGuiCol_Text, kCad);
  ImGui::Checkbox("Aligned CAD", &show_cad);
  ImGui::PopStyleColor();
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
  const float width = ImGui::GetContentRegionAvail().x, height = std::clamp(width * .42f, 250.f, 455.f);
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
  auto min = project(result->observed.front()), max = min;
  const auto include = [&](const Vec3& point) {
    const auto p = project(point);
    min.x = std::min(min.x, p.x); min.y = std::min(min.y, p.y);
    max.x = std::max(max.x, p.x); max.y = std::max(max.y, p.y);
  };
  if (show_scan || !show_cad) std::for_each(result->observed.begin(), result->observed.end(), include);
  if (show_cad) {
    std::for_each(result->aligned_model.begin(), result->aligned_model.end(), include);
    std::for_each(result->baseline_model.begin(), result->baseline_model.end(), include);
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
  if (show_scan) plot(result->observed, kScan);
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
    const auto* title = unconfirmed_tcp ? "TCP candidate" : "TCP";
    const auto text_size = ImGui::CalcTextSize(title);
    draw->AddRectFilled({label.x - 4, label.y - 2}, {label.x + text_size.x + 4, label.y + text_size.y + 2},
                        IM_COL32(13, 22, 31, 240), 3);
    draw->AddText(label, IM_COL32_WHITE, title);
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
  row("FoundationPose (CPU)", report);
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
    if (calibration.value("method", "") == "provided") {
      ImGui::TextUnformatted(calibration.at("accepted").get<bool>() ? "Hand-eye · Provided transform" :
                                                                    "Hand-eye · Rejected transform");
    } else {
      ImGui::Text("Hand-eye   %s   |   %d poses   |   %.2f mm / %.2f° RMS",
                  calibration.at("accepted").get<bool>() ? "Accepted" : "Outside limits",
                  fit.at("samples").get<int>(), fit.at("translation_rmse_m").get<double>() * 1000,
                  fit.at("rotation_rmse_deg").get<double>());
    }
    const auto& held_out = calibration.at("held_out");
    if (held_out.at("samples").get<int>() > 0) {
      ImGui::Text("Held-out   %d poses   |   %.2f mm / %.2f° RMS", held_out.at("samples").get<int>(),
                  held_out.at("translation_rmse_m").get<double>() * 1000, held_out.at("rotation_rmse_deg").get<double>());
    }
    DrawMatrix(calibration, "T_tool_camera");
    DrawMatrix(calibration, "T_base_camera");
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
    DrawMatrix(object, "T_camera_object");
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
    DrawMatrix(report, "T_base_camera_at_capture");
    DrawMatrix(report, "T_base_object");
    DrawMatrix(report, "T_base_tcp_goal");
    DrawMatrix(report, "T_base_tcp_candidate");
    DrawClouds();
  }
}
}

void OpenJob(const std::filesystem::path& file)
{
  reviewing_consistency = false;
  opened = file;
  dataset.reset();
  segmented.reset();
  ResetPreview();
  open_window = true;
  running = std::async(std::launch::async, RunJob, file);
}

void OpenDataset(const std::filesystem::path& folder, bool fit_first)
{
  reviewing_consistency = false;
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

void DrawMenu(bool busy)
{
  if (ImGui::MenuItem("3D Machine Vision…", nullptr, false, !busy)) open_window = true;
}

namespace {
void DrawPoseJobs()
{
  ImGui::BeginDisabled(Busy());
  if (ImGui::Button("Open calibration / pose job…")) PickPath(Pick::Job);
  ImGui::SameLine();
  if (ImGui::Button("Open BOP dataset…")) PickPath(Pick::Dataset);
  const auto examples = IndustrialCache();
  if (!examples.empty()) {
    ImGui::SameLine();
    ImGui::SetNextItemWidth(155);
    if (ImGui::BeginCombo("##IndustrialExamples", "Local examples")) {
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
      ImGui::EndCombo();
    }
    ImGui::SameLine();
    if (ImGui::Button("Download examples")) ImGui::OpenPopup("Industrial downloads");
    if (ImGui::BeginPopup("Industrial downloads")) {
      for (const auto& item : kExamples) {
        if (!item.calibration && ImGui::MenuItem(item.title)) StartDownload(item.path);
      }
      ImGui::Separator();
      if (ImGui::MenuItem("USDA robot calibration")) StartDownload("usda-handeye");
      if (ImGui::MenuItem("EfficientSAM-Ti   ·   41 MB")) StartDownload("efficient-sam");
      const char* meta = MaskModelInstalled(MaskMethod::MetaSam21) ? "Verify SAM 2.1 Tiny (Meta PyTorch)" :
                                                                  "SAM 2.1 Tiny (Meta PyTorch)";
      if (ImGui::MenuItem(meta)) StartDownload("sam2.1-meta-tiny");
      if (ImGui::IsItemHovered()) ImGui::SetTooltip("Meta source and checkpoint · 212 MB + Python runtime");
      if (ImGui::MenuItem("SAM 2.1 Tiny (ONNX)   ·   62 MB")) StartDownload("sam2.1-tiny");
      if (ImGui::MenuItem(FoundationPoseInstalled() ? "Verify FoundationPose" : "FoundationPose   ·   132 MB + runtime")) {
        StartDownload("foundationpose");
      }
      ImGui::EndPopup();
    }
  }
  ImGui::EndDisabled();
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
  if (dataset) DrawDataset();
  if (loading_dataset.valid()) ImGui::TextUnformatted("Indexing dataset…");
  if (segmenting.valid()) ImGui::TextUnformatted(point_mask_mode ? "Preparing point masks…" : "Segmenting depth frame…");
  if (running.valid()) {
    ImGui::TextUnformatted(applying_guidance ? "Calculating robot coordinates…" :
                           comparing_foundationpose ? "Comparing PCL CAD fit and FoundationPose…" :
                                                       "Aligning CAD or processing job…");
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

void DrawConsistencyPage()
{
  ImGui::TextWrapped("Use saved FoundationPose reports of one stationary part in the same robot base.");
  ImGui::BeginDisabled(Busy());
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
  if (changed) {
    consistency_result.reset();
    error.clear();
    saved.clear();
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
    if (ImGui::Button("Compare poses")) {
      error.clear();
      saved.clear();
      checking_consistency = std::async(std::launch::async, CheckPoseConsistency, consistency_paths,
                                       consistency_position_mm * .001, consistency_rotation_deg);
    }
    ImGui::EndDisabled();
  } else {
    if (ImGui::Button("Edit reports")) consistency_result.reset();
    else {
      ImGui::SameLine();
      if (ImGui::Button("Save report…")) PickPath(Pick::ConsistencyExport);
    }
  }
  ImGui::EndDisabled();
  if (checking_consistency.valid()) ImGui::TextUnformatted("Comparing robot-base poses…");
  if (consistency_result) DrawPoseConsistency(*consistency_result);
}
}

void DrawWindow()
{
  Poll();
  if (std::exchange(open_window, false)) ImGui::OpenPopup(kTitle);
  const auto display = ImGui::GetIO().DisplaySize;
  ImGui::SetNextWindowSize({std::min(850.f, display.x - 32), std::min(758.f, display.y - 32)}, ImGuiCond_Appearing);
  ImGui::SetNextWindowBgAlpha(1.f);
  if (!ImGui::BeginPopupModal(kTitle, nullptr)) return;
  ImGui::BeginDisabled(Busy());
  if (ImGui::RadioButton("Calibration and pose", !reviewing_consistency)) {
    reviewing_consistency = false;
    error.clear();
    saved.clear();
  }
  ImGui::SameLine();
  if (ImGui::RadioButton("View consistency", reviewing_consistency)) {
    reviewing_consistency = true;
    error.clear();
    saved.clear();
  }
  ImGui::EndDisabled();
  ImGui::Separator();
  if (reviewing_consistency) DrawConsistencyPage();
  else DrawPoseJobs();
  if (!error.empty()) ImGui::TextWrapped("%s", error.c_str());
  if (!saved.empty()) ImGui::TextWrapped("%s", saved.c_str());
  ImGui::BeginDisabled(Busy());
  if (ImGui::Button("Close")) ImGui::CloseCurrentPopup();
  ImGui::EndDisabled();
  ImGui::EndPopup();
}
}
