#include "industrial_segmentation.hpp"

#include <opencv2/imgcodecs.hpp>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <tuple>

namespace perception::industrial {
namespace {
constexpr double kDegrees = 57.29577951308232;

std::string Padded(int number)
{
  std::ostringstream value;
  value << std::setw(6) << std::setfill('0') << number;
  return value.str();
}

std::filesystem::path Metadata(const DatasetView& view, const char* name)
{
  return view.scene / (std::string(name) + view.sensor + ".json");
}

std::filesystem::path DepthFile(const DatasetView& view, int image)
{
  const auto folder = view.scene / ("depth" + view.sensor);
  for (const auto* extension : {".png", ".tif", ".tiff"}) {
    const auto path = folder / (Padded(image) + extension);
    if (std::filesystem::is_regular_file(path)) return path;
  }
  throw std::runtime_error("Depth image is missing");
}

std::filesystem::path MaskFile(const DatasetView& view, int image, int index)
{
  return view.scene / ("mask_visib" + view.sensor) / (Padded(image) + "_" + Padded(index) + ".png");
}

std::filesystem::path Models(const std::filesystem::path& root)
{
  for (const auto* folder : {"models", "models_cad", "models_eval"}) {
    if (std::filesystem::is_directory(root / folder)) return root / folder;
  }
  throw std::runtime_error("Open the BOP dataset folder that contains its CAD models");
}

std::optional<int> ImageId(const std::string& file)
{
  int number{};
  const auto parsed = std::from_chars(file.data(), file.data() + file.size(), number);
  if (parsed.ec != std::errc{} || parsed.ptr != file.data() + file.size() || number < 0) return std::nullopt;
  return number;
}

std::vector<int> AvailableImages(const DatasetView& view)
{
  const auto depth = view.scene / ("depth" + view.sensor);
  const auto masks = view.scene / ("mask_visib" + view.sensor);
  if (!std::filesystem::is_directory(depth)) return {};
  const bool annotated = std::filesystem::is_directory(masks) &&
                         std::filesystem::is_regular_file(Metadata(view, "scene_gt"));
  const auto cameras = annotated ? Json{} : ReadJson(Metadata(view, "scene_camera"));
  std::vector<int> masked;
  if (annotated) {
    for (const auto& file : std::filesystem::directory_iterator(masks)) {
      const auto name = file.path().stem().u8string();
      const auto delimiter = name.find('_');
      if (delimiter == std::string::npos) continue;
      if (const auto id = ImageId(name.substr(0, delimiter))) masked.push_back(*id);
    }
    std::sort(masked.begin(), masked.end());
  }
  std::vector<int> available;
  for (const auto& file : std::filesystem::directory_iterator(depth)) {
    const auto extension = file.path().extension().u8string();
    if (extension != ".png" && extension != ".tif" && extension != ".tiff") continue;
    const auto id = ImageId(file.path().stem().u8string());
    if (!id) continue;
    if (annotated ? std::binary_search(masked.begin(), masked.end(), *id) : cameras.contains(std::to_string(*id))) {
      available.push_back(*id);
    }
  }
  std::sort(available.begin(), available.end());
  available.erase(std::unique(available.begin(), available.end()), available.end());
  return available;
}

Pose BopPose(const Json& rotation, const Json& position)
{
  Eigen::Matrix3d basis;
  Eigen::Vector3d position_mm;
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      basis(i, j) = rotation.size() == 3 ? rotation.at(i).at(j).get<double>() :
                                           rotation.at(3 * i + j).get<double>();
    }
    position_mm[i] = position.at(i).get<double>();
  }
  return BopInputPose(basis, position_mm);
}

Pose BopPose(const Json& gt)
{
  return BopPose(gt.at("cam_R_m2c"), gt.at("cam_t_m2c"));
}

struct ContinuousSymmetry {
  Eigen::Vector3d axis, offset;
};

struct BopSymmetries {
  std::vector<Pose> discrete{Pose::Identity()};
  std::vector<ContinuousSymmetry> continuous;
};

BopSymmetries ReadBopSymmetries(const Json& info)
{
  BopSymmetries symmetries;
  for (const auto& symmetry : info.value("symmetries_discrete", Json::array())) {
    Json rows = Json::array();
    for (int row = 0; row < 3; ++row) {
      rows.push_back({symmetry.at(row * 4), symmetry.at(row * 4 + 1), symmetry.at(row * 4 + 2),
                      symmetry.at(row * 4 + 3).get<double>() * .001});
    }
    rows.push_back({0, 0, 0, 1});
    symmetries.discrete.push_back(ReadPose(rows, "BOP discrete symmetry"));
  }
  for (const auto& spin : info.value("symmetries_continuous", Json::array())) {
    const auto vector = [&](const char* key) {
      const auto& entries = spin.at(key);
      return Eigen::Vector3d(entries.at(0), entries.at(1), entries.at(2));
    };
    const auto axis = vector("axis");
    const Eigen::Vector3d offset = vector("offset") * .001;
    if (!axis.allFinite() || !offset.allFinite() || axis.norm() < 1e-9)
      throw std::runtime_error("Invalid BOP continuous symmetry axis or offset");
    symmetries.continuous.push_back({axis.normalized(), offset});
  }
  return symmetries;
}

Pose RotateAround(const ContinuousSymmetry& spin, double radians)
{
  Pose continuous = Pose::Identity();
  continuous.linear() = Eigen::AngleAxisd(radians, spin.axis).toRotationMatrix();
  continuous.translation() = spin.offset - continuous.linear() * spin.offset;
  return continuous;
}

Pose ClosestSymmetry(const Json& info, const Pose& error)
{
  const auto symmetries = ReadBopSymmetries(info);
  Pose best = error;
  auto angle = [](const Pose& pose) { return Eigen::AngleAxisd(pose.linear()).angle(); };
  for (const auto& symmetry : symmetries.discrete) {
    Pose candidate = symmetry.inverse() * error;
    if (angle(candidate) < angle(best)) best = candidate;
    for (const auto& spin : symmetries.continuous) {
      const auto& axis = spin.axis;
      const Eigen::Matrix3d rotation = (error * symmetry.inverse()).linear();
      Eigen::Matrix3d cross;
      cross << 0, -axis.z(), axis.y(), axis.z(), 0, -axis.x(), -axis.y(), axis.x(), 0;
      const auto radians = std::atan2(-(cross * rotation).trace(),
                                      rotation.trace() - axis.dot(rotation * axis));
      candidate = (RotateAround(spin, radians) * symmetry).inverse() * error;
      if (angle(candidate) < angle(best)) best = candidate;
    }
  }
  return best;
}

}

TcpSymmetryRange BopTcpSymmetryRange(const Json& info, const Pose& object_tcp)
{
  const auto symmetries = ReadBopSymmetries(info);
  const Eigen::Vector3d original = object_tcp.translation();
  TcpSymmetryRange result{0., 0., object_tcp};
  const auto check = [&](const Pose& alternative) {
    const double distance = (alternative.translation() - original).norm();
    const double angle = PoseRotationDifferenceDegrees(object_tcp, alternative);
    if (distance > result.max_translation_m ||
        (distance == result.max_translation_m && angle > PoseRotationDifferenceDegrees(object_tcp, result.alternate))) {
      result.alternate = alternative;
      result.max_translation_m = distance;
    }
    result.max_rotation_deg = std::max(result.max_rotation_deg, angle);
  };
  for (const auto& discrete : symmetries.discrete) {
    const Pose tcp = discrete * object_tcp;
    check(tcp);
    for (const auto& spin : symmetries.continuous) {
      // The furthest point on the rotation circle faces away from the projected nominal TCP.
      const Eigen::Vector3d from_axis = tcp.translation() - spin.offset;
      const Eigen::Vector3d radius = from_axis - spin.axis * spin.axis.dot(from_axis);
      const Eigen::Vector3d nominal = original - spin.offset;
      const Eigen::Vector3d away = -(nominal - spin.axis * spin.axis.dot(nominal));
      const double angle = radius.norm() * away.norm() > 1e-18 ?
        std::atan2(spin.axis.dot(radius.cross(away)), radius.dot(away)) : std::acos(-1.);
      check(RotateAround(spin, angle) * tcp);
    }
  }
  if (!symmetries.continuous.empty()) result.max_rotation_deg = 180.;
  return result;
}

Dataset OpenBop(const std::filesystem::path& root)
{
  Dataset dataset{std::filesystem::absolute(root).lexically_normal(), {}};
  Models(dataset.root);
  for (const auto& split : std::filesystem::directory_iterator(dataset.root)) {
    if (!split.is_directory()) continue;
    for (const auto& scene : std::filesystem::directory_iterator(split.path())) {
      if (!scene.is_directory()) continue;
      for (const auto& file : std::filesystem::directory_iterator(scene.path())) {
        const auto name = file.path().stem().u8string();
        constexpr std::string_view prefix = "scene_camera";
        if (file.path().extension().u8string() != ".json" || name.compare(0, prefix.size(), prefix) != 0) continue;
        if (name.size() > prefix.size() && name[prefix.size()] != '_') continue;
        DatasetView view{scene.path(), name.substr(prefix.size()), {}};
        view.images = AvailableImages(view);
        if (!view.images.empty()) dataset.views.push_back(std::move(view));
      }
    }
  }
  std::sort(dataset.views.begin(), dataset.views.end(), [](const auto& a, const auto& b) {
    return std::tie(a.scene, a.sensor) < std::tie(b.scene, b.sensor);
  });
  if (dataset.views.empty()) throw std::runtime_error("No calibrated depth frames found");
  return dataset;
}

std::vector<Instance> BopInstances(const DatasetView& view, int image)
{
  const auto key = std::to_string(image);
  const auto truth = Metadata(view, "scene_gt");
  if (!std::filesystem::is_regular_file(truth)) return {};
  const auto source = ReadJson(truth).value(key, Json::array());
  const auto visibility = Metadata(view, "scene_gt_info");
  const auto info = std::filesystem::is_regular_file(visibility) ? ReadJson(visibility).value(key, Json::array()) : Json::array();
  std::vector<Instance> instances;
  for (std::size_t i = 0; i < source.size(); ++i) {
    if (!std::filesystem::is_regular_file(MaskFile(view, image, static_cast<int>(i)))) continue;
    const double fraction = i < info.size() ? info[i].value("visib_fract", -1.) : -1.;
    if (fraction == 0) continue;
    instances.push_back({static_cast<int>(i), source[i].at("obj_id").get<int>(), fraction});
  }
  std::stable_sort(instances.begin(), instances.end(), [](const auto& a, const auto& b) {
    return a.visibility > b.visibility;
  });
  return instances;
}

namespace {
Json FrameConfig(const DatasetView& view, int image)
{
  if (!std::binary_search(view.images.begin(), view.images.end(), image)) {
    throw std::runtime_error("Select an available depth frame in this view");
  }
  const auto camera = ReadJson(Metadata(view, "scene_camera")).at(std::to_string(image));
  const auto& k = camera.at("cam_K");
  return {{"depth", DepthFile(view, image).u8string()},
          {"depth_scale_m", camera.at("depth_scale").get<double>() * .001},
          {"camera_matrix", {{k.at(0), k.at(1), k.at(2)}, {k.at(3), k.at(4), k.at(5)},
                             {k.at(6), k.at(7), k.at(8)}}}};
}

std::filesystem::path FrameColorFile(const DatasetView& view, int image)
{
  for (const auto* stream : {"rgb", "gray"}) {
    const auto folder = view.scene / (stream + view.sensor);
    for (const auto* extension : {".png", ".jpg", ".jpeg", ".tif", ".tiff"}) {
      const auto file = folder / (Padded(image) + extension);
      if (std::filesystem::is_regular_file(file)) return file;
    }
  }
  return {};
}

Json ModelConfig(const Dataset& dataset, int model, Json& config)
{
  const auto models = Models(dataset.root);
  const auto mesh = models / ("obj_" + Padded(model) + ".ply");
  if (!std::filesystem::is_regular_file(mesh)) throw std::runtime_error("The selected CAD mesh is missing");
  config["model"] = mesh.u8string();
  config["model_scale_m"] = .001;
  if (!std::filesystem::is_regular_file(models / "models_info.json")) return Json::object();
  const auto info = ReadJson(models / "models_info.json").value(std::to_string(model), Json::object());
  if (info.contains("diameter")) {
    const double voxel = std::clamp(info.at("diameter").get<double>() * .00002, .001, .008);
    config["voxel_m"] = voxel;
    config["correspondence_m"] = voxel * 1.5;
  }
  return info;
}

Json DatasetInfo(const Dataset& dataset, std::size_t index, int image, int model, const char* source)
{
  const auto& view = dataset.views.at(index);
  return {{"name", dataset.root.filename().u8string()}, {"scene", view.scene.filename().u8string()},
          {"sensor", view.sensor.empty() ? "default" : view.sensor.substr(1)},
          {"image", image}, {"object_id", model}, {"mask_source", source}};
}

void RecordCadSymmetry(Json& report, const Json& model_info)
{
  auto discrete = model_info.value("symmetries_discrete", Json::array());
  auto continuous = model_info.value("symmetries_continuous", Json::array());
  if (!discrete.empty() || !continuous.empty()) {
    report["cad_symmetry"] = {{"symmetries_discrete", std::move(discrete)}, {"symmetries_continuous", std::move(continuous)}};
  }
}

void AddReference(ObjectFit& fit, const Json& truth, const Json& model_info)
{
  auto& report = fit.result.report;
  if (!report.at("object").contains("T_camera_object")) return;
  const Pose reference = BopPose(truth);
  const Pose error = reference.inverse() * fit.camera_from_object;
  const bool symmetric = model_info.contains("symmetries_discrete") || model_info.contains("symmetries_continuous");
  report["reference"] = {{"T_camera_object", WritePose(reference)}, {"translation_error_m", error.translation().norm()},
                         {"rotation_error_deg", Eigen::AngleAxisd(error.linear()).angle() * kDegrees},
                         {"object_has_symmetry", symmetric}};
  if (symmetric) {
    RecordCadSymmetry(report, model_info);
    const auto residual = ClosestSymmetry(model_info, error);
    report["reference"]["symmetry_translation_error_m"] = residual.translation().norm();
    report["reference"]["symmetry_rotation_error_deg"] = Eigen::AngleAxisd(residual.linear()).angle() * kDegrees;
  }
}

void AddDatasetInfo(Result& result, Json info)
{
  result.report["schema_version"] = 1;
  result.report["units"] = "meters";
  result.report["dataset"] = std::move(info);
}
}

std::vector<int> BopModels(const Dataset& dataset)
{
  std::vector<int> ids;
  for (const auto& file : std::filesystem::directory_iterator(Models(dataset.root))) {
    const auto stem = file.path().stem().u8string();
    if (!file.is_regular_file() || file.path().extension() != ".ply" || stem.compare(0, 4, "obj_") != 0) continue;
    if (const auto id = ImageId(stem.substr(4))) ids.push_back(*id);
  }
  std::sort(ids.begin(), ids.end());
  return ids;
}

namespace {
SegmentedFrame ReadMaskFrame(const Dataset& dataset, std::size_t index, int image)
{
  const auto& view = dataset.views.at(index);
  auto depth = ReadDepth(FrameConfig(view, image), dataset.root);
  const auto color_file = FrameColorFile(view, image);
  auto color = color_file.empty() ? cv::Mat{} : ReadImage(color_file, cv::IMREAD_COLOR);
  return {std::move(depth), std::move(color), {}, Json::object()};
}
}

SegmentedFrame SegmentBop(const Dataset& dataset, std::size_t index, int image, MaskMethod method)
{
  const auto start = std::chrono::steady_clock::now();
  auto input = ReadMaskFrame(dataset, index, image);
  if (!input.color.empty() && input.color.size() != input.depth.metres.size()) {
    if (method != MaskMethod::Depth) throw std::runtime_error("This image is not registered with depth");
    input.color.release();
  }
  auto frame = SegmentDepth(std::move(input.depth), std::move(input.color));
  if (method != MaskMethod::Depth) RefineMasks(frame, method);
  frame.details["elapsed_ms"] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  return frame;
}

SegmentedFrame PromptBop(const Dataset& dataset, std::size_t index, int image, MaskMethod method,
                         std::optional<cv::Point> point, std::optional<int> model)
{
  const auto start = std::chrono::steady_clock::now();
  auto frame = ReadMaskFrame(dataset, index, image);
  if (frame.color.empty() || frame.color.size() != frame.depth.metres.size()) {
    throw std::runtime_error("Point prompts need color or monochrome registered with depth");
  }
  frame.details["method"] = "sam2.1-point";
  frame.details["mask_model"] = MaskMethodId(method);
  if (point) {
    std::optional<double> cad_diameter;
    if (model) {
      Json config;
      const auto info = ModelConfig(dataset, *model, config);
      const double diameter = info.value("diameter", 0.) * config.at("model_scale_m").get<double>();
      if (std::isfinite(diameter) && diameter > 0) cad_diameter = diameter;
    }
    PromptMasks(frame, method, *point, cad_diameter);
  }
  frame.details["elapsed_ms"] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  return frame;
}

Result FitBop(const Dataset& dataset, std::size_t index, int image, int instance)
{
  const auto& view = dataset.views.at(index);
  auto config = FrameConfig(view, image);
  const auto mask_file = MaskFile(view, image, instance);
  if (instance < 0 || !std::filesystem::is_regular_file(mask_file)) {
    throw std::runtime_error("Select an object instance with a visible mask in this frame");
  }
  const auto truth = ReadJson(Metadata(view, "scene_gt")).at(std::to_string(image)).at(instance);
  const auto model = truth.at("obj_id").get<int>();
  const auto model_info = ModelConfig(dataset, model, config);
  config["mask"] = mask_file.u8string();
  auto fit = FitObject(config, dataset.root);
  AddReference(fit, truth, model_info);
  auto source = DatasetInfo(dataset, index, image, model, "BOP visible annotation");
  source["instance"] = instance;
  AddDatasetInfo(fit.result, std::move(source));
  return std::move(fit.result);
}

namespace {
Result ComparePoseInput(const Dataset& dataset, std::size_t index, int image, int model, Json config,
                        const Json& model_info, const DepthInput& depth, const cv::Mat& mask, const Json& truth)
{
  if (!FoundationPoseInstalled()) throw std::runtime_error(NvidiaFoundationPoseSelected() ?
    "Configure the separate NVIDIA CUDA runtime with tools/industrial/python/foundationpose_nvidia.py" :
    "Install FoundationPose ONNX CPU from 3D Machine Vision > Downloads");
  const bool annotated = config.contains("mask");
  const auto evaluate = [&](auto run) {
    const auto started = std::chrono::steady_clock::now();
    Result result;
    try {
      auto fit = run();
      if (!truth.is_null()) AddReference(fit, truth, model_info);
      result = std::move(fit.result);
    } catch (const std::exception& problem) {
      result.report["object"] = {{"status", "unavailable"}, {"error", problem.what()}};
    }
    auto& report = result.report;
    report["wall_ms"] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
    const auto reference = report.value("reference", Json::object());
    if (!truth.is_null()) {
      report["within_20mm_15deg"] = !reference.empty() &&
        reference.value("symmetry_translation_error_m", reference.at("translation_error_m").get<double>()) <= .020 &&
        reference.value("symmetry_rotation_error_deg", reference.at("rotation_error_deg").get<double>()) <= 15.;
    }
    return result;
  };
  auto baseline = evaluate([&] { return FitDepthObject(config, dataset.root, depth, mask); });
  auto learned = evaluate([&] {
    const auto color_file = FrameColorFile(dataset.views.at(index), image);
    if (color_file.empty()) throw std::runtime_error("FoundationPose requires a registered color or monochrome image");
    config["color"] = color_file.u8string();
    return EstimateFoundationPose(config, dataset.root, depth, mask);
  });
  AddDatasetInfo(learned, DatasetInfo(dataset, index, image, model, annotated ? "BOP visible annotation" :
                                                                               "automatic candidate"));
  if (truth.is_null()) RecordCadSymmetry(learned.report, model_info);
  learned.report["pose_comparison"] = {{"pcl", std::move(baseline.report)}};
  const auto& pcl_object = learned.report.at("pose_comparison").at("pcl").at("object");
  const auto& learned_object = learned.report.at("object");
  if (truth.is_null() && pcl_object.contains("T_camera_object") && learned_object.contains("T_camera_object")) {
    const auto pcl_pose = ReadPose(pcl_object.at("T_camera_object"), "PCL pose");
    const auto learned_pose = ReadPose(learned_object.at("T_camera_object"), "FoundationPose pose");
    const Pose difference = ClosestSymmetry(model_info, pcl_pose.inverse() * learned_pose);
    learned.report["pose_comparison"]["between_methods"] = {
      {"translation_m", difference.translation().norm()},
      {"rotation_deg", Eigen::AngleAxisd(difference.linear()).angle() * kDegrees}
    };
  }
  learned.baseline_model = std::move(baseline.aligned_model);
  if (learned.observed.empty()) learned.observed = std::move(baseline.observed);
  return learned;
}
}

Result CompareFoundationPose(const Dataset& dataset, std::size_t index, int image, int instance)
{
  const auto& view = dataset.views.at(index);
  auto config = FrameConfig(view, image);
  const auto mask_file = MaskFile(view, image, instance);
  if (instance < 0 || !std::filesystem::is_regular_file(mask_file)) {
    throw std::runtime_error("Select an object instance with a visible mask in this frame");
  }
  const auto truth = ReadJson(Metadata(view, "scene_gt")).at(std::to_string(image)).at(instance);
  const int model = truth.at("obj_id").get<int>();
  const auto model_info = ModelConfig(dataset, model, config);
  config["mask"] = mask_file.u8string();
  auto result = ComparePoseInput(dataset, index, image, model, config, model_info, ReadDepth(config, dataset.root),
                                 ReadImage(mask_file, cv::IMREAD_GRAYSCALE), truth);
  result.report["dataset"]["instance"] = instance;
  return result;
}

Json XyzBopCapture(const Dataset& dataset, std::size_t index, int image, int instance)
{
  auto report = CompareFoundationPose(dataset, index, image, instance).report;
  if (!report.contains("inference")) {
    throw std::runtime_error(report.at("object").value("error", "FoundationPose fit unavailable"));
  }
  const auto& view = dataset.views.at(index);
  const auto path = Metadata(view, "scene_camera");
  const auto camera = ReadJson(path).at(std::to_string(image));
  const auto& rotation = camera.at(camera.contains("cam_R_w2c") ? "cam_R_w2c" : "R_w2c");
  const auto& position = camera.at(camera.contains("cam_t_w2c") ? "cam_t_w2c" : "t_w2c");
  const Pose world_camera = BopPose(rotation, position).inverse();
  const auto camera_object = ReadPose(report.at("object").at("T_camera_object"), "T_camera_object");
  report["object"]["accepted"] = report.at("inference").at("depth_inlier_score").get<double>() > 0.;
  report["object"]["pose_method"] = "foundationpose";
  report["T_base_camera_at_capture"] = WritePose(world_camera);
  report["T_base_object"] = WritePose(world_camera * camera_object);
  report["calibration"] = {{"source", path.u8string()}, {"method", "provided_bop_world_pose"}, {"accepted", true}};
  report["recording"] = {{"name", view.sensor.substr(1) + " · capture " + std::to_string(image)},
    {"robot_base", dataset.root.u8string() + "/" + view.scene.filename().u8string() + "/bop_world"},
    {"object_instance", std::to_string(instance)}};
  return report;
}

Result CompareFoundationPoseCandidate(const Dataset& dataset, std::size_t index, int image, int model,
                                      const SegmentedFrame& frame, std::optional<std::size_t> candidate,
                                      std::optional<int> reference)
{
  const auto& view = dataset.views.at(index);
  auto config = FrameConfig(view, image);
  const auto model_info = ModelConfig(dataset, model, config);
  Json truth;
  if (reference) {
    truth = ReadJson(Metadata(view, "scene_gt")).at(std::to_string(image)).at(*reference);
    if (truth.at("obj_id") != model) throw std::runtime_error("Reference instance does not use the selected CAD");
  }

  Result result;
  double mask_iou = 0;
  if (candidate) {
    const auto mask = ExpandMask(frame.candidates.at(*candidate), frame.depth.metres.size());
    result = ComparePoseInput(dataset, index, image, model, config, model_info, frame.depth, mask, truth);
    result.report["dataset"]["candidate"] = *candidate;
    if (reference) mask_iou = MaskIoU(mask, ReadImage(MaskFile(view, image, *reference), cv::IMREAD_GRAYSCALE) > 0);
  } else {
    result.report = {{"object", {{"status", "no_target_candidate"}}}, {"wall_ms", 0.}};
    if (reference) result.report["within_20mm_15deg"] = false;
    result.report["pose_comparison"] = {{"pcl", result.report}};
    AddDatasetInfo(result, DatasetInfo(dataset, index, image, model, "automatic candidate"));
  }
  if (reference) {
    result.report["dataset"]["instance"] = *reference;
    result.report["mask_iou"] = mask_iou;
  }
  result.report["segmentation"] = DescribeMasks(frame);
  return result;
}

Result FitBopCandidate(const Dataset& dataset, std::size_t index, int image, int model,
                       const SegmentedFrame& frame, std::size_t candidate)
{
  auto config = FrameConfig(dataset.views.at(index), image);
  const auto model_info = ModelConfig(dataset, model, config);
  const auto& mask = frame.candidates.at(candidate);
  auto fit = FitDepthObject(config, dataset.root, frame.depth, ExpandMask(mask, frame.depth.metres.size()));
  auto source = DatasetInfo(dataset, index, image, model, "automatic candidate");
  source["candidate"] = candidate;
  AddDatasetInfo(fit.result, std::move(source));
  RecordCadSymmetry(fit.result.report, model_info);
  fit.result.report["segmentation"] = DescribeMasks(frame);
  return std::move(fit.result);
}

Result CompareBop(const Dataset& dataset, std::size_t index, int image, int instance, const SegmentedFrame& frame)
{
  const auto& view = dataset.views.at(index);
  auto config = FrameConfig(view, image);
  const auto truth = ReadJson(Metadata(view, "scene_gt")).at(std::to_string(image)).at(instance);
  const int model = truth.at("obj_id").get<int>();
  const auto model_info = ModelConfig(dataset, model, config);
  const cv::Mat reference = ReadImage(MaskFile(view, image, instance), cv::IMREAD_GRAYSCALE) > 0;
  double best_iou = 0.;
  std::optional<std::size_t> best;
  for (std::size_t i = 0; i < frame.candidates.size(); ++i) {
    const auto iou = MaskIoU(ExpandMask(frame.candidates[i], frame.depth.metres.size()), reference);
    if (iou > best_iou) {
      best_iou = iou;
      best = i;
    }
  }
  auto evaluate = [&](const cv::Mat& mask) -> Result {
    try {
      auto fit = FitDepthObject(config, dataset.root, frame.depth, mask);
      AddReference(fit, truth, model_info);
      return std::move(fit.result);
    } catch (const std::exception& problem) {
      return {{{"object", {{"accepted", false}, {"status", "unavailable"}, {"error", problem.what()}}}}, {}, {}};
    }
  };
  auto reference_fit = evaluate(reference);
  Result result;
  if (best) result = evaluate(ExpandMask(frame.candidates[*best], frame.depth.metres.size()));
  auto& comparison = result.report["mask_comparison"];
  comparison = {{"iou", best_iou}, {"policy", "best-IoU association for evaluation"},
                {"reference_fit", std::move(reference_fit.report)}};
  if (best) comparison["candidate"] = *best;
  result.report["segmentation"] = DescribeMasks(frame);
  auto source = DatasetInfo(dataset, index, image, model, "automatic candidate, reference-matched for evaluation");
  source["instance"] = instance;
  AddDatasetInfo(result, std::move(source));
  return result;
}
Result ReviewBopPrediction(const Dataset& dataset, std::size_t index, int image, int instance,
                           const std::filesystem::path& file, std::size_t rank)
{
  const auto& view = dataset.views.at(index);
  if (!view.sensor.empty()) {
    const auto metadata = ReadJson(std::filesystem::u8path(file.u8string() + ".meta.json"));
    if (metadata.value("sensor", "") != view.sensor.substr(1) ||
        metadata.value("dataset", "") != dataset.root.filename().u8string() ||
        metadata.value("pose_frame", "") != "selected_sensor_camera") {
      throw std::runtime_error("The pose CSV metadata must match the selected dataset and sensor camera");
    }
  }
  auto config = FrameConfig(view, image);
  const auto truth = ReadJson(Metadata(view, "scene_gt")).at(std::to_string(image)).at(instance);
  const int model = truth.at("obj_id").get<int>();
  const auto scene = ImageId(view.scene.filename().u8string());
  if (!scene) throw std::runtime_error("Expected a numeric BOP scene ID");
  const auto predictions = BopPredictions(file, *scene, image, model);
  if (rank >= predictions.size()) throw std::runtime_error("No submitted prediction at this rank for the selected frame and object");
  const auto& prediction = predictions[rank];
  const auto model_info = ModelConfig(dataset, model, config);
  const auto mask = ReadImage(MaskFile(view, image, instance), cv::IMREAD_GRAYSCALE);
  auto fit = ShowDepthPose(config, dataset.root, ReadDepth(config, dataset.root), mask, prediction.camera_from_object);
  AddReference(fit, truth, model_info);
  auto source = DatasetInfo(dataset, index, image, model, "BOP visible annotation for review");
  source["instance"] = instance;
  AddDatasetInfo(fit.result, std::move(source));
  fit.result.report["prediction"] = {{"file", file.filename().u8string()}, {"rank", rank},
                                     {"count", predictions.size()}, {"score", prediction.score},
                                     {"seconds", prediction.seconds}};
  return std::move(fit.result);
}
}
