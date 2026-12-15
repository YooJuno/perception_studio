#include "perception/industrial.hpp"
#include "industrial_consistency.hpp"
#include "industrial_segmentation.hpp"
#include "industrial_study.hpp"

#include <opencv2/imgcodecs.hpp>

#include <cmath>
#include <cstdint>
#include <fstream>
#include <iterator>
#include <stdexcept>

namespace perception::industrial {
Json ReadJson(const std::filesystem::path& file)
{
  std::ifstream source(file);
  if (!source) throw std::runtime_error("Cannot open " + file.u8string());
  return Json::parse(source);
}

void SaveReport(const std::filesystem::path& file, const Json& report)
{
  if (std::filesystem::exists(file)) throw std::runtime_error("Choose a new report filename");
  auto pending = file;
  pending += ".pending";
  if (!std::filesystem::create_directory(pending)) {
    throw std::runtime_error("Another export is writing this report");
  }
  const auto temporary = pending / "report.json";
  try {
    if (std::filesystem::exists(file)) throw std::runtime_error("Choose a new report filename");
    std::ofstream destination(temporary);
    if (!destination) throw std::runtime_error("Cannot write " + file.u8string());
    destination << report.dump(2) << '\n';
    destination.close();
    if (!destination) throw std::runtime_error("The report could not be written completely");
    std::filesystem::rename(temporary, file);
  } catch (...) {
    std::error_code ignored;
    std::filesystem::remove(temporary, ignored);
    std::filesystem::remove(pending, ignored);
    throw;
  }
  std::error_code ignored;
  std::filesystem::remove(pending, ignored);
}

Pose ReadPose(const Json& data, const std::string& name)
{
  const auto invalid = [&] { return std::runtime_error(name + " must be a rigid 4×4 transform in metres"); };
  if (!data.is_array() || data.size() != 4) throw invalid();
  Eigen::Matrix4d matrix;
  for (int row = 0; row < 4; ++row) {
    if (!data[row].is_array() || data[row].size() != 4) throw invalid();
    for (int col = 0; col < 4; ++col) matrix(row, col) = data[row][col].get<double>();
  }
  const auto rotation = matrix.topLeftCorner<3, 3>();
  if (!matrix.allFinite() || !matrix.row(3).isApprox(Eigen::RowVector4d(0, 0, 0, 1), 1e-8) ||
      !(rotation.transpose() * rotation).isApprox(Eigen::Matrix3d::Identity(), 1e-5) ||
      std::abs(rotation.determinant() - 1.) > 1e-5) throw invalid();
  Pose pose = Pose::Identity();
  pose.linear() = Eigen::Quaterniond(rotation).normalized().toRotationMatrix();
  pose.translation() = matrix.topRightCorner<3, 1>();
  return pose;
}

Json WritePose(const Pose& pose)
{
  Json output = Json::array();
  for (int i = 0; i < 4; ++i) {
    output.push_back({pose.matrix()(i, 0), pose.matrix()(i, 1), pose.matrix()(i, 2), pose.matrix()(i, 3)});
  }
  return output;
}

double PoseRotationDifferenceDegrees(const Pose& first, const Pose& second)
{
  const Eigen::AngleAxisd difference(first.linear().transpose() * second.linear());
  return difference.angle() * 180. / CV_PI;
}

bool IsFoundationPoseInference(const Json& inference)
{
  return inference.value("method", "") == "foundationpose" ||
         inference.value("backend", "").rfind("SpatialHub ", 0) == 0;
}

std::filesystem::path Asset(const std::filesystem::path& root, const Json& value)
{
  const auto path = std::filesystem::u8path(value.get<std::string>());
  if (path.empty()) throw std::runtime_error("An asset path is empty");
  return (root / path).lexically_normal();
}

std::filesystem::path ModelRuntimePython(const std::filesystem::path& directory)
{
#ifdef _WIN32
  return directory / "runtime/Scripts/python.exe";
#else
  return directory / "runtime/bin/python";
#endif
}

double Positive(const Json& value, const char* field)
{
  const auto result = value.get<double>();
  if (!std::isfinite(result) || result <= 0) throw std::runtime_error(std::string(field) + " must be positive");
  return result;
}

std::optional<double> CaptureSkewMilliseconds(const Json& row)
{
  if (!row.contains("robot_timestamp_ns") && !row.contains("camera_timestamp_ns")) return {};
  struct Timestamp {
    std::uint64_t magnitude;
    bool negative;
  };
  const auto timestamp = [&](const char* key) -> Timestamp {
    if (!row.contains(key) || !row.at(key).is_number_integer()) {
      throw std::runtime_error("Supply both camera_timestamp_ns and robot_timestamp_ns as integers");
    }
    const auto& value = row.at(key);
    if (value.is_number_unsigned()) return {value.get<std::uint64_t>(), false};
    const auto signed_value = value.get<std::int64_t>();
    if (signed_value < 0) return {static_cast<std::uint64_t>(-(signed_value + 1)) + 1, true};
    return {static_cast<std::uint64_t>(signed_value), false};
  };
  const auto camera = timestamp("camera_timestamp_ns");
  const auto robot = timestamp("robot_timestamp_ns");
  if (camera.negative != robot.negative) {
    return (static_cast<double>(camera.magnitude) + static_cast<double>(robot.magnitude)) / 1.e6;
  }
  const auto skew = camera.magnitude > robot.magnitude ? camera.magnitude - robot.magnitude :
                                                        robot.magnitude - camera.magnitude;
  return static_cast<double>(skew) / 1.e6;
}

cv::Mat ReadImage(const std::filesystem::path& file, int flags)
{
  std::ifstream stream(file, std::ios::binary);
  if (!stream) throw std::runtime_error("Cannot open image " + file.u8string());
  std::vector<unsigned char> bytes(std::istreambuf_iterator<char>{stream}, {});
  if (bytes.empty()) throw std::runtime_error("Empty image " + file.u8string());
  auto image = cv::imdecode(bytes, flags);
  if (image.empty()) throw std::runtime_error("Cannot decode image " + file.u8string());
  return image;
}

Eigen::Matrix3d Intrinsics(const Json& data)
{
  Eigen::Matrix3d matrix;
  if (!data.is_array() || data.size() != 3) throw std::runtime_error("Expected a 3×3 camera matrix");
  for (int row = 0; row < 3; ++row) {
    if (!data[row].is_array() || data[row].size() != 3) throw std::runtime_error("Expected a 3×3 camera matrix");
    for (int col = 0; col < 3; ++col) matrix(row, col) = data[row][col].get<double>();
  }
  if (!matrix.allFinite() || matrix(0, 0) <= 0 || matrix(1, 1) <= 0 || matrix(1, 0) != 0 ||
      !matrix.row(2).isApprox(Eigen::RowVector3d(0, 0, 1))) {
    throw std::runtime_error("Invalid pinhole camera intrinsics");
  }
  return matrix;
}

namespace {
void CheckJob(const Json& job)
{
  if (job.value("schema_version", 0) != 1 || job.value("units", std::string{}) != "meters") {
    throw std::runtime_error("Expected an industrial job with schema_version 1 and units meters");
  }
}

Calibration ResolveCalibration(const Json& config, const std::filesystem::path& root)
{
  if (config.contains("samples")) return Calibrate(config, root);
  const auto mount = config.at("mount").get<std::string>();
  if (mount != "eye_in_hand" && mount != "eye_to_hand") throw std::runtime_error("Select eye_in_hand or eye_to_hand");
  const bool fixed = mount == "eye_to_hand";
  const auto* key = fixed ? "T_base_camera" : "T_tool_camera";
  const auto* other = fixed ? "T_tool_camera" : "T_base_camera";
  if (!config.contains(key) || config.contains(other)) {
    throw std::runtime_error(std::string("Supply only ") + key + " for the selected camera mount");
  }
  const auto camera = ReadPose(config.at(key), key);
  const auto limit = Positive(config.value("max_timestamp_skew_ms", Json(30.)), "max_timestamp_skew_ms");
  const bool accepted = config.value("accepted", true);
  Json report{{"mount", mount}, {"method", "provided"}, {"accepted", accepted}, {key, WritePose(camera)},
              {"fit", {{"samples", 0}}}, {"held_out", {{"samples", 0}}}, {"observations", Json::array()},
              {"max_timestamp_skew_ms", limit}};
  if (config.contains("source")) report["source"] = config.at("source");
  return {camera, fixed, accepted, std::move(report)};
}

bool FoundationPoseAccepted(Result& result, const Json& options)
{
  const auto& inference = result.report.at("inference");
  if (!IsFoundationPoseInference(inference)) {
    throw std::runtime_error("Choose a completed FoundationPose result");
  }
  const double score = inference.at("depth_inlier_score").get<double>();
  const double minimum = options.value("min_depth_inlier_score", 0.);
  if (!std::isfinite(minimum) || minimum < 0 || minimum > 1) {
    throw std::runtime_error("min_depth_inlier_score must be between 0 and 1");
  }
  if (!std::isfinite(score) || score < 0 || score > 1) throw std::runtime_error("Invalid FoundationPose depth inlier score");
  auto& object = result.report.at("object");
  object["pose_method"] = "foundationpose";
  object["accepted"] = score > 0 && score >= minimum;
  if (options.contains("min_depth_inlier_score")) object["min_depth_inlier_score"] = minimum;
  else object.erase("min_depth_inlier_score");
  return object.at("accepted").get<bool>();
}

ObjectFit FitJobObject(const Json& config, const std::filesystem::path& root, const Pose* cached_pose = nullptr)
{
  const auto method = config.value("pose_method", "pcl");
  if (method != "pcl" && method != "foundationpose") throw std::runtime_error("Select pcl or foundationpose");
  const bool learned = method == "foundationpose";
  if (learned && !cached_pose && (config.contains("point_cloud") || config.contains("T_camera_object_initial") ||
                                 !config.contains("depth") || !config.contains("color"))) {
    throw std::runtime_error("FoundationPose requires registered RGB-D and estimates its own initial pose");
  }
  if (!config.contains("automatic_mask") && !learned && !cached_pose) return FitObject(config, root);
  if (config.contains("automatic_mask") && (config.contains("mask") || config.contains("point_cloud"))) {
    throw std::runtime_error("An automatic mask requires the registered depth input");
  }

  const auto estimate = [&](const DepthInput& depth, const cv::Mat& mask) {
    if (cached_pose) return ShowDepthPose(config, root, depth, mask, *cached_pose);
    if (!learned) return FitDepthObject(config, root, depth, mask);
    auto fit = EstimateFoundationPose(config, root, depth, mask);
    fit.accepted = FoundationPoseAccepted(fit.result, config);
    return fit;
  };
  auto depth = ReadDepth(config, root);
  if (!config.contains("automatic_mask")) {
    return estimate(depth, ReadImage(Asset(root, config.at("mask")), cv::IMREAD_GRAYSCALE));
  }

  const auto& options = config.at("automatic_mask");
  const auto mask_method = ParseMaskMethod(options.value("method", "depth"));
  const auto selected = options.value("candidate", std::size_t{});
  cv::Mat color;
  if (config.contains("color")) color = ReadImage(Asset(root, config.at("color")), cv::IMREAD_COLOR);
  SegmentedFrame frame;
  if (options.contains("point")) {
    const auto& point = options.at("point");
    if (!SupportsPointPrompts(mask_method) || !point.is_array() || point.size() != 2 ||
        !point.at(0).is_number_integer() || !point.at(1).is_number_integer()) {
      throw std::runtime_error("Use an integer image point [x, y] with a SAM 2.1 model");
    }
    if (color.empty() || color.size() != depth.metres.size()) {
      throw std::runtime_error("Point prompts need color or monochrome registered with depth");
    }
    std::optional<double> diameter;
    if (options.contains("cad_diameter_m")) diameter = Positive(options.at("cad_diameter_m"), "cad_diameter_m");
    frame = {std::move(depth), std::move(color), {}, {{"method", "sam2.1-point"}}};
    PromptMasks(frame, mask_method, cv::Point(point.at(0), point.at(1)), diameter);
  } else {
    frame = SegmentDepth(std::move(depth), std::move(color));
    if (mask_method != MaskMethod::Depth) RefineMasks(frame, mask_method);
  }
  if (selected >= frame.candidates.size()) throw std::runtime_error("No automatic mask at the selected candidate index");
  auto fit = estimate(frame.depth, ExpandMask(frame.candidates[selected], frame.depth.metres.size()));
  fit.result.report["segmentation"] = DescribeMasks(frame);
  fit.result.report["segmentation"]["selected_candidate"] = selected;
  return fit;
}

bool TcpReferenceMatches(Json& guidance, const Json& options, const Pose& candidate)
{
  if (!options.contains("tcp_validation")) return true;
  const auto& config = options.at("tcp_validation");
  const auto reference = ReadPose(config.at("T_base_tcp_reference"), "T_base_tcp_reference");
  const auto position_limit = Positive(config.at("max_position_error_m"), "max_position_error_m");
  const auto rotation_limit = Positive(config.at("max_rotation_error_deg"), "max_rotation_error_deg");
  if (rotation_limit > 180) throw std::runtime_error("max_rotation_error_deg must not exceed 180");
  const double position = (candidate.translation() - reference.translation()).norm();
  const double rotation = PoseRotationDifferenceDegrees(reference, candidate);
  const bool accepted = position <= position_limit && rotation <= rotation_limit;
  guidance["tcp_validation"] = {{"accepted", accepted}, {"position_error_m", position}, {"rotation_error_deg", rotation},
                               {"max_position_error_m", position_limit}, {"max_rotation_error_deg", rotation_limit}};
  return accepted;
}

void AddGuidance(Json& report, const Calibration& calibration, const Pose& camera_object, bool pose_accepted,
                 const Json& object)
{
  report.erase("T_base_camera_at_capture");
  report.erase("T_base_object");
  report.erase("T_base_tcp_goal");
  report.erase("T_base_tcp_candidate");
  auto& guidance = report["guidance"] = {{"status", "calibration_outside_limits"}};
  if (!calibration.accepted) return;
  guidance["status"] = "pose_outside_limits";
  if (!pose_accepted) return;

  Pose base_camera = calibration.camera;
  if (const auto skew = CaptureSkewMilliseconds(object)) {
    const auto limit = calibration.report.at("max_timestamp_skew_ms").get<double>();
    guidance["capture_timestamp_skew_ms"] = *skew;
    if (*skew > limit) {
      guidance["status"] = "capture_time_mismatch";
      return;
    }
  }
  if (!calibration.fixed_camera) {
    guidance["status"] = "missing_tool_pose_at_capture";
    if (!object.contains("T_base_tool_at_capture")) return;
    base_camera = ReadPose(object.at("T_base_tool_at_capture"), "T_base_tool_at_capture") * calibration.camera;
  }
  report["T_base_camera_at_capture"] = WritePose(base_camera);
  const Pose base_object = base_camera * camera_object;
  report["T_base_object"] = WritePose(base_object);
  guidance["status"] = "object_pose_ready";
  if (object.contains("T_object_tcp")) {
    const auto object_tcp = ReadPose(object.at("T_object_tcp"), "T_object_tcp");
    guidance["T_object_tcp"] = WritePose(object_tcp);
    if (const auto definitions = report.find("cad_symmetry"); definitions != report.end()) {
      const auto range = BopTcpSymmetryRange(*definitions, object_tcp);
      guidance["cad_symmetry"] = {{"max_tcp_displacement_m", range.max_translation_m},
                                    {"max_tcp_rotation_deg", range.max_rotation_deg},
                                    {"T_object_tcp_alternative", WritePose(range.alternate)}};
    }
    const Pose tcp = base_object * object_tcp;
    const bool accepted = TcpReferenceMatches(guidance, object, tcp);
    report[accepted ? "T_base_tcp_goal" : "T_base_tcp_candidate"] = WritePose(tcp);
    guidance["status"] = accepted ? "tcp_goal_ready" : "tcp_reference_mismatch";
  }
}

Result ApplyGuidance(Result result, const Json& config, const std::filesystem::path& setup)
{
  auto& report = result.report;
  if (report.value("schema_version", 0) != 1 || report.value("units", std::string{}) != "meters" ||
      !report.contains("inference") || !report.contains("object") || !report.at("object").contains("T_camera_object")) {
    throw std::runtime_error("Choose a completed FoundationPose result in meters");
  }
  const auto object = config.value("object", Json::object());
  const auto pose = ReadPose(report["object"].at("T_camera_object"), "T_camera_object");
  const bool accepted = FoundationPoseAccepted(result, object);
  const auto root = setup.parent_path();
  auto calibration = ResolveCalibration(config.at("calibration"), root);
  AddGuidance(report, calibration, pose, accepted, object);
  report["calibration"] = std::move(calibration.report);
  report["guidance"]["setup"] = setup.u8string();
  if (config.contains("recording") && config.at("recording").is_object()) {
    auto& recording = report["recording"];
    if (!recording.is_object()) recording = Json::object();
    recording.update(config.at("recording"));
  }
  if (result.observed.empty() && config.value("restore_preview", false)) {
    const auto model = Asset(root, object.at("model")).filename().u8string();
    if (model != report.at("object").at("model").get<std::string>()) {
      throw std::runtime_error("Restore the preview with the CAD used for the stored pose");
    }
    auto preview = FitJobObject(object, root, &pose).result;
    result.observed = std::move(preview.observed);
    result.aligned_model = std::move(preview.aligned_model);
    if (preview.report.contains("observation")) report["observation"] = std::move(preview.report["observation"]);
  }
  return result;
}
}

Result RunJob(const std::filesystem::path& file)
{
  const auto config = ReadJson(file);
  CheckJob(config);
  const auto absolute_file = std::filesystem::absolute(file);
  const auto root = absolute_file.parent_path();
  if (config.contains("pose_comparison") && config.contains("dataset")) {
    if (config.contains("observation") && config.at("object").contains("T_camera_object")) return RestoreObservedPose(config);
    return {config, {}, {}};
  }
  if (config.contains("dataset_study")) {
    if (config.at("dataset_study").contains("metrics")) return ReadDatasetStudy(config, root);
    return RunDatasetStudy(absolute_file);
  }
  if (config.contains("xyzibd_pose_check")) {
    const auto& options = config.at("xyzibd_pose_check");
    return RunXyzPoseValidation(options.value("capture", 12), options.value("voxel_m", .001),
                                options.value("correspondence_m", .005));
  }
  if (config.contains("observation") && config.contains("object") &&
      config.at("object").contains("T_camera_object") && !config.contains("pose_report")) {
    return RestoreObservedPose(config);
  }
  if (config.contains("pose_consistency")) {
    if (config.contains("pose_report") || config.contains("object") || config.contains("calibration")) {
      throw std::runtime_error("Open a separate job to compare saved pose reports");
    }
    const auto& options = config.at("pose_consistency");
    if (options.contains("views")) return RestorePoseConsistency(config);
    const auto& entries = options.at("reports");
    if (!entries.is_array()) throw std::runtime_error("Pose consistency needs an array of report paths");
    std::vector<std::filesystem::path> paths;
    for (const auto& entry : entries) paths.push_back(Asset(root, entry));
    const auto fusion = options.value("fusion", Json::object());
    auto result = PoseConsistencyResult(paths, options.value("max_position_difference_m", kDefaultViewPositionM),
      options.value("max_rotation_difference_deg", kDefaultViewRotationDeg), fusion.value("enabled", true),
      fusion.value("voxel_m", .001), fusion.value("correspondence_m", .005), fusion.value("check_held_out", false));
    result.report["job"] = absolute_file.u8string();
    return result;
  }
  if (config.contains("pose_report")) {
    return ApplyGuidance({ReadJson(Asset(root, config.at("pose_report"))), {}, {}}, config, absolute_file);
  }
  if (!config.contains("calibration") && !config.contains("object")) {
    throw std::runtime_error("Supply calibration or object input for the industrial job");
  }
  std::optional<Calibration> calibration;
  if (config.contains("calibration")) calibration = ResolveCalibration(config.at("calibration"), root);
  Result result;
  if (config.contains("object")) {
    const auto& object = config.at("object");
    auto fit = FitJobObject(object, root);
    result = std::move(fit.result);
    if (calibration) AddGuidance(result.report, *calibration, fit.camera_from_object, fit.accepted, object);
  }
  if (calibration) result.report["calibration"] = std::move(calibration->report);
  result.report["schema_version"] = 1;
  result.report["units"] = "meters";
  result.report["job"] = absolute_file.u8string();
  if (config.contains("recording")) result.report["recording"] = config.at("recording");
  return result;
}

Result ApplyFoundationPoseGuidance(Result result, const std::filesystem::path& setup)
{
  const auto config = ReadJson(setup);
  CheckJob(config);
  return ApplyGuidance(std::move(result), config, std::filesystem::absolute(setup));
}
}
