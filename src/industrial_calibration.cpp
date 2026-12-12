#include "industrial_image.hpp"

#include <Eigen/Eigenvalues>
#include <opencv2/calib3d.hpp>
#include <opencv2/imgcodecs.hpp>
#if CV_VERSION_MAJOR >= 5
#include <opencv2/objdetect.hpp>
#endif

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace perception::industrial {
namespace {
constexpr double kDegrees = 57.29577951308232;

struct Sample {
  Pose tool;
  Pose target;
  bool held_out;
  std::optional<double> reprojection;
};

cv::Matx33d AsCv(const Eigen::Matrix3d& matrix)
{
  cv::Matx33d result;
  for (int row = 0; row < 3; ++row) for (int col = 0; col < 3; ++col) result(row, col) = matrix(row, col);
  return result;
}

cv::Vec3d AsCv(const Eigen::Vector3d& vector)
{
  return {vector.x(), vector.y(), vector.z()};
}

Pose FromCv(const cv::Mat& rotation, const cv::Mat& translation)
{
  Pose result = Pose::Identity();
  for (int i = 0; i < 3; ++i) {
    result.translation()[i] = translation.at<double>(i);
    for (int j = 0; j < 3; ++j) result.linear()(i, j) = rotation.at<double>(i, j);
  }
  return ReadPose(WritePose(result), "Estimated transform");
}

void TargetFromBoard(Sample& sample, const Json& config, const Json& input, const std::filesystem::path& root)
{
  const auto& board = config.at("board");
  const int columns = board.at("columns").get<int>();
  const int rows = board.at("rows").get<int>();
  if (columns < 3 || columns > 100 || rows < 3 || rows > 100) throw std::runtime_error("Invalid calibration board dimensions");
  const double square = Positive(board.at("square_m"), "square_m");
  std::vector<cv::Point3f> object;
  for (int row = 0; row < rows; ++row) {
    for (int col = 0; col < columns; ++col) object.emplace_back(col * square, row * square, 0);
  }
  std::vector<cv::Point2f> points;
  if (input.contains("corners_px")) {
    for (const auto& pair : input.at("corners_px")) {
      const auto x = pair.at(0).get<float>(), y = pair.at(1).get<float>();
      if (!std::isfinite(x) || !std::isfinite(y)) throw std::runtime_error("Non-finite checkerboard corner");
      points.emplace_back(x, y);
    }
  } else {
    const auto path = Asset(root, input.at("image"));
    const auto image = ReadImage(path, cv::IMREAD_GRAYSCALE);
    if (!cv::findChessboardCornersSB(image, {columns, rows}, points, cv::CALIB_CB_NORMALIZE_IMAGE)) {
      throw std::runtime_error("Checkerboard corners were not found in " + path.u8string());
    }
  }
  if (points.size() != object.size()) throw std::runtime_error("Checkerboard corner count differs from board dimensions");
  if (input.value("reverse_corners", false)) std::reverse(points.begin(), points.end());
  const auto camera = AsCv(Intrinsics(config.at("camera_matrix")));
  const auto distortion = config.value("distortion", std::vector<double>{});
  if (!std::all_of(distortion.begin(), distortion.end(), [](double v) {return std::isfinite(v);})) {
    throw std::runtime_error("Non-finite lens distortion coefficients");
  }
  cv::Mat rotation, translation;
  if (!cv::solvePnP(object, points, camera, distortion, rotation, translation)) {
    throw std::runtime_error("Cannot estimate the checkerboard pose");
  }
  std::vector<cv::Point2f> projected;
  cv::projectPoints(object, rotation, translation, camera, distortion, projected);
  sample.reprojection = cv::norm(projected, points, cv::NORM_L2) / std::sqrt(static_cast<double>(points.size()));
  cv::Mat basis;
  cv::Rodrigues(rotation, basis);
  sample.target = FromCv(basis, translation);
  if (sample.target.translation().z() <= 0) throw std::runtime_error("The checkerboard is behind the camera");
}

Pose Average(const std::vector<Pose>& poses)
{
  Pose average = Pose::Identity();
  Eigen::Matrix4d rotation = Eigen::Matrix4d::Zero();
  for (const auto& pose : poses) {
    average.translation() += pose.translation();
    const Eigen::Vector4d coefficients = Eigen::Quaterniond(pose.linear()).coeffs();
    rotation.noalias() += coefficients * coefficients.transpose();
  }
  average.translation() /= static_cast<double>(poses.size());
  average.linear() = Eigen::Quaterniond(Eigen::SelfAdjointEigenSolver<Eigen::Matrix4d>(rotation).eigenvectors().col(3))
                         .toRotationMatrix();
  return average;
}

Eigen::Vector3d RotationEnergy(const std::vector<Pose>& poses)
{
  Eigen::Matrix3d spread = Eigen::Matrix3d::Zero();
  for (const auto& pose : poses) {
    const Eigen::AngleAxisd motion(poses.front().linear().transpose() * pose.linear());
    const Eigen::Vector3d axis = motion.angle() * motion.axis();
    spread.noalias() += axis * axis.transpose();
  }
  return Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d>(spread, Eigen::EigenvaluesOnly)
    .eigenvalues().reverse().cwiseMax(0.);
}

struct Error {
  unsigned count{};
  double position_sum{};
  double rotation_sum{};

  Json Report() const {
    if (count == 0) return {{"samples", 0}};
    return {{"samples", count}, {"translation_rmse_m", std::sqrt(position_sum / count)},
            {"rotation_rmse_deg", std::sqrt(rotation_sum / count)}};
  }
};
}

Calibration Calibrate(const Json& config, const std::filesystem::path& root)
{
  const auto mount = config.at("mount").get<std::string>();
  if (mount != "eye_in_hand" && mount != "eye_to_hand") throw std::runtime_error("Select eye_in_hand or eye_to_hand");
  const bool fixed = mount == "eye_to_hand";
  const auto method = config.value("method", "park");
  const auto solver = [&] {
    if (method == "park") return cv::CALIB_HAND_EYE_PARK;
    if (method == "daniilidis") return cv::CALIB_HAND_EYE_DANIILIDIS;
    if (method == "horaud") return cv::CALIB_HAND_EYE_HORAUD;
    throw std::runtime_error("Select park, daniilidis or horaud hand-eye calibration");
  }();
  const auto& inputs = config.at("samples");
  if (!inputs.is_array()) throw std::runtime_error("Calibration samples must be a list");
  std::vector<Sample> samples;
  std::vector<cv::Mat> robot_r, target_r, robot_t, target_t;
  std::vector<Pose> train_poses, train_targets;
  const double skew_ms = Positive(config.value("max_timestamp_skew_ms", Json(30.)), "max_timestamp_skew_ms");
  for (const auto& row : inputs) {
    if (const auto skew = CaptureSkewMilliseconds(row); skew && *skew > skew_ms) {
      throw std::runtime_error("Robot pose and camera capture exceed the calibration time tolerance");
    }
    Sample sample{ReadPose(row.at("T_base_tool"), "T_base_tool"), Pose::Identity(),
                  row.value("held_out", false), std::nullopt};
    if (fixed) sample.tool = sample.tool.inverse();
    if (row.contains("T_camera_target")) sample.target = ReadPose(row.at("T_camera_target"), "T_camera_target");
    else TargetFromBoard(sample, config, row, root);
    if (!sample.held_out) {
      train_poses.push_back(sample.tool);
      train_targets.push_back(sample.target);
      robot_r.emplace_back(AsCv(Eigen::Matrix3d(sample.tool.linear())));
      target_r.emplace_back(AsCv(Eigen::Matrix3d(sample.target.linear())));
      robot_t.emplace_back(AsCv(Eigen::Vector3d(sample.tool.translation())));
      target_t.emplace_back(AsCv(Eigen::Vector3d(sample.target.translation())));
    }
    samples.push_back(std::move(sample));
  }
  if (train_poses.size() < 3) throw std::runtime_error("Hand-eye calibration needs at least three fitting poses");
  constexpr double min_second_axis_energy = 1e-4;
  const Eigen::Vector3d robot_energy = RotationEnergy(train_poses);
  const Eigen::Vector3d target_energy = RotationEnergy(train_targets);
  if (robot_energy[1] < min_second_axis_energy) {
    throw std::runtime_error("Include rotations around at least two independent axes");
  }
  if (target_energy[1] < min_second_axis_energy) {
    throw std::runtime_error("Hand-eye calibration needs camera-target rotations around at least two independent axes in the fitting captures");
  }
  cv::Mat rotation, translation;
  cv::calibrateHandEye(robot_r, robot_t, target_r, target_t, rotation, translation, solver);
  const auto camera = FromCv(rotation, translation);
  std::vector<Pose> stationary;
  for (const auto& sample : samples) if (!sample.held_out) stationary.push_back(sample.tool * camera * sample.target);
  const auto mean = Average(stationary);
  Error training, validation;
  Json observations = Json::array();
  for (std::size_t i = 0; i < samples.size(); ++i) {
    const auto& sample = samples[i];
    const Pose deviation = mean.inverse() * sample.tool * camera * sample.target;
    const double position = deviation.translation().norm();
    const double angle = Eigen::AngleAxisd(deviation.linear()).angle() * kDegrees;
    auto& score = sample.held_out ? validation : training;
    ++score.count;
    score.position_sum += position * position;
    score.rotation_sum += angle * angle;
    Json row{{"sample", i + 1}, {"held_out", sample.held_out}, {"translation_error_m", position}, {"rotation_error_deg", angle}};
    if (sample.reprojection) row["reprojection_rmse_px"] = *sample.reprojection;
    if (inputs[i].contains("image")) {
      row["image"] = Asset(root, inputs[i].at("image")).filename().u8string();
    }
    observations.push_back(std::move(row));
  }
  const auto limit_position = Positive(config.value("max_translation_rmse_m", Json(.01)), "max_translation_rmse_m");
  const auto limit_rotation = Positive(config.value("max_rotation_rmse_deg", Json(2.)), "max_rotation_rmse_deg");
  const auto within_limits = [&](const Error& metric) {
    return metric.position_sum <= limit_position * limit_position * metric.count &&
           metric.rotation_sum <= limit_rotation * limit_rotation * metric.count;
  };
  const bool accepted = within_limits(training) && within_limits(validation);
  const Json fitting_motion{
    {"samples", train_poses.size()}, {"second_axis_threshold_rad2", min_second_axis_energy},
    {"robot_rotation_energy_rad2", {robot_energy[0], robot_energy[1], robot_energy[2]}},
    {"target_rotation_energy_rad2", {target_energy[0], target_energy[1], target_energy[2]}}};
  Json report{{"mount", mount}, {"method", method}, {"accepted", accepted},
              {fixed ? "T_base_camera" : "T_tool_camera", WritePose(camera)},
              {"validation_scope", validation.count ? "fit_and_held_out" : "fit_only"}, {"fitting_motion", fitting_motion},
              {"fit", training.Report()}, {"held_out", validation.Report()}, {"observations", std::move(observations)},
              {"max_timestamp_skew_ms", skew_ms},
              {"max_translation_rmse_m", limit_position}, {"max_rotation_rmse_deg", limit_rotation}};
  return {camera, fixed, accepted, std::move(report)};
}
}
