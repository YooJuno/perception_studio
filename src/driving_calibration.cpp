#include "driving_calibration.hpp"

#include "content_digest.hpp"

#include <Eigen/Geometry>
#include <lidar_viewer/settings_io.hpp>
#include <nlohmann/json.hpp>
#if __has_include(<opencv2/calib3d.hpp>)
#include <opencv2/calib3d.hpp>
#else
#include <opencv2/calib.hpp>
#endif
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iterator>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <tuple>

namespace perception {
namespace {
namespace fs = std::filesystem;
using Json = nlohmann::json;
using Matrix = Eigen::Matrix<double, 4, 4, Eigen::RowMajor>;

std::string FileContents(const fs::path& path, std::uintmax_t maximum)
{
  if (!fs::is_regular_file(path) || fs::file_size(path) > maximum)
    throw std::runtime_error("Calibration input is missing or too large.");
  std::ifstream input(path, std::ios::binary);
  if (!input) throw std::runtime_error("Cannot read calibration input.");
  return std::string(std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>());
}

fs::path CalibrationFolder(const fs::path& root, const DrivingSceneData& base, std::string_view input_hash)
{
  const auto& frame = base.recording->frames.at(base.frames.front());
  const auto scope = Json::array({frame.dataset, base.scene, fs::canonical(base.recording->manifest).u8string(), input_hash});
  return root / ContentSha256(scope.dump());
}

Json CameraChange(const CameraCalibrationChange& change)
{
  Json value{{"channel", change.channel}, {"calibration_id", change.calibration_id},
             {"translation_optical_xyz_m", change.translation_m}, {"rotation_optical_rpy_deg", change.rotation_deg}};
  if (change.intrinsics) value["intrinsics_fx_fy_cx_cy"] = *change.intrinsics;
  if (change.lens != DrivingLensModel::Rectified) {
    value["raw_lens_model"] = change.lens == DrivingLensModel::Pinhole ? "brown_conrady" : "equidistant_fisheye";
    if (change.raw_intrinsics) value["raw_intrinsics_fx_fy_cx_cy"] = *change.raw_intrinsics;
  }
  if (change.lens == DrivingLensModel::Pinhole)
    value["raw_distortion_k1_k2_p1_p2_k3"] = change.distortion;
  if (change.lens == DrivingLensModel::Fisheye)
    value["raw_distortion_k1_k2_k3_k4"] = std::array{change.distortion[0], change.distortion[1], change.distortion[2], change.distortion[3]};
  if (change.time_offset_ns) value["camera_timestamp_offset_ns"] = change.time_offset_ns;
  return value;
}

CameraCalibrationChange ReadChange(const Json& json)
{
  CameraCalibrationChange change;
  change.channel = json.at("channel").get<std::string>();
  change.calibration_id = json.at("calibration_id").get<std::string>();
  change.translation_m = json.at("translation_optical_xyz_m").get<std::array<double, 3>>();
  change.rotation_deg = json.at("rotation_optical_rpy_deg").get<std::array<double, 3>>();
  if (json.contains("intrinsics_fx_fy_cx_cy")) change.intrinsics = json.at("intrinsics_fx_fy_cx_cy").get<std::array<double, 4>>();
  if (json.contains("raw_intrinsics_fx_fy_cx_cy")) change.raw_intrinsics = json.at("raw_intrinsics_fx_fy_cx_cy").get<std::array<double, 4>>();
  if (json.contains("raw_distortion_k1_k2_p1_p2_k3")) {
    change.lens = DrivingLensModel::Pinhole;
    change.distortion = json.at("raw_distortion_k1_k2_p1_p2_k3").get<std::array<double, 5>>();
  } else if (json.contains("raw_distortion_k1_k2_k3_k4")) {
    change.lens = DrivingLensModel::Fisheye;
    const auto distortion = json.at("raw_distortion_k1_k2_k3_k4").get<std::array<double, 4>>();
    std::copy(distortion.begin(), distortion.end(), change.distortion.begin());
  }
  change.time_offset_ns = json.value("camera_timestamp_offset_ns", std::int64_t{});
  return change;
}

Matrix Correction(const CameraCalibrationChange& change)
{
  constexpr double rad = .017453292519943295;
  const Eigen::Map<const Eigen::Vector3d> translation(change.translation_m.data()), angle(change.rotation_deg.data());
  if (!translation.allFinite() || !angle.allFinite() || translation.cwiseAbs().maxCoeff() > 2. || angle.cwiseAbs().maxCoeff() > 45.)
    throw std::runtime_error("Use translations within ±2 m and rotations within ±45° for a camera correction.");
  Matrix delta = Matrix::Identity();
  delta.topLeftCorner<3, 3>() = (Eigen::AngleAxisd(angle.z() * rad, Eigen::Vector3d::UnitZ()) *
                               Eigen::AngleAxisd(angle.y() * rad, Eigen::Vector3d::UnitY()) *
                               Eigen::AngleAxisd(angle.x() * rad, Eigen::Vector3d::UnitX())).toRotationMatrix();
  delta.topRightCorner<3, 1>() = translation;
  return delta;
}

Matrix ReadTransform(const Json& input)
{
  Matrix base;
  for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) base(i, j) = input.at(i).at(j).get<double>();
  if (!base.allFinite() || !base.row(3).isApprox(Eigen::RowVector4d(0., 0., 0., 1.), 1.e-6) ||
      (base.topLeftCorner<3,3>().transpose() * base.topLeftCorner<3,3>() -
      Eigen::Matrix3d::Identity()).norm() > 1.e-4 || std::abs(base.topLeftCorner<3,3>().determinant() - 1.) > 1.e-4)
    throw std::runtime_error("Camera correction needs an original rigid transform.");
  return base;
}

Json TransformRows(const Matrix& transform)
{
  return Json::array({std::array{transform(0, 0), transform(0, 1), transform(0, 2), transform(0, 3)},
                      std::array{transform(1, 0), transform(1, 1), transform(1, 2), transform(1, 3)},
                      std::array{transform(2, 0), transform(2, 1), transform(2, 2), transform(2, 3)},
                      std::array{0., 0., 0., 1.}});
}

using PoseTimeline = std::map<std::int64_t, Matrix>;

PoseTimeline RecordedPoses(const DrivingSceneData& base, std::string_view clock)
{
  PoseTimeline poses;
  for (const auto index : base.frames) {
    const auto& frame = base.recording->frames.at(index);
    if (frame.world_from_ego && frame.timestamp_ns && frame.timestamp_domain == clock)
      poses.try_emplace(*frame.timestamp_ns, Eigen::Map<const Matrix>(frame.world_from_ego->data()));
  }
  for (const auto index : base.frames) {
    const auto& frame = base.recording->frames.at(index);
    if (!frame.world_from_ego || !frame.world_from_lidar || frame.timestamp_domain != clock) continue;
    const Matrix lidar = Eigen::Map<const Matrix>(frame.world_from_lidar->data());
    const Matrix lidar_from_ego = lidar.inverse() * Eigen::Map<const Matrix>(frame.world_from_ego->data());
    for (const auto& camera : frame.cameras) {
      if (!camera.timestamp_ns || camera.timestamp_domain != clock || !camera.geometry ||
          !camera.geometry->camera_from_lidar_same_time) continue;
      const auto& geometry = *camera.geometry;
      const Matrix capture = Eigen::Map<const Matrix>(geometry.camera_from_lidar.data());
      const Matrix mount = Eigen::Map<const Matrix>(geometry.camera_from_lidar_same_time->data());
      // Recover the pose already used to produce the original capture-aligned transform.
      poses.try_emplace(*camera.timestamp_ns, lidar * capture.inverse() * mount * lidar_from_ego);
    }
  }
  return poses;
}

std::optional<Matrix> PoseAt(const PoseTimeline& poses, std::int64_t timestamp)
{
  const auto after = poses.lower_bound(timestamp);
  if (after != poses.end() && after->first == timestamp) return after->second;
  if (after == poses.begin() || after == poses.end()) return {};
  const auto before = std::prev(after);
  const auto interval = after->first - before->first;
  if (interval > 750'000'000) return {};
  const double weight = double(timestamp - before->first) / double(interval);
  Matrix result = Matrix::Identity();
  const Eigen::Quaterniond left(before->second.topLeftCorner<3, 3>()), right(after->second.topLeftCorner<3, 3>());
  result.topLeftCorner<3, 3>() = left.normalized().slerp(weight, right.normalized()).toRotationMatrix();
  result.topRightCorner<3, 1>() = (1. - weight) * before->second.topRightCorner<3, 1>() + weight * after->second.topRightCorner<3, 1>();
  return result;
}

std::optional<Matrix> RetimedCamera(Json& camera, const Json& row, const PoseTimeline& poses, std::int64_t offset)
{
  if (!camera.contains("timestamp_ns") || camera.value("timestamp_domain", "") != row.value("timestamp_domain", "")) return {};
  const auto original = camera.at("timestamp_ns").get<std::int64_t>();
  if (original < -offset || (offset > 0 && original > std::numeric_limits<std::int64_t>::max() - offset)) return {};
  camera["source_timestamp_ns"] = original;
  camera["timestamp_ns"] = original + offset;
  if (!camera.contains("T_camera_lidar_same_time") || !row.contains("world_from_lidar") || !row.contains("world_from_ego")) return {};
  const auto at_capture = PoseAt(poses, original + offset);
  if (!at_capture) return {};
  const auto lidar = ReadTransform(row.at("world_from_lidar"));
  const auto ego = ReadTransform(row.at("world_from_ego"));
  const auto mount = ReadTransform(camera.at("T_camera_lidar_same_time"));
  return mount * lidar.inverse() * ego * at_capture->inverse() * lidar;
}

struct Rectification {
  fs::path input;
  std::array<double, 4> raw_intrinsics, output_intrinsics;
  std::array<double, 5> distortion;
  int width, height;
  DrivingLensModel lens;
};

std::array<double, 4> Intrinsics(const Json& camera)
{
  const auto& matrix = camera.at("K");
  return {matrix.at(0).at(0).get<double>(), matrix.at(1).at(1).get<double>(),
          matrix.at(0).at(2).get<double>(), matrix.at(1).at(2).get<double>()};
}

void RectifyImage(const Rectification& task, const fs::path& output)
{
  const auto original = cv::imread(task.input.u8string(), cv::IMREAD_COLOR | cv::IMREAD_IGNORE_ORIENTATION);
  if (original.empty() || original.cols != task.width || original.rows != task.height)
    throw std::runtime_error("The raw image size differs from its calibration: " + task.input.filename().u8string());
  const auto matrix = [](const std::array<double, 4>& intrinsics) {
    const auto [fx, fy, cx, cy] = intrinsics;
    return cv::Matx33d(fx, 0., cx, 0., fy, cy, 0., 0., 1.);
  };
  const auto raw = matrix(task.raw_intrinsics), corrected = matrix(task.output_intrinsics);
  const auto& d = task.distortion;
  cv::Mat map, interpolation;
  if (task.lens == DrivingLensModel::Fisheye)
    cv::fisheye::initUndistortRectifyMap(raw, cv::Vec4d(d[0], d[1], d[2], d[3]), cv::Matx33d::eye(), corrected,
                                       original.size(), CV_16SC2, map, interpolation);
  else cv::initUndistortRectifyMap(raw, cv::Vec<double, 5>(d[0], d[1], d[2], d[3], d[4]), cv::Matx33d::eye(), corrected,
                                  original.size(), CV_16SC2, map, interpolation);
  cv::Mat rectified;
  cv::remap(original, rectified, map, interpolation, cv::INTER_LINEAR);
  if (!cv::imwrite(output.u8string(), rectified, {cv::IMWRITE_PNG_COMPRESSION, 1}))
    throw std::runtime_error("Could not save a rectified camera image.");
}

void AbsolutePath(Json& row, const char* key, const fs::path& directory)
{
  if (!row.contains(key)) return;
  const auto path = fs::u8path(row.at(key).get<std::string>());
  if (!path.is_absolute()) row[key] = (directory / path).lexically_normal().u8string();
}

DrivingCalibrationProfile ReadProfile(const fs::path& folder, const DrivingSceneData& base, std::string_view digest)
{
  const auto path = folder / "calibration.json";
  const auto value = Json::parse(FileContents(path, 256 * 1024));
  const auto original = fs::canonical(base.recording->manifest).u8string();
  const auto& frame = base.recording->frames.at(base.frames.front());
  const auto manifest = folder / "frames.jsonl";
  if (value.at("type") != "DrivingCalibration" || value.at("schema_version") != 1 || value.at("base_manifest") != original ||
      value.at("base_sha256") != digest || value.at("dataset") != frame.dataset || value.at("scene") != base.scene ||
      folder.filename().u8string() != value.at("profile_id") ||
      ContentSha256(FileContents(manifest, 128 * 1024 * 1024)) != value.at("manifest_sha256"))
    throw std::runtime_error("Calibration profile differs from the selected source recording.");
  DrivingCalibrationProfile profile{value.at("name").get<std::string>(), value.at("profile_id").get<std::string>(), manifest, {},
                                    value.value("cameras_outside_pose_coverage", std::size_t{})};
  for (const auto& entry : value.at("cameras")) profile.cameras.push_back(ReadChange(entry));
  return profile;
}
}

std::array<double, 16> DrivingEgoFromLidar(const SessionFrame& frame)
{
  if (!frame.world_from_ego || !frame.world_from_lidar) throw std::runtime_error("The frame has no ego-to-LiDAR transform.");
  const Matrix pose = Eigen::Map<const Matrix>(frame.world_from_ego->data()).inverse() * Eigen::Map<const Matrix>(frame.world_from_lidar->data());
  std::array<double,16> result{};
  std::copy_n(pose.data(), result.size(), result.begin());
  return result;
}

std::vector<DrivingCalibrationProfile> FindDrivingCalibrations(const fs::path& root, const DrivingSceneData& base)
{
  const auto digest = ContentSha256(FileContents(base.recording->manifest, 128 * 1024 * 1024));
  std::vector<DrivingCalibrationProfile> profiles;
  std::error_code status;
  for (const auto& entry : fs::directory_iterator(CalibrationFolder(root, base, digest), status)) {
    if (!entry.is_directory(status) || entry.path().filename().u8string().size() != 64) continue;
    try { profiles.push_back(ReadProfile(entry.path(), base, digest)); }
    catch (const std::exception&) { continue; }
  }
  std::sort(profiles.begin(), profiles.end(), [](const auto& a, const auto& b) { return a.name < b.name; });
  return profiles;
}

std::optional<DrivingCalibrationProfile> LoadDefaultDrivingCalibration(const fs::path& root, const DrivingSceneData& base)
{
  const auto digest = ContentSha256(FileContents(base.recording->manifest, 128 * 1024 * 1024));
  const auto folder = CalibrationFolder(root, base, digest);
  const auto selection = folder / "default.json";
  if (!fs::exists(selection)) return {};
  const auto document = Json::parse(FileContents(selection, 1024));
  const auto id = document.at("profile_id").get<std::string>();
  if (document.at("type") != "DrivingCalibrationDefault" || document.at("schema_version") != 1 ||
      (!id.empty() && (id.size() != 64 || id.find_first_not_of("0123456789abcdef") != std::string::npos)))
    throw std::runtime_error("The default calibration setting is invalid.");
  if (id.empty()) return {};
  return ReadProfile(folder / id, base, digest);
}

fs::path DrivingCalibrationLandmarkFile(const fs::path& root, const DrivingSceneData& base)
{
  const auto digest = ContentSha256(FileContents(base.recording->manifest, 128 * 1024 * 1024));
  return CalibrationFolder(root, base, digest) / "landmarks.json";
}

void SetDefaultDrivingCalibration(const fs::path& root, const DrivingSceneData& base,
                                  const std::optional<DrivingCalibrationProfile>& profile)
{
  const auto digest = ContentSha256(FileContents(base.recording->manifest, 128 * 1024 * 1024));
  const auto folder = CalibrationFolder(root, base, digest);
  if (profile && ReadProfile(folder / profile->id, base, digest).manifest != profile->manifest)
    throw std::runtime_error("The default calibration must belong to this recording.");
  fs::create_directories(folder);
  const Json document{{"type", "DrivingCalibrationDefault"}, {"schema_version", 1},
                      {"profile_id", profile ? profile->id : std::string{}}};
  lidar_viewer::settings::AtomicWriteText(folder / "default.json", document.dump(2) + "\n");
}

DrivingCalibrationProfile SaveDrivingCalibration(const fs::path& root, const DrivingSceneData& base,
                                                  const std::string& name, std::vector<CameraCalibrationChange> changes)
{
  if (root.empty() || name.find_first_not_of(" \t\r\n") == std::string::npos || name.size() > 80 || changes.empty())
    throw std::runtime_error("Give the calibration profile a name and select at least one camera adjustment.");
  const auto path = fs::canonical(base.recording->manifest);
  const auto input = FileContents(path, 128 * 1024 * 1024);
  const auto digest = ContentSha256(input);
  const auto root_folder = CalibrationFolder(root, base, digest);
  const auto dataset = base.recording->frames.at(base.frames.front()).dataset;
  std::sort(changes.begin(), changes.end(), [](const auto& a, const auto& b) {
    return std::tie(a.channel, a.calibration_id) < std::tie(b.channel, b.calibration_id);
  });
  using Key = std::pair<std::string, std::string>;
  struct CorrectionEntry { const CameraCalibrationChange& change; Matrix pose; std::size_t frames{}, timed{}; };
  std::map<Key, CorrectionEntry> corrections;
  auto cameras = Json::array();
  for (const auto& change : changes) {
    if (change.channel.empty() || change.calibration_id.empty() || !corrections.emplace(
          Key{change.channel, change.calibration_id}, CorrectionEntry{change, Correction(change)}).second)
      throw std::runtime_error("Each adjustment must identify a distinct original camera calibration.");
    for (const auto* intrinsics : {&change.intrinsics, &change.raw_intrinsics}) {
      if (!*intrinsics) continue;
      const auto& [fx, fy, cx, cy] = **intrinsics;
      if (!std::isfinite(fx) || !std::isfinite(fy) || !std::isfinite(cx) || !std::isfinite(cy) || fx <= 0. || fy <= 0.)
        throw std::runtime_error("Camera focal lengths must be positive and all intrinsics must be finite.");
    }
    if (std::any_of(change.distortion.begin(), change.distortion.end(), [](double value) { return !std::isfinite(value); }))
      throw std::runtime_error("Lens distortion coefficients must be finite.");
    if (change.time_offset_ns < -1'000'000'000 || change.time_offset_ns > 1'000'000'000)
      throw std::runtime_error("Use a camera timestamp correction within ±1000 ms.");
    cameras.push_back(CameraChange(change));
  }
  const bool retiming = std::any_of(changes.begin(), changes.end(), [](const auto& change) { return change.time_offset_ns != 0; });
  const auto poses = retiming ? RecordedPoses(base, base.recording->frames.at(base.frames.front()).timestamp_domain) : PoseTimeline{};
  std::map<fs::path, Rectification> rectifications;
  std::map<fs::path, std::string> image_digests;
  std::size_t missing_pose{};
  std::string changed;
  std::istringstream rows(input);
  for (std::string line; std::getline(rows, line);) {
    if (line.find_first_not_of(" \t\r\n") == std::string::npos) continue;
    auto row = Json::parse(line);
    AbsolutePath(row, "lidar", path.parent_path());
    AbsolutePath(row, "cloud", path.parent_path());
    for (auto& camera : row.at("cameras")) {
      AbsolutePath(camera, "image", path.parent_path());
      if (row.at("scene") != base.scene || row.value("dataset", "") != dataset) continue;
      const auto found = corrections.find({camera.at("camera_id").get<std::string>(), camera.value("calibration_id", "")});
      if (found == corrections.end() || camera.value("calibrated", false) != true) continue;
      auto& [change, correction, count, timed] = found->second;
      const auto transform = change.time_offset_ns ? RetimedCamera(camera, row, poses, change.time_offset_ns)
                                                   : std::optional<Matrix>{ReadTransform(camera.at("T_camera_source"))};
      if (transform) {
        camera["T_camera_source"] = TransformRows(correction * *transform);
        if (change.time_offset_ns) ++timed;
      }
      else {
        ++missing_pose;
        camera["calibrated"] = false;
        camera["calibration_status"] = "capture_outside_pose_coverage";
      }
      if (camera.contains("T_camera_lidar_same_time"))
        camera["T_camera_lidar_same_time"] = TransformRows(correction * ReadTransform(camera.at("T_camera_lidar_same_time")));
      const auto original_k = Intrinsics(camera);
      const auto k = change.intrinsics.value_or(original_k);
      if (change.intrinsics || change.lens != DrivingLensModel::Rectified) {
        const auto [fx, fy, cx, cy] = k;
        camera["K"] = Json::array({std::array{fx, 0., cx}, std::array{0., fy, cy}, std::array{0., 0., 1.}});
      }
      if (change.lens != DrivingLensModel::Rectified) {
        const auto source = fs::u8path(camera.at("image").get<std::string>());
        const auto [width, height] = camera.at("image_size").get<std::array<int, 2>>();
        const auto raw = change.raw_intrinsics.value_or(original_k);
        auto digest = image_digests.find(source);
        if (digest == image_digests.end())
          digest = image_digests.emplace(source, ContentSha256(FileContents(source, 64 * 1024 * 1024))).first;
        const auto key = Json::array({source.u8string(), digest->second, raw, k, change.distortion,
                                      width, height, static_cast<int>(change.lens)});
        const auto output = fs::path("rectified") / (ContentSha256(key.dump()) + ".png");
        rectifications.try_emplace(output, Rectification{source, raw, k, change.distortion, width, height, change.lens});
        camera["image"] = output.generic_u8string();
        camera["source_image"] = source.u8string();
      }
      ++count;
    }
    changed += row.dump();
    changed.push_back('\n');
  }
  if (std::any_of(corrections.begin(), corrections.end(), [](const auto& correction) { return correction.second.frames == 0; }))
    throw std::runtime_error("A camera calibration is absent from the original recording.");
  for (const auto& [key, correction] : corrections) {
    if (correction.change.time_offset_ns && !correction.timed)
      throw std::runtime_error("The adjusted timestamps for " + key.first + " are outside the recorded ego pose coverage.");
  }
  const auto modified_hash = ContentSha256(changed);
  const auto id = ContentSha256(Json::array({name, modified_hash, cameras}).dump());
  const auto final = root_folder / id;
  if (fs::is_directory(final)) return ReadProfile(final, base, digest);
  fs::create_directories(root_folder);
  const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
  const auto temporary = root_folder / (".pending-" + std::to_string(stamp));
  if (!fs::create_directory(temporary)) throw std::runtime_error("Unable to stage the calibration profile.");
  try {
    if (!rectifications.empty()) fs::create_directory(temporary / "rectified");
    for (const auto& [name, task] : rectifications) RectifyImage(task, temporary / name);
    const auto write = [&](const char* file, const std::string& bytes) {
      std::ofstream stream(temporary / file, std::ios::binary | std::ios::trunc);
      stream.exceptions(std::ios::failbit | std::ios::badbit);
      stream << bytes;
      stream.close();
    };
    write("frames.jsonl", changed);
    write("calibration.json", Json{{"type", "DrivingCalibration"}, {"schema_version", 1}, {"profile_id", id},
          {"dataset", dataset}, {"scene", base.scene}, {"name", name}, {"base_manifest", path.u8string()},
          {"base_sha256", digest}, {"manifest_sha256", modified_hash}, {"cameras", cameras},
          {"cameras_outside_pose_coverage", missing_pose}, {"rectified_images", rectifications.size()}}.dump(2) + "\n");
    std::error_code status;
    fs::rename(temporary, final, status);
    if (status && !fs::is_directory(final)) throw std::runtime_error("Unable to publish the calibration profile.");
    fs::remove_all(temporary);
  } catch (...) {
    std::error_code cleanup;
    fs::remove_all(temporary, cleanup);
    throw;
  }
  return ReadProfile(final, base, digest);
}
}
