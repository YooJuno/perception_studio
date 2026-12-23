#include "session_labels.hpp"

#include <Eigen/Geometry>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <fstream>
#include <limits>
#include <set>
#include <stdexcept>

namespace perception {
namespace {
using Json = nlohmann::json;
constexpr double radians_per_degree = .017453292519943295;
constexpr double near_plane = .1;
constexpr std::int64_t max_camera_skew_ns = 50'000'000;

Eigen::Quaterniond Orientation(const ReviewBox& box)
{
  const auto& q = box.source_rotation;
  const Eigen::Quaterniond source(q[3], q[0], q[1], q[2]);
  const auto direction = source * Eigen::Vector3d::UnitX();
  const double initial = std::atan2(direction.y(), direction.x());
  return Eigen::Quaterniond(Eigen::AngleAxisd(box.yaw_deg * radians_per_degree - initial,
                                             Eigen::Vector3d::UnitZ())) * source;
}

ReviewCamera LoadReviewCamera(const SessionFrame& frame, const SessionCamera& camera,
                              const std::filesystem::path& directory)
{
  ReviewCamera result{camera, *camera.geometry, "session_calibration"};
  const auto name = std::filesystem::u8path(camera.channel);
  if (name != name.filename() || camera.channel.find_first_of("/\\:") != std::string::npos ||
      camera.channel == "." || camera.channel == "..") {
    throw std::runtime_error("Invalid camera channel in label review");
  }
  if (directory.empty()) return result;
  std::ifstream source(directory / (camera.channel + ".json"));
  if (!source) return result;
  const auto saved = Json::parse(source);
  RequireSameLabelFrame(saved, frame);
  if (saved.value("type", "") != "PseudoLabelReview" || saved.value("camera_id", "") != camera.channel ||
      !saved.value("time_alignment_verified", false) ||
      saved.at("image_timestamp_ns").get<std::int64_t>() != *camera.timestamp_ns ||
      saved.value("image_timestamp_domain", "") != camera.timestamp_domain) {
    throw std::runtime_error("Camera projection does not match the active capture");
  }
  const auto& calibration = saved.at("calibration");
  if (!calibration.value("calibrated", false) ||
      saved.at("image_size").get<std::array<int, 2>>() != result.geometry.image_size) {
    throw std::runtime_error("Saved projection has a different camera calibration");
  }
  for (int row = 0; row < 4; ++row) {
    for (int column = 0; column < 4; ++column) {
      result.geometry.camera_from_lidar[row * 4 + column] =
          calibration.at("T_camera_source").at(row).at(column).get<double>();
      if (row < 3 && column < 3) {
        const auto intrinsic = calibration.at("K").at(row).at(column).get<double>();
        if (!std::isfinite(intrinsic) || std::abs(intrinsic - result.geometry.intrinsics[row*3+column]) > 1e-6) {
          throw std::runtime_error("Saved projection has a different camera intrinsic matrix");
        }
      }
    }
  }
  const Eigen::Map<const Eigen::Matrix<double, 4, 4, Eigen::RowMajor>>
      matrix(result.geometry.camera_from_lidar.data());
  const auto rotation = matrix.topLeftCorner<3, 3>();
  if (!matrix.allFinite() || !matrix.row(3).isApprox(Eigen::RowVector4d(0, 0, 0, 1), 1e-6) ||
      !(rotation.transpose() * rotation).isApprox(Eigen::Matrix3d::Identity(), 1e-6) ||
      std::abs(rotation.determinant() - 1.) > 1e-6) {
    throw std::runtime_error("Invalid camera transform in saved projection");
  }
  result.transform_source = "saved_camera_projection";
  return result;
}

const char* StateName(ReviewBox::State state)
{
  switch (state) {
    case ReviewBox::State::Accepted: return "accepted";
    case ReviewBox::State::Rejected: return "rejected";
    default: return "unreviewed";
  }
}

Json BoxJson(const ReviewBox& box)
{
  const auto rotation = Orientation(box);
  Json row{{"id", box.id}, {"class_name", box.label}, {"center", box.center}, {"size", box.size},
          {"orientation_xyzw", std::array<double, 4>{rotation.x(), rotation.y(), rotation.z(), rotation.w()}},
          {"review_state", StateName(box.state)}};
  if (!box.reference_id.empty()) row["reference_id"] = box.reference_id;
  return row;
}

std::optional<ReviewBox> ReadBox(const Json& row, bool decision)
{
  ReviewBox box{row.at("id").get<std::string>(), row.at("class_name").get<std::string>(),
    row.at("center").get<std::array<double, 3>>(), row.at("size").get<std::array<double, 3>>(),
    row.at("orientation_xyzw").get<std::array<double, 4>>()};
  const auto& q = box.source_rotation;
  const Eigen::Quaterniond source(q[3], q[0], q[1], q[2]);
  if (box.id.empty() || box.label.empty() || !ValidReviewBox(box) ||
      !std::isfinite(source.norm()) || std::abs(source.norm() - 1.) > 1e-5) return {};
  const auto orientation = source.normalized();
  box.source_rotation = {orientation.x(), orientation.y(), orientation.z(), orientation.w()};
  const auto direction = orientation * Eigen::Vector3d::UnitX();
  box.yaw_deg = std::atan2(direction.y(), direction.x()) / radians_per_degree;
  if (decision) {
    const auto state = row.value("review_state", "");
    if (state == "accepted") box.state = ReviewBox::State::Accepted;
    else if (state == "rejected") box.state = ReviewBox::State::Rejected;
    else if (state != "unreviewed") return {};
    box.reference_id = row.value("reference_id", "");
  }
  return box;
}

namespace fs = std::filesystem;
std::vector<std::pair<std::size_t, fs::path>> LabelRevisionFiles(const fs::path& directory)
{
  std::error_code error;
  if (!fs::is_directory(directory, error)) return {};
  std::vector<std::pair<std::size_t, fs::path>> files;
  for (const auto& entry : std::filesystem::directory_iterator(directory)) {
    const auto name = entry.path().filename().u8string();
    if (name.size() < 2 || name.front() != 'v') continue;
    std::size_t number{};
    const auto end = name.data() + name.size();
    const auto parsed = std::from_chars(name.data()+1, end, number);
    const auto file = entry.path() / "review.json";
    if (parsed.ec == std::errc{} && parsed.ptr == end && number && fs::is_regular_file(file))
      files.emplace_back(number, file);
  }
  std::sort(files.rbegin(), files.rend());
  return files;
}

void RestoreLatestReview(LabelReview& review)
{
  const auto files = LabelRevisionFiles(review.directory / "reviews");
  if (files.empty()) return;
  const auto& [newest, snapshot] = files.front();
  std::ifstream stream(snapshot);
  auto data = Json::parse(stream);
  if (data.value("type", "") != "ReviewedLabelFrame" || data.value("version", std::size_t{}) != newest ||
      data.at("source_snapshot") != review.original) return;
  const auto& decisions = data.at("decisions");
  if (!decisions.is_array() || decisions.size() != review.boxes.size()) return;
  std::vector<ReviewBox> restored;
  std::set<std::string> ids;
  for (std::size_t index = 0; index < review.boxes.size(); ++index) {
    auto box = ReadBox(decisions[index], true);
    if (!box || box->id != review.boxes[index].id) return;
    ids.insert(box->id);
    restored.push_back(std::move(*box));
  }
  if (const auto added = data.find("added_boxes"); added != data.end()) {
    if (!added->is_array()) return;
    for (const auto& row : *added) {
      auto box = ReadBox(row, true);
      if (!box || !ids.insert(box->id).second) return;
      restored.push_back(std::move(*box));
    }
  }
  review.boxes = std::move(restored);
  review.revision = SavedLabelRevision{newest, std::move(data)};
}
}

bool ValidReviewBox(const ReviewBox& box)
{
  const auto center = Eigen::Map<const Eigen::Vector3d>(box.center.data());
  const auto size = Eigen::Map<const Eigen::Vector3d>(box.size.data());
  return center.allFinite() && size.allFinite() && size.minCoeff() > 0. &&
         center.cwiseAbs().maxCoeff() <= 1e6 && size.maxCoeff() <= 1e6 && std::isfinite(box.yaw_deg);
}

std::array<double, 4> ReviewBoxOrientation(const ReviewBox& box)
{
  const auto q = Orientation(box);
  return {q.x(), q.y(), q.z(), q.w()};
}

static void AddReviewCameras(LabelReview& review)
{
  const auto& frame = review.frame;
  if (!frame.timestamp_ns || frame.timestamp_domain.empty()) return;
  for (const auto& camera : frame.cameras) {
    if (!camera.geometry || camera.channel.empty() || !camera.timestamp_ns ||
        camera.timestamp_domain != frame.timestamp_domain ||
        std::abs(*camera.timestamp_ns - *frame.timestamp_ns) > max_camera_skew_ns) continue;
    std::error_code error;
    if (std::filesystem::is_regular_file(camera.image, error)) {
      review.cameras.push_back(LoadReviewCamera(frame, camera, review.directory));
    }
  }
}

LabelReview LoadLabelReview(const SessionFrame& frame, const std::filesystem::path& root, bool restore_saved)
{
  LabelReview review;
  review.frame = frame;
  review.directory = SessionLabelDirectory(frame, root);
  review.original = ReadSessionLabelScene(review.directory / "scene.json", frame);
  std::set<std::string> ids;
  for (const auto& source : review.original.at("boxes")) {
    auto box = ReadBox(source, false);
    if (!box || !ids.insert(box->id).second) {
      throw std::runtime_error("Invalid or duplicate source 3D box");
    }
    review.boxes.push_back(std::move(*box));
  }
  if (restore_saved) RestoreLatestReview(review);
  std::error_code status;
  if (std::filesystem::is_regular_file(root.parent_path() / "bundle.json", status) &&
      std::filesystem::is_regular_file(review.directory / "saved-review.json", status)) {
    review.archived = true;
    for (auto& box : review.boxes) box.state = ReviewBox::State::Accepted;
  }

  AddReviewCameras(review);
  return review;
}

LabelReview NewTrackLabelReview(const SessionFrame& frame, std::string_view model)
{
  if (!frame.timestamp_ns || frame.timestamp_domain.empty()) throw std::runtime_error("The capture clock is missing.");
  LabelReview review;
  review.frame = frame;
  review.original = {{"type", "SceneSnapshot"}, {"schema_version", 1}, {"frame_id", "lidar_flu"},
      {"units", "meters"}, {"scene_id", frame.token}, {"timestamp_ns", *frame.timestamp_ns},
      {"timestamp_domain", frame.timestamp_domain}, {"source", "prediction"},
      {"provenance", {{"model_id", model}}}, {"boxes", Json::array()}};
  AddReviewCameras(review);
  return review;
}

std::size_t AddLabelReviewBox(LabelReview& review, ReviewBox box, std::string reference_id)
{
  if (review.archived || review.original.at("source") != "prediction")
    throw std::runtime_error("Open detector predictions to add a 3D box.");
  std::size_t number = review.boxes.size();
  do {
    box.id = "manual-" + std::to_string(++number);
  } while (std::any_of(review.boxes.begin(), review.boxes.end(), [&](const auto& candidate) {
    return candidate.id == box.id;
  }));
  box.state = ReviewBox::State::Pending;
  box.reference_id = std::move(reference_id);
  review.boxes.push_back(std::move(box));
  return review.boxes.size() - 1;
}

std::optional<std::size_t> FindCaseLabelRevision(const SessionFrame& frame, const fs::path& root,
                                                 std::string_view case_id)
{
  const auto directory = SessionLabelDirectory(frame, root);
  for (const auto& [version, file] : LabelRevisionFiles(directory / "reviews")) {
    std::ifstream stream(file);
    const auto data = Json::parse(stream, nullptr, false);
    if (!data.is_object() || data.find("failure_case_id") == data.end() || data["failure_case_id"] != case_id) continue;
    if (data.at("type") != "ReviewedLabelFrame" || data.at("version") != version ||
        data.at("scene") != frame.scene || data.at("frame") != frame.token ||
        data.at("source_snapshot") != ReadSessionLabelScene(directory / "scene.json", frame))
      throw std::runtime_error("The linked label revision belongs to a different capture.");
    return version;
  }
  return std::nullopt;
}

// Intersect the calibrated image ray with the oriented box. A screen-aligned
// rectangle can include empty corners or objects hidden by a nearer surface.
std::optional<double> ReviewBoxDepth(const ReviewBox& box, const SessionCameraGeometry& camera,
                                    double pixel_x, double pixel_y)
{
  if (!ValidReviewBox(box) || !(pixel_x >= 0. && pixel_x < camera.image_size[0] &&
                                pixel_y >= 0. && pixel_y < camera.image_size[1])) return {};
  const Eigen::Map<const Eigen::Matrix<double, 4, 4, Eigen::RowMajor>> pose(camera.camera_from_lidar.data());
  const Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>> k(camera.intrinsics.data());
  if (!pose.allFinite() || !k.allFinite() || std::abs(k.determinant()) < 1.e-12) return {};
  const Eigen::Vector3d ray = k.inverse() * Eigen::Vector3d(pixel_x, pixel_y, 1.);
  if (!ray.allFinite() || ray.z() <= 0.) return {};
  const auto rotation = pose.topLeftCorner<3, 3>();
  const Eigen::Matrix3d to_box = (rotation * Orientation(box).toRotationMatrix()).transpose();
  const Eigen::Map<const Eigen::Vector3d> center(box.center.data());
  const Eigen::Vector3d origin = -to_box * (rotation * center + pose.topRightCorner<3, 1>());
  const Eigen::Vector3d direction = to_box * (ray / ray.z());
  double entry = near_plane, exit = std::numeric_limits<double>::infinity();
  for (int i = 0; i < 3; ++i) {
    const double half = box.size[i] * .5;
    if (std::abs(direction[i]) < 1.e-10) {
      if (std::abs(origin[i]) > half) return {};
      continue;
    }
    const double a = (-half - origin[i]) / direction[i], b = (half - origin[i]) / direction[i];
    entry = std::max(entry, std::min(a, b));
    exit = std::min(exit, std::max(a, b));
    if (entry > exit) return {};
  }
  return entry;
}

std::optional<BoxProjection> ProjectReviewBox(const ReviewBox& box, const ReviewCamera& camera)
{
  if (!ValidReviewBox(box)) return std::nullopt;
  const auto& geometry = camera.geometry;
  const Eigen::Map<const Eigen::Matrix<double, 4, 4, Eigen::RowMajor>> extrinsic(geometry.camera_from_lidar.data());
  const Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>> intrinsic(geometry.intrinsics.data());
  const auto orientation = Orientation(box);
  const Eigen::Map<const Eigen::Vector3d> center(box.center.data());
  std::array<Eigen::Vector3d, 8> corners;
  for (unsigned corner = 0; corner < corners.size(); ++corner) {
    Eigen::Vector3d local;
    for (int axis = 0; axis < 3; ++axis) local[axis] = ((corner & (1u << axis)) ? .5 : -.5) * box.size[axis];
    const Eigen::Vector3d point = center + orientation * local;
    corners[corner] = extrinsic.topLeftCorner<3, 3>() * point + extrinsic.topRightCorner<3, 1>();
  }

  BoxProjection projected;
  projected.bounds = {std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity(),
                      -std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity()};
  const cv::Size2l extent(geometry.image_size[0], geometry.image_size[1]);
  for (unsigned index = 0; index < corners.size(); ++index) {
    for (const auto axis : {1u, 2u, 4u}) {
      if (index & axis) continue;
      Eigen::Vector3d a = corners[index], b = corners[index | axis];
      if (a.z() < near_plane && b.z() < near_plane) continue;
      if (a.z() < near_plane) a += ((near_plane - a.z()) / (b.z() - a.z())) * (b-a).eval();
      if (b.z() < near_plane) b += ((near_plane - b.z()) / (a.z() - b.z())) * (a-b).eval();
      const Eigen::Vector2d p = (intrinsic * a).hnormalized(), q = (intrinsic * b).hnormalized();
      if (!p.allFinite() || !q.allFinite() || p.cwiseAbs().maxCoeff() > 1e12 ||
          q.cwiseAbs().maxCoeff() > 1e12) return std::nullopt;
      projected.bounds[0] = std::min({projected.bounds[0], p.x(), q.x()});
      projected.bounds[1] = std::min({projected.bounds[1], p.y(), q.y()});
      projected.bounds[2] = std::max({projected.bounds[2], p.x(), q.x()});
      projected.bounds[3] = std::max({projected.bounds[3], p.y(), q.y()});
      cv::Point2l first(std::llround(p.x()), std::llround(p.y())), last(std::llround(q.x()), std::llround(q.y()));
      if (cv::clipLine(extent, first, last)) {
        projected.edges.push_back({double(first.x), double(first.y), double(last.x), double(last.y)});
      }
    }
  }
  for (int axis = 0; axis < 4; ++axis) {
    projected.bounds[axis] = std::clamp(projected.bounds[axis], 0., double(geometry.image_size[axis % 2]));
  }
  if (projected.bounds[0] >= projected.bounds[2] || projected.bounds[1] >= projected.bounds[3]) return std::nullopt;
  return projected;
}

Json LabelReviewSnapshot(const LabelReview& review)
{
  Json decisions = Json::array();
  Json added = Json::array();
  Json accepted = Json::array();
  Json images = Json::array();
  std::size_t decisions_count = 0;
  const auto& originals = review.original.at("boxes");
  if (review.boxes.size() < originals.size()) throw std::runtime_error("Source boxes are missing from the review.");
  std::set<std::string> ids;
  for (std::size_t index = 0; index < review.boxes.size(); ++index) {
    const auto& box = review.boxes[index];
    if (!ValidReviewBox(box) || box.label.empty()) throw std::runtime_error("Each box needs finite, positive dimensions and a class");
    if (box.id.empty() || !ids.insert(box.id).second ||
        (index < originals.size() && originals[index].at("id") != box.id))
      throw std::runtime_error("A review box does not have a unique, consistent ID.");
    auto row = BoxJson(box);
    if (box.state == ReviewBox::State::Accepted) accepted.push_back(row);
    if (box.state != ReviewBox::State::Pending) ++decisions_count;
    (index < originals.size() ? decisions : added).push_back(std::move(row));
  }
  if (!decisions_count) throw std::runtime_error("Accept or reject a box before exporting a revision");
  for (const auto& camera : review.cameras) {
    Json projections = Json::array();
    for (const auto& box : review.boxes) {
      if (box.state != ReviewBox::State::Accepted) continue;
      if (const auto image = ProjectReviewBox(box, camera)) {
        projections.push_back({{"id", box.id}, {"class_name", box.label}, {"bbox_xyxy", image->bounds},
                               {"edges_xyxy", image->edges}});
      }
    }
    images.push_back({{"camera_id", camera.stream.channel}, {"image", camera.stream.image.u8string()},
                      {"image_timestamp_ns", *camera.stream.timestamp_ns}, {"image_size", camera.geometry.image_size},
                      {"image_timestamp_domain", camera.stream.timestamp_domain},
                      {"transform_source", camera.transform_source}, {"intrinsics_row_major", camera.geometry.intrinsics},
                      {"camera_from_lidar_row_major", camera.geometry.camera_from_lidar}, {"boxes", std::move(projections)}});
  }

  Json snapshot{{"schema_version", 1}, {"type", "ReviewedLabelFrame"},
          {"dataset", review.frame.dataset}, {"scene", review.frame.scene}, {"frame", review.frame.token},
          {"timestamp_ns", *review.frame.timestamp_ns}, {"timestamp_domain", review.frame.timestamp_domain},
          {"frame_id", "lidar_flu"}, {"units", "meters"}, {"source_snapshot", review.original},
          {"decisions", std::move(decisions)}, {"accepted_boxes", std::move(accepted)}, {"cameras", std::move(images)}};
  if (!added.empty()) snapshot["added_boxes"] = std::move(added);
  return snapshot;
}

std::filesystem::path ExportLabelReview(const LabelReview& review, std::string_view case_id)
{
  auto snapshot = LabelReviewSnapshot(review);
  if (!case_id.empty()) snapshot["failure_case_id"] = case_id;
  return WriteVersionedReview(review.directory / "reviews", "review.json", std::move(snapshot));
}

std::filesystem::path WriteVersionedReview(const std::filesystem::path& revisions,
                                           const char* filename, Json data)
{
  std::filesystem::create_directories(revisions);
  std::size_t version = 1;
  auto destination = revisions / ("v" + std::to_string(version));
  while (!std::filesystem::create_directory(destination)) {
    destination = revisions / ("v" + std::to_string(++version));
  }
  const auto result = destination / filename;
  const auto temporary = destination / (std::string(filename) + ".tmp");
  try {
    data["version"] = version;
    std::ofstream output(temporary, std::ios::binary);
    output << data.dump(2) << '\n';
    output.close();
    if (!output) throw std::runtime_error("Cannot write reviewed labels");
    std::filesystem::rename(temporary, result);
  } catch (...) {
    std::error_code error;
    std::filesystem::remove(temporary, error);
    std::filesystem::remove(destination, error);
    throw;
  }
  return result;
}
}
