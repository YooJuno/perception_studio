#include "industrial_consistency.hpp"

#include <pcl/common/transforms.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/kdtree/kdtree_flann.h>
#include <pcl/registration/icp.h>

#include <cmath>
#include <algorithm>
#include <stdexcept>

namespace perception::industrial {
namespace {
using Cloud = pcl::PointCloud<pcl::PointXYZ>;

struct ViewObservation {
  std::size_t view;
  Pose base_object;
  Cloud::Ptr points;
  std::string depth_sha;
};

Cloud::Ptr Points(const Json& rows, const Pose& transform)
{
  if (!rows.is_array() || rows.size() > 1'000'000) throw std::runtime_error("Invalid saved point sample");
  auto cloud = pcl::make_shared<Cloud>();
  for (const auto& row : rows) {
    if (!row.is_array() || row.size() != 3) throw std::runtime_error("Expected XYZ point samples");
    const Eigen::Vector3d source(row.at(0).get<double>(), row.at(1).get<double>(), row.at(2).get<double>());
    const Eigen::Vector3d point = transform * source;
    if (!point.allFinite() || point.cwiseAbs().maxCoeff() > 1.e5) throw std::runtime_error("Invalid metric point sample");
    cloud->emplace_back(point.x(), point.y(), point.z());
  }
  if (cloud->empty()) throw std::runtime_error("Empty saved point sample");
  return cloud;
}

double Coverage(const Cloud::ConstPtr& cad, const Cloud::ConstPtr& observed, double tolerance)
{
  pcl::KdTreeFLANN<pcl::PointXYZ> tree;
  tree.setInputCloud(observed);
  std::vector<int> index(1);
  std::vector<float> distance(1);
  std::size_t covered = 0;
  for (const auto& point : *cad) {
    if (tree.nearestKSearch(point, 1, index, distance) && distance[0] <= tolerance * tolerance) ++covered;
  }
  return static_cast<double>(covered) / cad->size();
}

Json Residual(const Cloud::ConstPtr& observed, const Cloud::ConstPtr& cad, double tolerance)
{
  pcl::KdTreeFLANN<pcl::PointXYZ> tree;
  tree.setInputCloud(cad);
  std::vector<int> index(1);
  std::vector<float> distance(1);
  double sum = 0, inlier_sum = 0;
  std::size_t inliers = 0;
  for (const auto& point : *observed) {
    if (!tree.nearestKSearch(point, 1, index, distance)) throw std::runtime_error("CAD sample is unavailable");
    sum += distance[0];
    if (distance[0] <= tolerance * tolerance) { ++inliers; inlier_sum += distance[0]; }
  }
  return {{"cad_sample_rmse_m", std::sqrt(sum / observed->size())},
          {"inlier_fraction", static_cast<double>(inliers) / observed->size()},
          {"inlier_rmse_m", inliers ? Json(std::sqrt(inlier_sum / inliers)) : Json(nullptr)}};
}

std::vector<Vec3> Preview(const Cloud& cloud)
{
  std::vector<Vec3> output;
  const auto stride = std::max<std::size_t>(1, (cloud.size() + 11999) / 12000);
  for (std::size_t i = 0; i < cloud.size(); i += stride) {
    const auto& point = cloud.at(i);
    output.push_back({point.x, point.y, point.z});
  }
  return output;
}

Json PointRows(const Cloud& cloud, std::size_t limit)
{
  Json rows = Json::array();
  const auto stride = std::max<std::size_t>(1, (cloud.size() + limit - 1) / limit);
  for (std::size_t i = 0; i < cloud.size(); i += stride) {
    const auto& point = cloud[i];
    rows.push_back({point.x, point.y, point.z});
  }
  return rows;
}

Cloud::Ptr Voxelize(const Cloud::ConstPtr& cloud, double voxel_m)
{
  pcl::VoxelGrid<pcl::PointXYZ> filter;
  filter.setInputCloud(cloud);
  filter.setLeafSize(voxel_m, voxel_m, voxel_m);
  auto sampled = pcl::make_shared<Cloud>();
  filter.filter(*sampled);
  return sampled;
}

Cloud::Ptr Transform(const Cloud& cloud, const Pose& transform)
{
  auto result = pcl::make_shared<Cloud>();
  pcl::transformPointCloud(cloud, *result, transform.matrix().cast<float>().eval());
  return result;
}

ViewObservation LoadView(std::size_t view, const Json& row, const Json& source)
{
  const auto base_object = ReadPose(source.at("T_base_object"), "T_base_object");
  if (!base_object.matrix().isApprox(ReadPose(row.at("T_base_object"), "compared pose").matrix(), 1e-10)) {
    throw std::runtime_error("Pose report changed after comparison");
  }
  const auto& observation = source.at("observation");
  if (observation.at("frame") != "camera") throw std::runtime_error("Expected camera-frame observations");
  const auto base_camera = ReadPose(source.at("T_base_camera_at_capture"), "T_base_camera_at_capture");
  const Pose recomposed = base_camera * ReadPose(source.at("object").at("T_camera_object"), "T_camera_object");
  if (!recomposed.matrix().isApprox(base_object.matrix(), 1e-5)) {
    throw std::runtime_error("Camera trajectory no longer matches the compared pose");
  }
  const auto inputs = source.at("inference").value("inputs", Json::object());
  const auto files = inputs.value("files", Json::object());
  const auto depth = files.value("depth", Json::object());
  return {view, base_object, Points(observation.at("points_m"), base_camera), depth.value("sha256", "")};
}

bool SameDepth(const ViewObservation& a, const ViewObservation& b)
{
  return !a.depth_sha.empty() && a.depth_sha == b.depth_sha;
}

void RefineFold(Json& fold, const std::vector<ViewObservation>& views, const ViewObservation& held_out,
                const Cloud::Ptr& cad, double voxel_m, double tolerance, double position_limit, double angle_limit)
{
  // Training uses only the other views. Check their agreement without the held-out pose.
  std::vector<const ViewObservation*> training;
  for (const auto& candidate : views) {
    if (candidate.view == held_out.view) continue;
    training.push_back(&candidate);
    fold["fit_views"].push_back(candidate.view);
  }
  if (training.size() < 2 || held_out.points->size() < 10) return;
  for (std::size_t i = 0; i < training.size(); ++i) {
    for (std::size_t j = 0; j < i; ++j) {
      const auto& a = training[i]->base_object;
      const auto& b = training[j]->base_object;
      if ((a.translation() - b.translation()).norm() > position_limit ||
          PoseRotationDifferenceDegrees(a, b) > angle_limit) {
        fold["status"] = "fit_views_disagree";
        return;
      }
    }
  }
  // The first fitting view seeds both methods. Align observed points to the CAD surface
  // so surfaces hidden from all fitting cameras do not create correspondences.
  const auto& seed = *training.front();
  const Pose object_from_base = seed.base_object.inverse();
  auto combined = pcl::make_shared<Cloud>();
  for (const auto* view : training) *combined += *Transform(*view->points, object_from_base);
  const auto source = Voxelize(combined, voxel_m);
  if (source->size() < 10 || cad->size() < 10) return;
  auto& initial = fold["initial"] = {{"T_base_object", WritePose(seed.base_object)}, {"view", seed.view}};
  const auto validation = Transform(*held_out.points, object_from_base);
  initial["held_out"] = Residual(validation, cad, tolerance);
  initial["fitting"] = Residual(source, cad, tolerance);
  fold["held_out_points_m"] = PointRows(*held_out.points, 6000);
  pcl::IterativeClosestPoint<pcl::PointXYZ, pcl::PointXYZ> icp;
  icp.setInputSource(source);
  icp.setInputTarget(cad);
  icp.setMaximumIterations(60);
  icp.setMaxCorrespondenceDistance(std::min(.05, tolerance * 2.));
  icp.setTransformationEpsilon(1e-10);
  auto aligned = pcl::make_shared<Cloud>();
  icp.align(*aligned);
  if (!icp.hasConverged() || !icp.getFinalTransformation().allFinite()) {
    fold["status"] = "icp_failed";
    return;
  }
  Pose correction = Pose::Identity();
  const Eigen::Matrix4d fit = icp.getFinalTransformation().cast<double>();
  // Accumulated float ICP updates can drift outside the saved rigid-pose tolerance.
  correction.linear() = Eigen::Quaterniond(fit.topLeftCorner<3, 3>()).normalized().toRotationMatrix();
  correction.translation() = fit.topRightCorner<3, 1>();
  const Pose candidate = seed.base_object * correction.inverse();
  const auto distance = (candidate.translation() - seed.base_object.translation()).norm();
  const auto angle = PoseRotationDifferenceDegrees(seed.base_object, candidate);
  auto fitting = Residual(Transform(*source, correction), cad, tolerance);
  if (distance > position_limit || angle > angle_limit || fitting.at("inlier_fraction") < .2 ||
      fitting.at("cad_sample_rmse_m") > initial.at("fitting").at("cad_sample_rmse_m")) {
    fold["status"] = "fit_outside_limits";
    return;
  }
  fold["refined"] = {{"T_base_object", WritePose(candidate)}, {"position_change_m", distance},
    {"rotation_change_deg", angle}, {"fitting", std::move(fitting)},
    {"held_out", Residual(Transform(*validation, correction), cad, tolerance)}};
  fold["status"] = "measured";
}

Json ValidatePoses(const Json& summary, double voxel_m, double tolerance)
{
  Json validation{{"status", "insufficient_observations"}, {"method", "pcl_point_to_point_icp"},
    {"correspondence_m", tolerance}, {"folds", Json::array()}, {"excluded", Json::array()}};
  const auto& entries = summary.at("views");
  if (summary.at("usable_views").get<std::size_t>() > 12) {
    validation["status"] = "too_many_views";
    return validation;
  }
  std::vector<ViewObservation> views;
  Json cad_sample;
  Cloud::Ptr cad;
  std::string model;
  double scale{};
  for (std::size_t i = 0; i < entries.size(); ++i) {
    if (entries[i].at("status") != "ready") continue;
    try {
      const auto source = ReadJson(std::filesystem::u8path(entries[i].at("path").get<std::string>()));
      auto view = LoadView(i, entries[i], source);
      const auto& observation = source.at("observation");
      const auto& samples = observation.at("cad_points_m");
      const auto name = observation.at("model").get<std::string>();
      const auto metric_scale = observation.at("model_scale_m").get<double>();
      if (cad && (name != model || metric_scale != scale || samples != cad_sample)) {
        throw std::runtime_error("Saved CAD geometry or scale differs between views");
      }
      if (!cad) {
        cad = Points(samples, Pose::Identity());
        cad_sample = samples;
        model = name;
        scale = metric_scale;
      }
      if (std::any_of(views.begin(), views.end(), [&](const auto& other) { return SameDepth(view, other); })) {
        throw std::runtime_error("Duplicate depth image");
      }
      views.push_back(std::move(view));
    } catch (const std::exception& error) {
      validation["excluded"].push_back({{"view", i}, {"reason", error.what()}});
    }
  }
  if (views.size() < 3) return validation;
  std::size_t measured = 0;
  for (const auto& held_out : views) {
    Json fold{{"held_out_view", held_out.view}, {"fit_views", Json::array()}, {"status", "insufficient_points"}};
    RefineFold(fold, views, held_out, cad, voxel_m, tolerance, summary.at("max_position_difference_m").get<double>(),
               summary.at("max_rotation_difference_deg").get<double>());
    if (fold.at("status") == "measured") ++measured;
    validation["folds"].push_back(std::move(fold));
  }
  validation["status"] = "reviewed";
  validation["measured_folds"] = measured;
  validation["cad_points_m"] = PointRows(*cad, 12000);
  return validation;
}
}

Result FusePoseViews(Json report, double voxel_m, double correspondence_m, bool check_held_out)
{
  if (!std::isfinite(voxel_m) || voxel_m < .00001 || voxel_m > 1 ||
      !std::isfinite(correspondence_m) || correspondence_m <= 0 || correspondence_m > 1) {
    throw std::runtime_error("Fusion voxel must be 0.01–1000 mm and CAD tolerance must be 0–1000 mm");
  }
  auto& fusion = report["fusion"] = {{"status", "insufficient_observations"}, {"frame", "robot_base"},
    {"voxel_m", voxel_m}, {"correspondence_m", correspondence_m}, {"views", Json::array()},
    {"coverage_basis", "fraction of saved CAD surface samples within tolerance; not ground-truth accuracy"},
    {"alignment", "capture camera trajectories; no pose refinement or surface completion"}};
  const auto& summary = report.at("pose_consistency");
  if (check_held_out) report["held_out_pose_validation"] = ValidatePoses(summary, voxel_m, correspondence_m);
  auto combined = pcl::make_shared<Cloud>();
  Cloud::Ptr cad;
  std::string model_path;
  Json cad_sample;
  double model_scale = 0, best_coverage = 0;
  std::size_t used = 0;
  for (const auto& index : summary.at("agreement_group")) {
    const auto view = index.get<std::size_t>();
    const auto& row = summary.at("views").at(view);
    Json detail{{"view", view}, {"status", "excluded"}};
    try {
      const auto source = ReadJson(std::filesystem::u8path(row.at("path").get<std::string>()));
      const auto capture = LoadView(view, row, source);
      const auto& observation = source.at("observation");
      const auto current_model = observation.at("model").get<std::string>();
      const auto current_scale = observation.at("model_scale_m").get<double>();
      if (!model_path.empty() && (model_path != current_model || model_scale != current_scale)) {
        throw std::runtime_error("CAD source or model scale differs between views");
      }
      if (cad && observation.at("cad_points_m") != cad_sample) {
        throw std::runtime_error("Saved CAD geometry differs between views");
      }
      const auto& cloud = capture.points;
      if (!cad) {
        cad = Points(observation.at("cad_points_m"), capture.base_object);
        model_path = current_model;
        model_scale = current_scale;
        cad_sample = observation.at("cad_points_m");
        fusion["anchor_view"] = view;
      }
      *combined += *cloud;
      detail["status"] = "included";
      detail["points"] = cloud->size();
      detail["cad_sample_coverage"] = Coverage(cad, cloud, correspondence_m);
      best_coverage = std::max(best_coverage, detail.at("cad_sample_coverage").get<double>());
      detail["residual"] = Residual(cloud, cad, correspondence_m);
      ++used;
    } catch (const std::exception& error) { detail["reason"] = error.what(); }
    fusion["views"].push_back(std::move(detail));
  }
  fusion["used_views"] = used;
  if (used < 2) return {std::move(report), {}, {}};
  const auto sampled = Voxelize(combined, voxel_m);
  if (sampled->size() > 1'000'000) throw std::runtime_error("Fusion exceeds one million output points; increase the voxel size");
  fusion["status"] = "ready";
  fusion["input_points"] = combined->size();
  fusion["points"] = sampled->size();
  // Coverage uses all retained observations; voxel centroids are only the output representation.
  fusion["cad_sample_coverage"] = Coverage(cad, combined, correspondence_m);
  fusion["best_single_view_coverage"] = best_coverage;
  fusion["coverage_gain"] = fusion.at("cad_sample_coverage").get<double>() - best_coverage;
  fusion["residual"] = Residual(combined, cad, correspondence_m);
  fusion["points_m"] = Json::array();
  for (const auto& point : *sampled) fusion["points_m"].push_back({point.x, point.y, point.z});
  fusion["cad_points_m"] = Json::array();
  for (const auto& point : *cad) fusion["cad_points_m"].push_back({point.x, point.y, point.z});
  return {std::move(report), Preview(*sampled), Preview(*cad)};
}

Result RestorePoseConsistency(Json report)
{
  if (report.contains("fusion") && report.at("fusion").at("status") == "ready") {
    const auto& fusion = report.at("fusion");
    if (fusion.at("frame") != "robot_base") throw std::runtime_error("Expected robot-base fusion points");
    const auto points = Points(fusion.at("points_m"), Pose::Identity());
    const auto cad = Points(fusion.at("cad_points_m"), Pose::Identity());
    return {std::move(report), Preview(*points), Preview(*cad)};
  }
  return {std::move(report), {}, {}};
}

Result RestoreObservedPose(Json report)
{
  const auto& observation = report.at("observation");
  if (observation.at("frame") != "camera") throw std::runtime_error("Expected saved camera-frame observations");
  const auto points = Points(observation.at("points_m"), Pose::Identity());
  const auto camera_object = ReadPose(report.at("object").at("T_camera_object"), "T_camera_object");
  const auto cad = Points(observation.at("cad_points_m"), camera_object);
  std::vector<Vec3> baseline;
  if (report.contains("pose_comparison")) {
    const auto& pcl = report.at("pose_comparison").at("pcl");
    if (pcl.contains("object") && pcl.at("object").contains("T_camera_object")) {
      const auto pose = ReadPose(pcl.at("object").at("T_camera_object"), "PCL pose");
      baseline = Preview(*Points(observation.at("cad_points_m"), pose));
    }
  }
  return {std::move(report), Preview(*points), Preview(*cad), std::move(baseline)};
}

Result PoseConsistencyResult(const std::vector<std::filesystem::path>& reports, double max_position_m,
                             double max_rotation_deg, bool fuse, double voxel_m, double correspondence_m,
                             bool check_held_out)
{
  auto report = CheckPoseConsistency(reports, max_position_m, max_rotation_deg);
  if (fuse) return FusePoseViews(std::move(report), voxel_m, correspondence_m, check_held_out);
  return {std::move(report), {}, {}};
}

Result HeldOutPosePreview(const Json& validation, std::size_t index)
{
  const auto& fold = validation.at("folds").at(index);
  if (!fold.contains("initial")) return {};
  const auto observed = Points(fold.at("held_out_points_m"), Pose::Identity());
  const auto& cad = validation.at("cad_points_m");
  const auto initial = Points(cad, ReadPose(fold.at("initial").at("T_base_object"), "initial pose"));
  if (!fold.contains("refined")) return {{}, Preview(*observed), Preview(*initial)};
  const auto refined = Points(cad, ReadPose(fold.at("refined").at("T_base_object"), "refined pose"));
  return {{}, Preview(*observed), Preview(*refined), Preview(*initial)};
}
}
