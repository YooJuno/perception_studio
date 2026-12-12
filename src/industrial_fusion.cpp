#include "industrial_consistency.hpp"

#include <pcl/filters/voxel_grid.h>
#include <pcl/kdtree/kdtree_flann.h>

#include <cmath>
#include <algorithm>
#include <stdexcept>

namespace perception::industrial {
namespace {
using Cloud = pcl::PointCloud<pcl::PointXYZ>;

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
}

Result FusePoseViews(Json report, double voxel_m, double correspondence_m)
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
      // Recheck transforms against the comparison; stale files cannot silently change the fusion.
      const auto base_object = ReadPose(source.at("T_base_object"), "T_base_object");
      if (!base_object.matrix().isApprox(ReadPose(row.at("T_base_object"), "compared pose").matrix(), 1e-10)) {
        throw std::runtime_error("Pose report changed after comparison");
      }
      const auto& observation = source.at("observation");
      if (observation.at("frame") != "camera") throw std::runtime_error("Expected camera-frame observations");
      const auto current_model = observation.at("model").get<std::string>();
      const auto current_scale = observation.at("model_scale_m").get<double>();
      if (!model_path.empty() && (model_path != current_model || model_scale != current_scale)) {
        throw std::runtime_error("CAD source or model scale differs between views");
      }
      const auto base_camera = ReadPose(source.at("T_base_camera_at_capture"), "T_base_camera_at_capture");
      const Pose recomposed = base_camera * ReadPose(source.at("object").at("T_camera_object"), "T_camera_object");
      if (!recomposed.matrix().isApprox(base_object.matrix(), 1e-5)) {
        throw std::runtime_error("Camera trajectory no longer matches the compared pose");
      }
      if (cad && observation.at("cad_points_m") != cad_sample) {
        throw std::runtime_error("Saved CAD geometry differs between views");
      }
      auto cloud = Points(observation.at("points_m"), base_camera);
      if (!cad) {
        cad = Points(observation.at("cad_points_m"), base_object);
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
  pcl::VoxelGrid<pcl::PointXYZ> filter;
  filter.setInputCloud(combined);
  filter.setLeafSize(voxel_m, voxel_m, voxel_m);
  auto sampled = pcl::make_shared<Cloud>();
  filter.filter(*sampled);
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
                             double max_rotation_deg, bool fuse, double voxel_m, double correspondence_m)
{
  auto report = CheckPoseConsistency(reports, max_position_m, max_rotation_deg);
  if (fuse) return FusePoseViews(std::move(report), voxel_m, correspondence_m);
  return {std::move(report), {}, {}};
}
}
