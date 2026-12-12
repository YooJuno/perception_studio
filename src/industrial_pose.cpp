#include "industrial_segmentation.hpp"
#include "lidar_viewer/data_io.hpp"

#include <assimp/Importer.hpp>
#include <assimp/postprocess.h>
#include <assimp/scene.h>

#include <opencv2/imgcodecs.hpp>
#include <pcl/common/centroid.h>
#include <pcl/common/transforms.h>
#include <pcl/features/fpfh.h>
#include <pcl/features/normal_3d.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/kdtree/kdtree_flann.h>
#include <pcl/registration/icp.h>
#include <pcl/registration/sample_consensus_prerejective.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iterator>
#include <random>
#include <stdexcept>

namespace perception::industrial {
namespace {
using Cloud = pcl::PointCloud<pcl::PointXYZ>;
using Feature = pcl::PointCloud<pcl::FPFHSignature33>;
constexpr std::size_t kMinPoints = 35;

Cloud::Ptr LoadPoints(const std::filesystem::path& path, double scale, bool sample_surface)
{
  auto result = pcl::make_shared<Cloud>();
  const auto extension = path.extension().u8string();
  if (extension == ".pcd") {
    FrameHandle frame{path, InputFormat::Pcd};
    const auto data = LoadFramePoints(frame);
    result->reserve(data.points.size());
    for (const auto& point : data.points) {
      result->emplace_back(point.x * scale, point.y * scale, point.z * scale);
    }
  } else if (extension == ".ply") {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("Cannot open PLY " + path.u8string());
    const std::vector<char> bytes(std::istreambuf_iterator<char>{file}, {});
    Assimp::Importer importer;
    const auto* scene = importer.ReadFileFromMemory(bytes.data(), bytes.size(), aiProcess_Triangulate, "ply");
    if (!scene || !scene->HasMeshes()) throw std::runtime_error("Cannot read PLY " + path.u8string());

    struct Triangle { Eigen::Vector3f a, b, c; };
    std::vector<Triangle> faces;
    std::vector<double> areas;
    for (unsigned mesh_index = 0; mesh_index < scene->mNumMeshes; ++mesh_index) {
      const auto& mesh = *scene->mMeshes[mesh_index];
      const auto vertex = [&](unsigned i) -> Eigen::Vector3f {
        const auto& point = mesh.mVertices[i];
        return static_cast<float>(scale) * Eigen::Vector3f(point.x, point.y, point.z);
      };
      for (unsigned i = 0; i < mesh.mNumVertices; ++i) {
        const auto point = vertex(i);
        result->emplace_back(point.x(), point.y(), point.z());
      }
      if (!sample_surface) continue;
      for (unsigned i = 0; i < mesh.mNumFaces; ++i) {
        const auto& face = mesh.mFaces[i];
        if (face.mNumIndices != 3) continue;
        if (*std::max_element(face.mIndices, face.mIndices + 3) >= mesh.mNumVertices) {
          throw std::runtime_error("CAD mesh contains an invalid vertex index");
        }
        Triangle triangle{vertex(face.mIndices[0]), vertex(face.mIndices[1]), vertex(face.mIndices[2])};
        const double area = (triangle.b - triangle.a).cross(triangle.c - triangle.a).norm();
        if (std::isfinite(area) && area > 0) {
          faces.push_back(triangle);
          areas.push_back(area);
        }
      }
    }
    if (!faces.empty()) {
      std::mt19937 random(42);
      std::discrete_distribution<std::size_t> triangle(areas.begin(), areas.end());
      std::uniform_real_distribution<float> uniform(0, 1);
      auto sampled = pcl::make_shared<Cloud>();
      sampled->reserve(40000);
      for (int i = 0; i < 40000; ++i) {
        const auto& face = faces[triangle(random)];
        const auto u = std::sqrt(uniform(random)), v = uniform(random);
        const Eigen::Vector3f point = (1-u)*face.a + u*(1-v)*face.b + u*v*face.c;
        sampled->emplace_back(point.x(), point.y(), point.z());
      }
      result = std::move(sampled);
    }
  } else {
    throw std::runtime_error("Choose a PLY mesh, PLY cloud, or PCD cloud");
  }
  auto& points = result->points;
  points.erase(std::remove_if(points.begin(), points.end(), [](const auto& point) {
    return !point.getVector3fMap().allFinite();
  }), points.end());
  result->width = static_cast<std::uint32_t>(points.size());
  result->height = 1;
  result->is_dense = true;
  return result;
}

Cloud::Ptr DecodeDepth(const DepthInput& input, const cv::Mat& mask)
{
  if (mask.type() != CV_8UC1 || input.metres.size() != mask.size()) {
    throw std::runtime_error("Use a registered mask of the same size as the depth image");
  }
  auto result = pcl::make_shared<Cloud>();
  for (int row = 0; row < input.metres.rows; ++row) {
    const auto* metric = input.metres.ptr<float>(row);
    const auto* selected = mask.ptr<unsigned char>(row);
    for (int col = 0; col < input.metres.cols; ++col) {
      const float z = metric[col];
      if (!selected[col] || z <= 0) continue;
      const Eigen::Vector3f xyz = z * (input.pixel_to_ray * Eigen::Vector3f(col, row, 1));
      if (xyz.allFinite()) result->emplace_back(xyz.x(), xyz.y(), xyz.z());
    }
  }
  return result;
}

Cloud::Ptr Downsample(const Cloud::ConstPtr& cloud, float voxel)
{
  pcl::VoxelGrid<pcl::PointXYZ> filter;
  filter.setInputCloud(cloud);
  filter.setLeafSize(voxel, voxel, voxel);
  auto output = pcl::make_shared<Cloud>();
  filter.filter(*output);
  return output;
}

Feature::Ptr Describe(const Cloud::ConstPtr& points, float voxel, bool model)
{
  auto normals = pcl::make_shared<pcl::PointCloud<pcl::Normal>>();
  pcl::NormalEstimation<pcl::PointXYZ, pcl::Normal> estimate;
  estimate.setInputCloud(points);
  estimate.setRadiusSearch(voxel * 3.f);
  estimate.setViewPoint(0, 0, 0);
  estimate.compute(*normals);
  if (model) {
    Eigen::Vector4f center;
    pcl::compute3DCentroid(*points, center);
    for (std::size_t i = 0; i < normals->size(); ++i) {
      auto normal = (*normals)[i].getNormalVector3fMap();
      if (normal.dot((*points)[i].getVector3fMap() - center.head<3>()) < 0) normal *= -1;
    }
  }
  pcl::FPFHEstimation<pcl::PointXYZ, pcl::Normal, pcl::FPFHSignature33> descriptor;
  descriptor.setInputCloud(points);
  descriptor.setInputNormals(normals);
  descriptor.setRadiusSearch(voxel * 6.f);
  auto result = pcl::make_shared<Feature>();
  descriptor.compute(*result);
  return result;
}

std::optional<Eigen::Matrix4f> RegisterCoarse(const Cloud::ConstPtr& observed, const Cloud::ConstPtr& model, float voxel)
{
  const auto source = Describe(observed, voxel, false), target = Describe(model, voxel, true);
  pcl::SampleConsensusPrerejective<pcl::PointXYZ, pcl::PointXYZ, pcl::FPFHSignature33> aligner;
  aligner.setInputSource(observed);
  aligner.setSourceFeatures(source);
  aligner.setInputTarget(model);
  aligner.setTargetFeatures(target);
  aligner.setMaximumIterations(12000);
  aligner.setNumberOfSamples(3);
  aligner.setCorrespondenceRandomness(5);
  aligner.setSimilarityThreshold(.82f);
  aligner.setMaxCorrespondenceDistance(voxel * 2.5f);
  aligner.setInlierFraction(.42f);
  Cloud aligned;
  aligner.align(aligned);
  if (!aligner.hasConverged()) return std::nullopt;
  return aligner.getFinalTransformation();
}

std::vector<Vec3> Preview(const Cloud& points)
{
  std::vector<Vec3> output;
  const auto stride = std::max<std::size_t>(1, (points.size() + 5999) / 6000);
  for (std::size_t i = 0; i < points.size(); i += stride) output.push_back({points[i].x, points[i].y, points[i].z});
  return output;
}

ObjectFit FitCloud(const Json& config, const std::filesystem::path& root, const Cloud::Ptr& observed)
{
  const auto model_scale = Positive(config.at("model_scale_m"), "model_scale_m");
  const auto model_path = Asset(root, config.at("model"));
  const auto model = LoadPoints(model_path, model_scale, true);
  const auto coarse_voxel = static_cast<float>(Positive(config.value("voxel_m", Json(.003)), "voxel_m"));
  const auto correspondence = static_cast<float>(Positive(
    config.value("correspondence_m", Json(coarse_voxel * 2)), "correspondence_m"));
  const auto min_overlap = Positive(config.value("min_overlap", Json(.65)), "min_overlap");
  if (min_overlap > 1 || !std::isfinite(coarse_voxel) || !std::isfinite(correspondence) ||
      coarse_voxel < .00005f || correspondence < .00005f) {
    throw std::runtime_error("Use a positive voxel and correspondence distance of at least 0.05 mm and overlap up to one");
  }
  const auto scan = Downsample(observed, coarse_voxel);
  const auto cad = Downsample(model, coarse_voxel);
  if (scan->size() < kMinPoints || cad->size() < kMinPoints) {
    throw std::runtime_error("Too few object or CAD points at the requested voxel size");
  }
  std::optional<Eigen::Matrix4f> init;
  if (config.contains("T_camera_object_initial")) {
    init = ReadPose(config.at("T_camera_object_initial"), "T_camera_object_initial").inverse().matrix().cast<float>();
  } else {
    init = RegisterCoarse(scan, cad, coarse_voxel);
  }
  Result result;
  result.observed = Preview(*observed);
  Json quality{{"model", model_path.filename().u8string()}, {"observed_points", observed->size()},
               {"model_points", model->size()}, {"voxel_m", coarse_voxel}, {"correspondence_m", correspondence},
               {"min_overlap", min_overlap}, {"accepted", false}};
  if (!init || !init->allFinite()) {
    quality["status"] = "no_initial_match";
    result.report["object"] = std::move(quality);
    return {Pose::Identity(), false, std::move(result)};
  }

  const auto fine_scan = Downsample(observed, coarse_voxel / 2);
  const auto fine_cad = Downsample(model, coarse_voxel / 2);
  pcl::IterativeClosestPoint<pcl::PointXYZ, pcl::PointXYZ> icp;
  icp.setInputSource(fine_scan);
  icp.setInputTarget(fine_cad);
  icp.setMaximumIterations(60);
  icp.setMaxCorrespondenceDistance(correspondence);
  icp.setTransformationEpsilon(1e-10);
  Cloud transformed;
  icp.align(transformed, *init);
  const double max_squared = static_cast<double>(correspondence) * correspondence;
  pcl::KdTreeFLANN<pcl::PointXYZ> nearest;
  nearest.setInputCloud(fine_cad);
  pcl::Indices indices(1);
  std::vector<float> distances(1);
  std::size_t matched = 0;
  double squared_error = 0;
  for (const auto& point : transformed) {
    if (nearest.nearestKSearch(point, 1, indices, distances) && distances[0] <= max_squared) {
      ++matched;
      squared_error += distances[0];
    }
  }
  const double overlap = static_cast<double>(matched) / fine_scan->size();
  quality["overlap"] = overlap;
  if (matched) quality["inlier_rmse_m"] = std::sqrt(squared_error / matched);
  const Eigen::Matrix4d transform = icp.getFinalTransformation().inverse().cast<double>();
  const bool accepted = icp.hasConverged() && overlap >= min_overlap && transform.allFinite();
  quality["accepted"] = accepted;
  quality["status"] = accepted ? "registered" : "low_fit";
  Pose camera_from_object = Pose::Identity();
  if (transform.allFinite()) {
    camera_from_object.linear() =
        Eigen::Quaterniond(transform.topLeftCorner<3,3>()).normalized().toRotationMatrix();
    camera_from_object.translation() = transform.topRightCorner<3,1>();
    Cloud aligned_model;
    const Eigen::Matrix4f camera_matrix = camera_from_object.matrix().cast<float>();
    pcl::transformPointCloud(*model, aligned_model, camera_matrix);
    result.aligned_model = Preview(aligned_model);
    quality["T_camera_object"] = WritePose(camera_from_object);
  }
  result.report["object"] = std::move(quality);
  return {camera_from_object, accepted, std::move(result)};
}
}

ObjectFit FitDepthObject(const Json& config, const std::filesystem::path& root, const DepthInput& depth,
                         const cv::Mat& mask)
{
  auto fit = FitCloud(config, root, DecodeDepth(depth, mask));
  RecordObservation(fit.result, config, root, depth, mask);
  return fit;
}

void RecordObservation(Result& result, const Json& config, const std::filesystem::path& root,
                       const DepthInput& depth, const cv::Mat& mask)
{
  const auto observed = DecodeDepth(depth, mask);
  const auto sampled = Downsample(observed, .001f);
  Json points = Json::array();
  const auto stride = std::max<std::size_t>(1, (sampled->size() + 199999) / 200000);
  for (std::size_t i = 0; i < sampled->size(); i += stride) {
    const auto& point = sampled->at(i);
    points.push_back({point.x, point.y, point.z});
  }
  auto& observation = result.report["observation"];
  observation = {{"frame", "camera"}, {"points_m", std::move(points)}, {"voxel_m", .001},
                 {"stride", stride}, {"raw_points", observed->size()},
                 {"depth", Asset(root, config.at("depth")).u8string()},
                 {"model", Asset(root, config.at("model")).u8string()},
                 {"model_scale_m", config.at("model_scale_m")},
                 {"mask_source", config.contains("mask") ? "annotated_or_supplied" : "selected_automatic_mask"}};
  if (config.contains("mask")) observation["mask"] = Asset(root, config.at("mask")).u8string();
  observation["camera_matrix"] = config.at("camera_matrix");
  observation["depth_scale_m"] = config.at("depth_scale_m");
  // Keep a fixed surface sample in CAD coordinates so saved reports remain self-contained.
  const auto cad = LoadPoints(Asset(root, config.at("model")),
                              Positive(config.at("model_scale_m"), "model_scale_m"), true);
  Json surface = Json::array();
  for (const auto& point : *cad) surface.push_back({point.x, point.y, point.z});
  observation["cad_points_m"] = std::move(surface);
}

ObjectFit ShowDepthPose(const Json& config, const std::filesystem::path& root, const DepthInput& depth,
                        const cv::Mat& mask, const Pose& pose)
{
  const auto model_path = Asset(root, config.at("model"));
  const auto model = LoadPoints(model_path, Positive(config.at("model_scale_m"), "model_scale_m"), true);
  const auto observed = DecodeDepth(depth, mask);
  Cloud transformed;
  const Eigen::Matrix4f camera_from_object = pose.matrix().cast<float>();
  pcl::transformPointCloud(*model, transformed, camera_from_object);
  Result result{{{"object", {{"model", model_path.filename().u8string()}, {"status", "external_pose"},
                              {"T_camera_object", WritePose(pose)}}}}, Preview(*observed), Preview(transformed)};
  RecordObservation(result, config, root, depth, mask);
  return {pose, false, std::move(result)};
}

ObjectFit FitObject(const Json& config, const std::filesystem::path& root)
{
  if (config.contains("point_cloud")) {
    const auto scale = Positive(config.value("point_scale_m", Json(1.)), "point_scale_m");
    return FitCloud(config, root, LoadPoints(Asset(root, config.at("point_cloud")), scale, false));
  }
  const auto mask = ReadImage(Asset(root, config.at("mask")), cv::IMREAD_GRAYSCALE);
  return FitDepthObject(config, root, ReadDepth(config, root), mask);
}
}
