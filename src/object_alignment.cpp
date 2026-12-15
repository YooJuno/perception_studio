#include "object_alignment.hpp"
#include "stationary_alignment.hpp"

#include <pcl/common/transforms.h>
#include <pcl/kdtree/kdtree_flann.h>
#include <pcl/registration/icp.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <set>
#include <stdexcept>

namespace perception {
namespace {
using Json = nlohmann::json;
using Cloud = pcl::PointCloud<pcl::PointXYZ>;
using Tree = pcl::KdTreeFLANN<pcl::PointXYZ>;
constexpr double kRange = .25;
constexpr double kShift = .2;
constexpr double kAngle = 7.;
constexpr std::size_t kMinPoints = 40;

Cloud::Ptr ReadCrop(const fs::path& folder, const Json& row)
{
  const auto relative = fs::u8path(row.at("cloud").get<std::string>());
  if (relative.has_root_path() || relative.extension() != ".pcd" ||
      relative.parent_path().parent_path() != "objects" || relative.parent_path().filename() == ".." ||
      relative.parent_path().filename() == "." || fs::is_symlink(folder / "objects") ||
      fs::is_symlink(folder / relative.parent_path()) || fs::is_symlink(folder / relative) ||
      !fs::is_regular_file(folder / relative) || fs::file_size(folder / relative) > 8 * 1024 * 1024)
    throw std::runtime_error("Invalid vehicle crop file");
  const auto frame = LoadFramePoints(FrameHandle{folder / relative, InputFormat::Pcd});
  if (frame.points.empty() || frame.points.size() > row.at("points").get<std::size_t>())
    throw std::runtime_error("Invalid vehicle crop size");
  auto cloud = pcl::make_shared<Cloud>();
  cloud->reserve(frame.points.size());
  for (const auto& p : frame.points) {
    if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z) ||
        std::max({std::abs(p.x), std::abs(p.y), std::abs(p.z)}) > 100.f)
      throw std::runtime_error("Invalid object coordinates in vehicle crop");
    cloud->emplace_back(p.x, p.y, p.z);
  }
  return cloud;
}

std::vector<double> Distances(const Cloud& query, const Tree& tree)
{
  std::vector<int> index(1);
  std::vector<float> squared(1);
  std::vector<double> distances;
  distances.reserve(query.size());
  for (const auto& point : query) {
    if (tree.nearestKSearch(point, 1, index, squared) != 1) throw std::runtime_error("Vehicle search failed");
    distances.push_back(std::sqrt(squared[0]));
  }
  return distances;
}

Json Score(const Cloud& held_out, const Cloud::Ptr& model, double radius, std::vector<bool>& matched)
{
  Tree tree;
  tree.setInputCloud(model);
  auto distances = Distances(held_out, tree);
  for (double d : distances) matched.push_back(d <= radius);
  std::sort(distances.begin(), distances.end());
  const auto n = distances.size();
  return {{"matched", std::count(matched.begin(), matched.end(), true)},
          {"median_m", (distances[n / 2] + distances[(n - 1) / 2]) * .5},
          {"p90_m", distances[static_cast<std::size_t>(std::ceil(.9 * n)) - 1]}};
}

double ValidationError(const Cloud& sample, const Tree& tree)
{
  double error = 0.;
  for (double d : Distances(sample, tree)) error += std::min(kRange, d);
  return error / sample.size();
}

Json Matrix(const Eigen::Isometry3d& delta)
{
  Json transform = Json::array();
  for (int i = 0; i < 4; ++i)
    transform.push_back({delta(i,0), delta(i,1), delta(i,2), delta(i,3)});
  return transform;
}

std::string Fit(const Cloud::Ptr& source, const Cloud::Ptr& anchor, const Tree& tree,
                Json& evidence, Cloud& adjusted)
{
  if (source->size() < kMinPoints || anchor->size() < kMinPoints) return "sparse";
  // Every fifth source voxel is reserved for the local acceptance check.
  // The final scan of the track is unavailable here, including during anchor selection.
  auto fit = pcl::make_shared<Cloud>();
  Cloud check;
  for (std::size_t i = 0; i < source->size(); ++i)
    (i % 5 == 0 ? check : *fit).push_back((*source)[i]);
  const auto distances = Distances(*fit, tree);
  const auto close = std::count_if(distances.begin(), distances.end(), [](double value) {return value <= kRange;});
  evidence["fit_support"] = close;
  if (close < 24 || 2 * static_cast<std::size_t>(close) < fit->size()) return "low_overlap";
  pcl::IterativeClosestPoint<pcl::PointXYZ, pcl::PointXYZ> icp;
  icp.setInputSource(fit);
  icp.setInputTarget(anchor);
  icp.setMaximumIterations(40);
  icp.setTransformationEpsilon(1e-9);
  icp.setMaxCorrespondenceDistance(kRange);
  Cloud result;
  icp.align(result);
  const Eigen::Matrix4d raw = icp.getFinalTransformation().cast<double>();
  if (!icp.hasConverged() || !raw.allFinite()) return "not_converged";
  Eigen::Isometry3d delta = Eigen::Isometry3d::Identity();
  delta.linear() = Eigen::Quaterniond(raw.topLeftCorner<3,3>()).normalized().toRotationMatrix();
  delta.translation() = raw.topRightCorner<3,1>();
  const auto angle = Eigen::AngleAxisd(delta.linear()).angle() * 180. / kPi;
  const auto shift = delta.translation().norm();
  evidence["translation_m"] = shift;
  evidence["rotation_deg"] = angle;
  if (shift > kShift || angle > kAngle) return "large_change";
  Cloud moved;
  pcl::transformPointCloud(check, moved, delta.matrix());
  const auto before = ValidationError(check, tree), after = ValidationError(moved, tree);
  evidence["check_points"] = check.size();
  evidence["before_m"] = before;
  evidence["after_m"] = after;
  if (before - after < .002 || after > .95 * before) return "weak_gain";
  pcl::transformPointCloud(*source, adjusted, delta.matrix());
  evidence["anchor_from_crop"] = Matrix(delta);
  return "adjusted";
}

void Append(std::vector<Vec3>& points, const Cloud& scan)
{
  for (const auto& p : scan) points.push_back({p.x, p.y, p.z});
}
}

bool CanAlignVehicle(const Json& track)
{
  if (track.value("source", "detector") != "detector") return false;
  std::size_t measured = 0;
  for (const auto& row : track.at("observations")) {
    if (row.at("status") != "measured") continue;
    const auto& name = row.at("class_name");
    if (name != "car" && name != "truck" && name != "bus") return false;
    ++measured;
  }
  return measured >= 3;
}

ObjectAlignment AlignVehicle(const fs::path& folder, const Json& track, double voxel)
{
  if (!CanAlignVehicle(track) || !std::isfinite(voxel) || voxel < .01 || voxel > .5)
    throw std::runtime_error("Choose a vehicle with at least three measured crops");
  std::vector<const Json*> rows;
  std::set<std::string> frames, files, hashes;
  std::int64_t last{};
  for (const auto& row : track.at("observations")) {
    if (row.at("status") != "measured") continue;
    const auto time = row.at("timestamp_ns").get<std::int64_t>();
    const auto file = fs::u8path(row.at("cloud").get<std::string>());
    if (file.generic_u8string() != file.lexically_normal().generic_u8string() ||
        row.at("evidence") != "observed" || (row.at("state") != "accepted" && row.at("state") != "unreviewed") ||
        (!rows.empty() && (time <= last || row.at("timestamp_domain") != rows.front()->at("timestamp_domain"))) ||
        !frames.insert(row.at("frame").get<std::string>()).second ||
        !files.insert(file.generic_u8string()).second ||
        !hashes.insert(row.at("source_scan_sha256").get<std::string>()).second)
      throw std::runtime_error("Vehicle crops must come from distinct measured scans in chronological order");
    rows.push_back(&row);
    last = time;
  }
  std::set<std::string> anchors;
  for (const auto& row : track.at("observations"))
    if (row.contains("anchors"))
      for (const auto& anchor : row.at("anchors")) anchors.insert(anchor.at("frame").get<std::string>());
  const auto* held = rows.back();
  rows.pop_back();
  std::vector<Cloud::Ptr> scans;
  std::size_t total = 0, best = 0;
  for (std::size_t i = 0; i < rows.size(); ++i) {
    scans.push_back(ReadCrop(folder, *rows[i]));
    total += scans.back()->size();
    if (total > 2'000'000) throw std::runtime_error("Reduce the number of vehicle scans or increase voxel size");
    if (scans[i]->size() > scans[best]->size()) best = i;
  }
  Tree tree;
  tree.setInputCloud(scans[best]);
  auto baseline = pcl::make_shared<Cloud>(), candidate = pcl::make_shared<Cloud>();
  const auto corrections = StationaryCorrections(rows);
  auto stationary = pcl::make_shared<Cloud>(), oriented = pcl::make_shared<Cloud>();
  if (!corrections.empty()) {
    stationary->reserve(total);
    oriented->reserve(total);
  }
  baseline->reserve(total);
  candidate->reserve(total);
  Json decisions = Json::array();
  std::size_t accepted = 0;
  for (std::size_t i = 0; i < rows.size(); ++i) {
    const auto& row = *rows[i];
    Json item{{"frame", row.at("frame")}, {"voxels", scans[i]->size()}};
    if (anchors.count(row.at("frame").get<std::string>())) item["interpolation_anchor"] = true;
    Cloud aligned;
    const std::string status = i == best ? "anchor" : row.at("state") == "accepted" ? "reviewed" :
        Fit(scans[i], scans[best], tree, item, aligned);
    item["status"] = status;
    if (status == "adjusted") ++accepted;
    *baseline += *scans[i];
    *candidate += status == "adjusted" ? aligned : *scans[i];
    if (!corrections.empty()) {
      if (row.at("state") == "accepted") {
        *stationary += *scans[i];
        *oriented += *scans[i];
      } else {
        Cloud moved;
        pcl::transformPointCloud(*scans[i], moved, corrections[i].matrix());
        *stationary += moved;
        item["stationary_from_crop"] = Matrix(corrections[i]);
        auto rotation_only = corrections[i];
        rotation_only.translation().setZero();
        pcl::transformPointCloud(*scans[i], moved, rotation_only.matrix());
        *oriented += moved;
        item["oriented_from_crop"] = Matrix(rotation_only);
      }
    }
    decisions.push_back(std::move(item));
  }
  const auto test = ReadCrop(folder, *held);
  ObjectAlignment result;
  result.report = {{"scene", track.at("scene")}, {"profile", track.at("profile")}, {"track_id", track.at("track_id")},
                   {"anchor", rows[best]->at("frame")}, {"held_out", held->at("frame")},
                   {"reference_voxels", test->size()}, {"radius_m", 2 * voxel}, {"adjusted_scans", accepted},
                   {"original", Score(*test, baseline, 2 * voxel, result.before)},
                   {"adjusted", Score(*test, candidate, 2 * voxel, result.after)}, {"scans", std::move(decisions)}};
  Append(result.original, *baseline);
  Append(result.adjusted, *candidate);
  if (!stationary->empty()) {
    result.report["stationary"] = Score(*test, stationary, 2 * voxel, result.consensus);
    result.report["oriented"] = Score(*test, oriented, 2 * voxel, result.rotation_only);
    Append(result.stationary, *stationary);
    Append(result.oriented, *oriented);
  }
  Append(result.held_out, *test);
  return result;
}

int CheckObjectAlignment(const fs::path& folder)
{
  const auto file = folder / "objects/index.json";
  if (fs::file_size(file) > 32 * 1024 * 1024) throw std::runtime_error("Object index exceeds 32 MB");
  const auto index = Json::parse(std::ifstream(file));
  if (index.at("type") != "ObjectClouds" || index.at("schema_version") != 1 ||
      index.at("frame_id") != "object" || index.at("units") != "meters" || !index.at("tracks").is_array())
    throw std::runtime_error("Expected a metric ObjectClouds index");
  Json results = Json::array();
  for (const auto& track : index.at("tracks"))
    if (CanAlignVehicle(track)) results.push_back(AlignVehicle(folder, track, index.at("voxel_m").get<double>()).report);
  std::cout << Json{{"type", "VehicleAlignment"}, {"schema_version", 1}, {"tracks", std::move(results)}}.dump(2) << '\n';
  return 0;
}
}
