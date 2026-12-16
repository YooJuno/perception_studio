#include "camera_box_support.hpp"
#include "session_labels.hpp"

#include <Eigen/Geometry>
#include <algorithm>
#include <chrono>
#include <fstream>
#include <lidar_viewer/data_io.hpp>
#include <lidar_viewer/platform.hpp>
#include <lidar_viewer/settings_io.hpp>
#include <locale>
#include <stdexcept>
#include <utility>

namespace perception {
namespace {
namespace fs = std::filesystem;

template<class OnReturn>
void VisitBoxReturns(const ReviewBox& box, const std::vector<KittiPoint>& points, OnReturn&& visitor)
{
  if (!ValidReviewBox(box)) return;
  const Eigen::Map<const Eigen::Vector3d> center(box.center.data());
  const Eigen::Vector3d half_size = .5*Eigen::Map<const Eigen::Vector3d>(box.size.data());
  const auto q = ReviewBoxOrientation(box);
  const auto rotation = Eigen::Quaterniond(q[3],q[0],q[1],q[2]).normalized().toRotationMatrix();
  const Eigen::Vector3d extent = rotation.cwiseAbs()*half_size;
  for (const auto& point : points) {
    const Eigen::Vector3d delta = Eigen::Vector3d(point.x,point.y,point.z)-center;
    if (!(delta.cwiseAbs().array() <= extent.array()).all()) continue;
    const Eigen::Vector3d local = rotation.transpose()*delta;
    if ((local.cwiseAbs().array() <= half_size.array()).all()) visitor(local,point.intensity);
  }
}
}

std::size_t CountLidarPointsInReviewBox(const ReviewBox& box, const std::vector<KittiPoint>& points)
{
  std::size_t count = 0;
  VisitBoxReturns(box,points,[&](const Eigen::Vector3d&, float) { ++count; });
  return count;
}

std::vector<std::size_t> CameraViewsOfReviewBox(const SessionFrame& frame, const ReviewBox& box)
{
  std::vector<std::pair<double,std::size_t>> projected_views;
  for (std::size_t index = 0; index < frame.cameras.size(); ++index) {
    const auto& camera = frame.cameras[index];
    if (!camera.geometry) continue;
    const auto projected = ProjectReviewBox(box,{camera,*camera.geometry,"session_calibration"});
    if (!projected || projected->edges.empty()) continue;
    const auto& [left,top,right,bottom] = projected->bounds;
    const auto [width,height] = camera.geometry->image_size;
    if (width <= 0 || height <= 0) continue;
    const auto visible_width = std::min(right,double(width)) - std::max(left,0.);
    const auto visible_height = std::min(bottom,double(height)) - std::max(top,0.);
    if (visible_width > 0. && visible_height > 0.) {
      const auto coverage = visible_width * visible_height / (double(width) * height);
      projected_views.emplace_back(coverage,index);
    }
  }
  std::stable_sort(projected_views.begin(),projected_views.end(),[](const auto& a, const auto& b) {
    return a.first > b.first;
  });
  std::vector<std::size_t> views;
  views.reserve(projected_views.size());
  for (const auto& view : projected_views) views.push_back(view.second);
  return views;
}

fs::path ExportReviewBoxCrop(const fs::path& output, const SessionFrame& frame, const ReviewBox& box,
                             const std::vector<KittiPoint>& points, std::string_view camera,
                             std::string_view annotation, std::optional<double> confidence)
{
  if (output.empty()) throw std::runtime_error("The object export folder is unavailable.");
  std::vector<std::array<float,4>> crop;
  VisitBoxReturns(box,points,[&](const Eigen::Vector3d& local, float intensity) {
    crop.push_back({float(local.x()),float(local.y()),float(local.z()),intensity});
  });
  if (crop.empty()) throw std::runtime_error("This box contains no LiDAR returns.");
  fs::create_directories(output);
  const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
  const auto id = "object-" + std::to_string(stamp) + "-" + std::to_string(lidar_viewer::ProcessId());
  const auto staging = output / ("." + id + ".pending");
  if (!fs::create_directory(staging)) throw std::runtime_error("Cannot create a separate object export folder.");
  try {
    std::ofstream cloud(staging / "points.pcd",std::ios::binary);
    cloud.exceptions(std::ios::failbit | std::ios::badbit);
    cloud.imbue(std::locale::classic());
    cloud << "VERSION .7\nFIELDS x y z intensity\nSIZE 4 4 4 4\nTYPE F F F F\nCOUNT 1 1 1 1\n"
          << "WIDTH " << crop.size() << "\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS " << crop.size()
          << "\nDATA binary\n";
    for (const auto& point : crop)
      cloud.write(reinterpret_cast<const char*>(point.data()),sizeof(float)*point.size());
    cloud.close();
    nlohmann::json document{{"type","ReviewedObjectCrop"},{"schema_version",1},{"dataset",frame.dataset},
      {"scene",frame.scene},{"frame",frame.token},{"camera",camera},{"source_scan",frame.scan.u8string()},
      {"timestamp_domain",frame.timestamp_domain},{"object_id",box.id},{"label",box.label},{"annotation",annotation},
      {"coordinate_frame","box_local"},{"units","meters"},{"lidar_center_m",box.center},{"box_size_m",box.size},
      {"lidar_from_box_orientation_xyzw",ReviewBoxOrientation(box)},{"point_count",crop.size()},{"cloud","points.pcd"}};
    if (frame.timestamp_ns) document["timestamp_ns"] = *frame.timestamp_ns;
    if (frame.world_from_lidar) document["world_from_lidar"] = *frame.world_from_lidar;
    if (confidence) document["confidence"] = *confidence;
    lidar_viewer::settings::AtomicWriteText(staging / "object.json",document.dump(2)+"\n");
    const auto destination = output / id;
    fs::rename(staging,destination);
    return destination;
  } catch (...) {
    std::error_code ignored;
    fs::remove_all(staging,ignored);
    throw;
  }
}
}
