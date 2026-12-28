#include "driving_cloud_view.hpp"

#include "lidar_viewer/config.hpp"

#include <chrono>
#include <cmath>
#include <stdexcept>
#include <unordered_map>

namespace perception {
namespace {
namespace algorithms = lidar_viewer::algorithms;
using Clock = std::chrono::steady_clock;
constexpr const char* GroundMethods[]{"Fast grid", "GSeg3D", "Patchwork++", "FugSeg", "Grid",
                                      "RANSAC", "Patchwork (classic)", "LineFit", "TerraSeg Small"};
constexpr const char* GroundModes[]{"fast_grid", "gseg3d", "patchworkpp", "fugseg", "grid",
                                    "ransac", "patchwork_classic", "linefit", "terraseg"};
constexpr int TerraSegMethod = static_cast<int>(std::size(GroundMethods)) - 1;

std::array<float, 4> PointKey(const KittiPoint& point)
{
  return {point.x, point.y, point.z, point.intensity};
}

struct PointHash {
  std::size_t operator()(const std::array<float, 4>& point) const
  {
    std::size_t hash = 0;
    for (const auto value : point)
      hash ^= std::hash<float>{}(value) + 0x9e3779b9u + (hash << 6) + (hash >> 2);
    return hash;
  }
};

// Studio's segmenters return original points in two partitions. Recover source
// indices without changing intensity or assuming the input has unique returns.
std::vector<unsigned char> GroundMask(const std::vector<KittiPoint>& points,
                                      const std::vector<KittiPoint>& terrain)
{
  std::unordered_map<std::array<float, 4>, std::size_t, PointHash> counts;
  counts.reserve(terrain.size());
  for (const auto& point : terrain) ++counts[PointKey(point)];
  std::vector<unsigned char> mask(points.size());
  for (std::size_t i = 0; i < points.size(); ++i) {
    const auto found = counts.find(PointKey(points[i]));
    if (found == counts.end()) continue;
    mask[i] = 1;
    if (--found->second == 0) counts.erase(found);
  }
  if (!counts.empty()) throw std::runtime_error("Ground segmentation returned points outside this scan");
  return mask;
}
}

const DrivingCloudView::ScanAnalysis* DrivingCloudView::Analysis() const
{
  return analysis_ && analysis_->revision == analysis_revision_ ? &*analysis_ : nullptr;
}

void DrivingCloudView::InvalidateAnalysis()
{
  ++analysis_revision_;
  analysis_.reset();
}

void DrivingCloudView::PollAnalysis()
{
  if (!analysis_job_.valid() || analysis_job_.wait_for(std::chrono::seconds(0)) != std::future_status::ready) return;
  auto result = analysis_job_.get();
  if (result.revision == analysis_revision_) analysis_ = std::move(result);
}

void DrivingCloudView::UpdateAnalysis(double ground)
{
  if (analysis_ground_ != ground) {
    analysis_ground_ = ground;
    InvalidateAnalysis();
  }
  if ((ground_mode_ == AllPoints && !clustering_.enabled) || !source_ || Analysis() || analysis_job_.valid()) return;
  auto ground_params = ground_params_;
  ground_params.enabled = true;
  ground_params.mode = GroundModes[ground_method_];
  ground_params.gseg3d_ground_height_m = static_cast<float>(ground) + ground_offset_;
  ground_params.sensor_height_m = std::clamp(static_cast<float>(ego_(2, 3)) -
                                             ground_params.gseg3d_ground_height_m, .05f, 20.f);
  // A request is self-contained even during seeks and fast playback.
  ground_params.sequence_id = analysis_revision_;
  if (ground_method_ == TerraSegMethod && !terraseg_)
    terraseg_ = std::make_shared<lidar_viewer::TerraSeg>(lidar_viewer::ProjectResourcePath("python"));
  auto cluster_params = clustering_;
  cluster_params.mode = cluster_method_ == 0 ? "euclidean_3d" : "euclidean";
  cluster_params.max_tolerance_m = std::max(cluster_params.max_tolerance_m, cluster_params.tolerance_m);
  const auto model = ground_method_ == TerraSegMethod ? terraseg_ : nullptr;
  analysis_job_ = std::async(std::launch::async, [scan = source_, ego = ego_, ground_params, cluster_params, model,
                                                   height_filter = obstacle_height_,
                                                   revision = analysis_revision_] {
    ScanAnalysis result;
    result.revision = revision;
    try {
      std::vector<KittiPoint> points;
      std::vector<std::size_t> indices;
      points.reserve(scan->size());
      indices.reserve(scan->size());
      for (std::size_t i = 0; i < scan->size(); ++i) {
        const auto& p = (*scan)[i];
        if (p.x == 0.f && p.y == 0.f && p.z == 0.f) continue;
        const Eigen::Vector4d q = ego * Eigen::Vector4d(p.x, p.y, p.z, 1.);
        if (!q.allFinite()) continue;
        points.push_back({float(q.x()), float(q.y()), float(q.z()), std::isfinite(p.intensity) ? p.intensity : 0.f});
        indices.push_back(i);
      }
      result.valid_count = points.size();
      const auto start = Clock::now();
      std::vector<unsigned char> ground_mask;
      if (model) {
        double model_ms = 0.;
        const auto classified = model->Segment(points, ground_params.gseg3d_ground_height_m, 0.f,
                                               {float(ego(0,3)), float(ego(1,3)), float(ego(2,3))}, model_ms);
        if (!classified) throw std::runtime_error(model->Status().message);
        ground_mask = GroundMask(points, classified->ground_points);
      } else if (ground_params.mode == "fast_grid") {
        ground_mask = algorithms::ClassifyGroundFastGrid(points, ground_params);
      } else {
        const auto classified = algorithms::RunGroundSegmentation(points, ground_params);
        ground_mask = GroundMask(points, classified.ground_points);
      }
      result.ground_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
      result.ground.resize(scan->size());
      std::vector<KittiPoint> obstacles;
      std::vector<std::size_t> obstacle_indices;
      if (cluster_params.enabled) {
        obstacles.reserve(points.size());
        obstacle_indices.reserve(points.size());
      }
      const float floor = height_filter.GroundZ(float(ego(2, 3)), ground_params.gseg3d_ground_height_m);
      for (std::size_t i = 0; i < points.size(); ++i) {
        result.ground[indices[i]] = ground_mask[i];
        if (ground_mask[i]) ++result.ground_count;
        else if (cluster_params.enabled && (!height_filter.enabled || height_filter.range.Contains(points[i].z - floor))) {
          obstacles.push_back(points[i]);
          obstacle_indices.push_back(indices[i]);
        }
      }
      if (cluster_params.enabled) {
        const auto cluster_start = Clock::now();
        result.clusters = algorithms::RunClustering(obstacles, cluster_params);
        result.cluster_by_point.assign(scan->size(), -1);
        for (std::size_t cluster = 0; cluster < result.clusters.size(); ++cluster)
          for (const auto i : result.clusters[cluster].indices)
            result.cluster_by_point[obstacle_indices.at(i)] = static_cast<int>(cluster);
        result.cluster_ms = std::chrono::duration<double, std::milli>(Clock::now() - cluster_start).count();
      }
    } catch (const std::exception& error) { result.error = error.what(); }
    return result;
  });
}

void DrivingCloudView::DrawGroundControls()
{
  ImGui::TextDisabled("Method");
  ImGui::SetNextItemWidth(-1.f);
  if (ImGui::Combo("##GroundMethod", &ground_method_, GroundMethods, IM_ARRAYSIZE(GroundMethods))) {
    if (terraseg_ && ground_method_ != TerraSegMethod) {
      terraseg_->Cancel();
      terraseg_.reset();
    }
    if (ground_mode_ == AllPoints) ground_mode_ = HighlightGround;
    InvalidateAnalysis();
  }
  ImGui::TextDisabled("Show");
  ImGui::SetNextItemWidth(-1.f);
  ImGui::Combo("##GroundView", &ground_mode_, "All points\0Highlight ground\0Ground only\0Obstacles only\0");
  ImGui::SetItemTooltip("All points shows the unfiltered scan. Clustering still uses obstacles when enabled.");
  bool height_changed = ImGui::Checkbox("Filter obstacle height", &obstacle_height_.enabled);
  if (height_changed && obstacle_height_.enabled) ground_mode_ = AboveGround;
  if (obstacle_height_.enabled) {
    auto range = obstacle_height_.range;
    ImGui::SetNextItemWidth(-1.f);
    if (ImGui::DragFloatRange2("##ObstacleHeight", &range.minimum_m, &range.maximum_m, .02f, 0.f, 50.f,
                               "Min %.2f m", "Max %.2f m", ImGuiSliderFlags_AlwaysClamp) && range.Valid()) {
      obstacle_height_.range = range;
      height_changed = true;
    }
  }
  if (height_changed && clustering_.enabled) InvalidateAnalysis();
  if (ImGui::TreeNode("Ground settings")) {
    bool changed = false;
    const auto tune = [&](const char* key, float& value, float low, float high, const char* format) {
      ImGui::SetNextItemWidth(-1.f);
      changed |= ImGui::SliderFloat(key, &value, low, high, format, ImGuiSliderFlags_AlwaysClamp);
    };
    tune("##GroundOffset", ground_offset_, -3.f, 3.f, "Ground offset %.2f m");
    ImGui::SetItemTooltip("Adjust the estimated ground height in the leveled scene frame.");
    auto& params = ground_params_;
    switch (ground_method_) {
      case 0: case 1:
        tune("##GridCells", params.gseg3d_cell_size_x_m, .2f, 3.f, "XY cell %.2f m");
        params.gseg3d_cell_size_y_m = params.gseg3d_cell_size_x_m;
        tune("##GridInliers", params.gseg3d_ground_inlier_threshold_m, .02f, .6f, "Inlier limit %.2f m");
        if (ground_method_ == 0) tune("##FineCells", params.gseg3d_cuda_cell_size_m, .25f, 2.f, "Fine cell %.2f m");
        else tune("##GridContinuity", params.gseg3d_max_ground_height_deviation_m, .05f, .6f, "Continuity %.2f m");
        break;
      case 2:
        tune("##PatchDistance", params.patchwork_distance_threshold_m, .02f, .5f, "Ground thickness %.2f m");
        tune("##PatchSeeds", params.patchwork_seed_threshold_m, .02f, .5f, "Seed height %.2f m");
        tune("##PatchSlope", params.max_ground_angle_deg, 1.f, 45.f, "Max slope %.0f°");
        break;
      case 3:
        tune("##FugInliers", params.fugseg_inlier_threshold_m, .02f, .5f, "Ground thickness %.2f m");
        tune("##FugBin", params.fugseg_bin_size_m, .25f, 3.f, "Radial bin %.2f m");
        tune("##FugSlope", params.fugseg_max_slope_change_deg, 1.f, 45.f, "Slope change %.0f°");
        tune("##FugGap", params.fugseg_max_gap_m, 1.f, 30.f, "Max radial gap %.1f m");
        break;
      case 4: case 5:
        tune("##GroundCells", params.candidate_grid_cell_m, .1f, 3.f, "Cell size %.2f m");
        tune("##GroundDistance", params.final_distance_threshold_m, .02f, .5f, "Ground thickness %.2f m");
        break;
      case 7:
        tune("##LineFitDistance", params.linefit_distance_threshold_m, .02f, .5f, "Ground thickness %.2f m");
        tune("##LineFitRange", params.linefit_max_range_m, 10.f, 160.f, "Range %.0f m");
        break;
      default: break;
    }
#ifdef LIDAR_VIEWER_HAS_CUDA
    if (ground_method_ == 0 || ground_method_ == 4 || ground_method_ == 5)
      changed |= ImGui::Checkbox("Use CUDA", &params.use_cuda);
#endif
    if (ImGui::SmallButton("Reset ground settings")) {
      ground_offset_ = 0.f;
      ground_params_ = {};
      changed = true;
    }
    if (changed) InvalidateAnalysis();
    ImGui::TreePop();
  }
  if (const auto* analysis = Analysis()) {
    if (!analysis->ground.empty()) {
      ImGui::TextDisabled("Ground %zu / %zu", analysis->ground_count, analysis->valid_count);
      ImGui::TextDisabled("%.0f ms", analysis->ground_ms);
    } else if (!analysis->error.empty()) ImGui::TextWrapped("%s", analysis->error.c_str());
    if (!analysis->error.empty() && analysis->ground.empty() && ImGui::SmallButton("Retry ground segmentation")) {
      if (terraseg_) terraseg_->Cancel();
      terraseg_.reset();
      InvalidateAnalysis();
    }
  } else if (source_ && (ground_mode_ != AllPoints || clustering_.enabled)) {
    ImGui::TextDisabled("Separating ground…");
  }
#if defined(__linux__) && defined(__x86_64__)
  if (ground_method_ == TerraSegMethod && terraseg_ && !terraseg_->Status().configured) {
    ImGui::TextWrapped("TerraSeg weights require acceptance of the non-commercial license.");
    if (ImGui::SmallButton("Copy setup command")) {
      const auto script = lidar_viewer::ProjectResourcePath("tools/setup_terraseg.py").u8string();
      std::string command = "python3 '";
      for (const char c : script) command += c == '\'' ? "'\\''" : std::string(1, c);
      command += "' --accept-noncommercial";
      ImGui::SetClipboardText(command.c_str());
    }
  }
#endif
}

void DrivingCloudView::DrawClusterControls()
{
  if (ImGui::Checkbox("Obstacle clusters", &clustering_.enabled)) InvalidateAnalysis();
  ImGui::SetItemTooltip("Group nearby obstacle points using the selected ground method.");
  if (!clustering_.enabled) return;
  ImGui::SetNextItemWidth(-1.f);
  bool changed = ImGui::Combo("##ClusterMethod", &cluster_method_, "Euclidean 3D\0Projected XY\0");
  if (const auto* analysis = Analysis()) {
    if (!analysis->error.empty()) ImGui::TextWrapped("%s", analysis->error.c_str());
    else ImGui::TextDisabled("%zu clusters · %.0f ms", analysis->clusters.size(), analysis->cluster_ms);
  } else if (source_) ImGui::TextDisabled("Grouping current scan…");
  if (ImGui::TreeNode("Cluster settings")) {
    ImGui::SetNextItemWidth(-1.f);
    changed |= ImGui::SliderFloat("##ClusterDistance", &clustering_.tolerance_m, .10f, 1.50f, "Distance %.2f m",
                                  ImGuiSliderFlags_AlwaysClamp);
    ImGui::SetNextItemWidth(-1.f);
    changed |= ImGui::SliderFloat("##ClusterVertical", &clustering_.max_vertical_gap_m, .1f, 2.5f, "Vertical gap %.2f m",
                                  ImGuiSliderFlags_AlwaysClamp);
    ImGui::SetNextItemWidth(-1.f);
    changed |= ImGui::SliderInt("##ClusterPoints", &clustering_.min_cluster_size, 2, 100, "Min returns %d",
                                ImGuiSliderFlags_AlwaysClamp);
    ImGui::SetNextItemWidth(-1.f);
    changed |= ImGui::SliderFloat("##ClusterHeight", &clustering_.min_height_m, .05f, 1.5f, "Min height %.2f m",
                                 ImGuiSliderFlags_AlwaysClamp);
    ImGui::Checkbox("Cluster colors", &color_clusters_);
    ImGui::Checkbox("Cluster boxes", &show_cluster_boxes_);
    ImGui::TreePop();
  }
  if (changed) InvalidateAnalysis();
}
}
