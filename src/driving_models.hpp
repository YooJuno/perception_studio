#pragma once

#include <array>
#include <optional>
#include <stdexcept>

namespace perception {

// A run keeps its stable model ID for cache keys, reports and older recordings.
// The controls edit one component at a time, then resolve back to a runnable ID.
enum class DrivingCameraModel { YoloX, NanoDet, LidarOnly, Frustum, MaskFrustum, TransFusion,
                                AdaptiveMini, VehicleMini, OfflineMini, TwoSweepMini, DetailMini, PedestrianSweeps,
                                PedestrianMasks, MobiusTemporal, NanoTemporal, TransFusionOnly, TransFusionNano,
                                TransFusionTemporal, TransFusionNanoTemporal,
                                YoloXFlow, YoloXFusionSort, NanoFlow, NanoFusionSort,
                                YoloTransFusionFlow, YoloTransFusionFusionSort, NanoTransFusionFlow, NanoTransFusionFusionSort };
enum class CameraDetector { YoloX, NanoDet, Off };
enum class LidarDetector { CenterPoint, TransFusion };
enum class FusionMethod { Standard, Temporal, PedestrianSweeps, PedestrianMasks, Frustum, MaskFrustum,
                          AdaptiveMini, VehicleMini, OfflineMini, TwoSweepMini, DetailMini };

enum class VisionTracking { Motion3D, Flow, FusionSort };

struct DrivingPipeline {
  CameraDetector camera;
  LidarDetector lidar;
  FusionMethod fusion;
  VisionTracking vision = VisionTracking::Motion3D;
};

constexpr bool UsesTwoSweeps(DrivingCameraModel model)
{
  return model == DrivingCameraModel::TwoSweepMini || model == DrivingCameraModel::DetailMini;
}

constexpr bool OfflineOnly(DrivingCameraModel model)
{
  return model == DrivingCameraModel::OfflineMini || UsesTwoSweeps(model);
}

struct DrivingModelInfo {
  DrivingCameraModel model;
  DrivingPipeline pipeline;
  const char* id;
  const char* label;
};

namespace driving_models {
using M = DrivingCameraModel;
using C = CameraDetector;
using L = LidarDetector;
using F = FusionMethod;
inline constexpr DrivingModelInfo catalog[]{
  {M::LidarOnly, {C::Off, L::CenterPoint, F::Standard},
   "none", "CenterPoint only"},
  {M::YoloX, {C::YoloX, L::CenterPoint, F::Standard},
   "yolox_s", "YOLOX-s + CenterPoint"},
  {M::MobiusTemporal, {C::YoloX, L::CenterPoint, F::Temporal},
   "mobius_temporal", "Möbius temporal fusion"},
  {M::NanoDet, {C::NanoDet, L::CenterPoint, F::Standard},
   "nanodet", "NanoDet + CenterPoint"},
  {M::PedestrianSweeps, {C::YoloX, L::CenterPoint, F::PedestrianSweeps},
   "temporal_yolox_s", "Fused + pedestrian sweeps"},
  {M::PedestrianMasks, {C::YoloX, L::CenterPoint, F::PedestrianMasks},
   "rfdetr_causal", "Fusion + RF-DETR pedestrian masks"},
  {M::Frustum, {C::YoloX, L::CenterPoint, F::Frustum},
   "yolox_frustum", "Fused + LiDAR frustums"},
  {M::MaskFrustum, {C::YoloX, L::CenterPoint, F::MaskFrustum},
   "yolox_mask_frustum", "Fused + masked frustums"},
  {M::AdaptiveMini, {C::YoloX, L::CenterPoint, F::AdaptiveMini},
   "adaptive_mini", "Adaptive fusion (Mini)"},
  {M::VehicleMini, {C::YoloX, L::CenterPoint, F::VehicleMini},
   "adaptive_vehicle_mini", "Vehicle re-ID (Mini)"},
  {M::OfflineMini, {C::YoloX, L::CenterPoint, F::OfflineMini},
   "offline_mini", "Offline fusion (Mini)"},
  {M::TwoSweepMini, {C::YoloX, L::CenterPoint, F::TwoSweepMini},
   "two_sweep_mini", "Two-scan offline (Mini)"},
  {M::DetailMini, {C::YoloX, L::CenterPoint, F::DetailMini},
   "detail_mini", "Two-scan + detail (Mini)"},
  {M::TransFusion, {C::YoloX, L::TransFusion, F::Standard},
   "transfusion_yolox_s", "YOLOX-s + TransFusion"},
  {M::NanoTemporal, {C::NanoDet, L::CenterPoint, F::Temporal},
   "mobius_nanodet", "NanoDet + CenterPoint · temporal"},
  {M::TransFusionOnly, {C::Off, L::TransFusion, F::Standard},
   "transfusion_only", "TransFusion only"},
  {M::TransFusionNano, {C::NanoDet, L::TransFusion, F::Standard},
   "transfusion_nanodet", "NanoDet + TransFusion"},
  {M::TransFusionTemporal, {C::YoloX, L::TransFusion, F::Temporal},
   "mobius_transfusion", "YOLOX-s + TransFusion · temporal"},
  {M::TransFusionNanoTemporal, {C::NanoDet, L::TransFusion, F::Temporal},
   "mobius_transfusion_nanodet", "NanoDet + TransFusion · temporal"},
  {M::YoloXFlow, {C::YoloX, L::CenterPoint, F::Standard, VisionTracking::Flow},
   "yolox_s_flow", "YOLOX-s + CenterPoint · Optical flow"},
  {M::YoloXFusionSort, {C::YoloX, L::CenterPoint, F::Standard, VisionTracking::FusionSort},
   "yolox_s_fusion_sort", "YOLOX-s + CenterPoint · FusionSORT cues"},
  {M::NanoFlow, {C::NanoDet, L::CenterPoint, F::Standard, VisionTracking::Flow},
   "nanodet_flow", "NanoDet + CenterPoint · Optical flow"},
  {M::NanoFusionSort, {C::NanoDet, L::CenterPoint, F::Standard, VisionTracking::FusionSort},
   "nanodet_fusion_sort", "NanoDet + CenterPoint · FusionSORT cues"},
  {M::YoloTransFusionFlow, {C::YoloX, L::TransFusion, F::Standard, VisionTracking::Flow},
   "transfusion_yolox_s_flow", "YOLOX-s + TransFusion · Optical flow"},
  {M::YoloTransFusionFusionSort, {C::YoloX, L::TransFusion, F::Standard, VisionTracking::FusionSort},
   "transfusion_yolox_s_fusion_sort", "YOLOX-s + TransFusion · FusionSORT cues"},
  {M::NanoTransFusionFlow, {C::NanoDet, L::TransFusion, F::Standard, VisionTracking::Flow},
   "transfusion_nanodet_flow", "NanoDet + TransFusion · Optical flow"},
  {M::NanoTransFusionFusionSort, {C::NanoDet, L::TransFusion, F::Standard, VisionTracking::FusionSort},
   "transfusion_nanodet_fusion_sort", "NanoDet + TransFusion · FusionSORT cues"},
};
}

inline constexpr auto DrivingModels = [] {
  std::array<DrivingCameraModel, std::size(driving_models::catalog)> models{};
  for (std::size_t i = 0; i < models.size(); ++i) models[i] = driving_models::catalog[i].model;
  return models;
}();

constexpr const DrivingModelInfo& ModelInfo(DrivingCameraModel model)
{
  for (const auto& info : driving_models::catalog)
    if (info.model == model) return info;
  throw std::invalid_argument("Unknown driving model");
}

constexpr DrivingPipeline PipelineFor(DrivingCameraModel model) { return ModelInfo(model).pipeline; }
constexpr const char* DrivingCameraModelID(DrivingCameraModel model) { return ModelInfo(model).id; }
constexpr const char* DrivingCameraModelLabel(DrivingCameraModel model) { return ModelInfo(model).label; }

constexpr std::optional<DrivingCameraModel> ResolvePipeline(DrivingPipeline choice)
{
  for (const auto& info : driving_models::catalog) {
    const auto& candidate = info.pipeline;
    if (candidate.camera == choice.camera && candidate.lidar == choice.lidar && candidate.fusion == choice.fusion &&
        candidate.vision == choice.vision)
      return info.model;
  }
  return {};
}

constexpr bool UsesTransFusion(DrivingCameraModel model)
{
  return PipelineFor(model).lidar == LidarDetector::TransFusion;
}
}
