"""Sensor selections behind the stable Scene run IDs."""

from typing import NamedTuple


class Pipeline(NamedTuple):
    label: str
    camera: str = "yolox_s"
    lidar: str = "tiny"
    temporal: bool = False
    vision: str = "motion_3d"



PIPELINES = {
    "detail_mini": Pipeline("Two-scan + detail (Mini)"),
    "two_sweep_mini": Pipeline("Two-scan offline (Mini)"),
    "offline_mini": Pipeline("Offline fusion (Mini)"),
    "adaptive_mini": Pipeline("Adaptive fusion (Mini)"),
    "adaptive_vehicle_mini": Pipeline("Vehicle re-ID (Mini)"),
    "none": Pipeline("CenterPoint only", camera="none"),
    "yolox_s": Pipeline("YOLOX-s + CenterPoint"),
    "mobius_temporal": Pipeline("Möbius temporal fusion", temporal=True),
    "temporal_yolox_s": Pipeline("Fused + pedestrian sweeps"),
    "rfdetr_causal": Pipeline("Fusion + RF-DETR pedestrian masks"),
    "nanodet": Pipeline("NanoDet + CenterPoint", camera="nanodet"),
    "yolox_frustum": Pipeline("Fused + LiDAR frustums"),
    "yolox_mask_frustum": Pipeline("Fused + masked frustums"),
    "transfusion_yolox_s": Pipeline("YOLOX-s + TransFusion", lidar="transfusion"),
    "mobius_nanodet": Pipeline("NanoDet + CenterPoint · temporal", "nanodet", temporal=True),
    "transfusion_only": Pipeline("TransFusion only", "none", "transfusion"),
    "transfusion_nanodet": Pipeline("NanoDet + TransFusion", "nanodet", "transfusion"),
    "mobius_transfusion": Pipeline("YOLOX-s + TransFusion · temporal", lidar="transfusion", temporal=True),
    "mobius_transfusion_nanodet": Pipeline("NanoDet + TransFusion · temporal", "nanodet", "transfusion", True),
}

# Keep tracker choices on the same detectors, so raw inference is reusable.
STANDARD_FUSION = ("yolox_s", "nanodet", "transfusion_yolox_s", "transfusion_nanodet")
for model in STANDARD_FUSION:
    base = PIPELINES[model]
    for method, label in (("flow", "Optical flow"), ("fusion_sort", "FusionSORT cues")):
        PIPELINES[f"{model}_{method}"] = base._replace(label=f"{base.label} · {label}", vision=method)

# Preserve the existing GPU-enabled pipelines and their detector backends.
PLAYBACK_GPU_MODELS = ("yolox_s", "mobius_temporal", "transfusion_yolox_s", "mobius_transfusion",
                       *(key for key, pipe in PIPELINES.items()
                         if pipe.camera == "yolox_s" and pipe.vision != "motion_3d"))
