"""CPU execution adapters for the unchanged SpatialRetrievalAD MapTRv2+Geo model.

Use the author's QuickCumsum PyTorch pooling reference and original model.
CUDA numerical parity still needs a real GPU.
"""

import importlib
import sys
import types

import numpy as np


def satellite_projection_views(matrix):
    """Bridge the original loader's one matrix to the encoder's one-view list."""
    values = np.asarray(matrix, dtype=np.float32)
    if values.shape in ((3, 3), (3, 4)):
        values = values[None]
    if values.shape not in ((1, 3, 3), (1, 3, 4)) or not np.isfinite(values).all():
        raise ValueError("Expected one complete finite satellite projection matrix")
    return values


def bev_pool_cpu(feats, coords, batch, depth, height, width):
    import torch
    from mmdet3d.ops.bev_pool.bev_pool import QuickCumsum
    if feats.device.type != "cpu" or coords.device.type != "cpu":
        raise ValueError("The original PyTorch pooling reference adapter is CPU-only")
    if feats.ndim != 2 or coords.shape != (feats.shape[0], 4) or coords.dtype not in (torch.int32, torch.int64):
        raise ValueError("Original BEV pooling requires N features and integer XYZ/batch coordinates")
    shape = tuple(int(value) for value in (batch, depth, height, width))
    if any(value < 1 for value in shape):
        raise ValueError("Invalid original BEV pooling output shape")
    for axis, bound in enumerate((height, width, depth, batch)):
        if torch.any((coords[:, axis] < 0) | (coords[:, axis] >= bound)):
            raise ValueError("Original BEV pooling coordinates are out of range")
    # Preserve the author's ordering and use its unchanged value/gradient reduction.
    ranks = coords[:, 0] * (width * depth * batch) + coords[:, 1] * (depth * batch) + coords[:, 2] * batch + coords[:, 3]
    indices = ranks.argsort()
    values, locations = QuickCumsum.apply(feats[indices], coords[indices], ranks[indices])
    out = values.new_zeros((*shape, feats.shape[-1]))
    out[locations[:, 3], locations[:, 2], locations[:, 0], locations[:, 1]] = values
    return out.permute(0, 4, 1, 2, 3).contiguous()


def register_original(upstream, cpu=False):
    # Register the selected LSS architecture; unused GKT and VoVNet architectures are not imported.
    packages = ("", "core", "core.bbox", "core.bbox.assigners", "core.bbox.coders", "core.bbox.match_costs",
                "models", "models.utils", "bevformer", "bevformer.modules", "maptr", "maptr.modules",
                "maptr.dense_heads", "maptr.detectors", "datasets")
    for name in ["projects"] + ["projects.mmdet3d_plugin" + ("." + suffix if suffix else "") for suffix in packages]:
        module = types.ModuleType(name)
        module.__path__ = [str(upstream.joinpath(*name.split(".")))]
        sys.modules[name] = module
    modules = ("core.bbox.assigners.hungarian_assigner_3d", "core.bbox.coders.nms_free_coder", "core.bbox.match_costs",
               "maptr.assigners", "maptr.losses", "maptr.modules.transformer", "maptr.modules.encoder",
               "maptr.modules.decoder", "maptr.modules.key_positional_encoding",
               "maptr.dense_heads.maptrv2_head", "maptr.detectors.maptrv2", "datasets.pipelines",
               "datasets.nuscenes_map_dataset", "datasets.nuscenes_offlinemap_dataset")
    for name in modules:
        importlib.import_module("projects.mmdet3d_plugin." + name)
    if cpu:
        encoder = importlib.import_module("projects.mmdet3d_plugin.maptr.modules.encoder")
        encoder.bev_pool = bev_pool_cpu
