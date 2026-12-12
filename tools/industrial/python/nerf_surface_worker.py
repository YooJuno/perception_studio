"""Query original NeRF network density without terminal-ray clipping or fitting."""

import argparse
import json
from pathlib import Path

from nerf_assets import REVISION, provenance
from nerf_worker import load_source
from runtime_environment import watch_parent


def extract(directory, request, output):
    import numpy as np
    import torch
    from foundationpose_inputs import digest
    from study_data import bounded
    from study_progress import checkpoint
    from study_nerf_surface import density_surface

    source = load_source(directory)
    path = Path(request["render_checkpoint"]).resolve(strict=True)
    if path.stat().st_size > 20_000_000 or digest(path) != request["checkpoint_sha256"]:
        raise ValueError("The saved model checkpoint changed or exceeds the small-model limit")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    settings, bounds = saved["settings"], saved["bounds"]
    if (saved.get("provenance", {}).get("revision") != REVISION or
        (settings.get("layers"), settings.get("width"), settings.get("position_frequencies"), settings.get("direction_frequencies")) != (4, 64, 6, 4)):
        raise ValueError("Use a saved small CPU NeRF model with the pinned source revision")
    scale = float(bounds["scale_m"])
    lower, upper, center = [np.asarray(bounds[key], float) for key in ("lower", "upper", "center_m")]
    if (any(value.shape != (3,) or not np.isfinite(value).all() for value in (lower, upper, center)) or
        not np.isfinite(scale) or not 1e-6 <= scale <= 1000 or np.any(upper <= lower)):
        raise ValueError("Invalid saved metric model bounds")
    embed, channels = source.get_embedder(6, 0)
    embed_direction, direction_channels = source.get_embedder(4, 0)
    model = source.NeRF(D=4, W=64, input_ch=channels, input_ch_views=direction_channels, output_ch=4, skips=[4], use_viewdirs=True)
    model.load_state_dict(saved["state_dict"]); model.eval()
    activation = settings.get("density_activation", "relu")
    if activation not in ("relu", "softplus"): raise ValueError("Unsupported density activation")
    resolution = int(bounded(request, "surface_resolution", 64, 16, 96))
    threshold = bounded(request, "density_threshold_m_inv", 100., .01, 100_000.)
    extent = upper - lower
    shape = np.minimum(resolution, np.maximum(3, np.ceil((resolution - 1) * extent / extent.max()).astype(int) + 1))
    spacing = extent / (shape - 1)
    density = np.empty(tuple(shape), np.float32)
    flat = density.reshape(-1)
    torch.set_num_threads(2)
    with torch.inference_mode():
        for start in range(0, len(flat), 4096):
            checkpoint("Sampling learned density field", .05 + .7 * start / len(flat))
            indices = np.column_stack(np.unravel_index(np.arange(start, min(start + 4096, len(flat))), tuple(shape)))
            positions = torch.from_numpy((lower + indices * spacing).astype(np.float32))
            direction = torch.zeros_like(positions); direction[:, 2] = 1
            raw = source.run_network(positions[:, None], direction, model, embed, embed_direction, netchunk=8192)[:, 0, 3]
            sigma = torch.nn.functional.softplus(raw - 1) if activation == "softplus" else torch.relu(raw)
            # Integrator distances are normalized-world lengths; convert to 1/m.
            flat[start:start + len(indices)] = (sigma / scale).numpy()
    metrics, vertices = density_surface(density, center + lower * scale, spacing * scale, threshold, output)
    metrics.update(method="saved NeRF metric density isosurface", optimizer_updates=0, bounds=bounds,
        surface_resolution=resolution, grid_reused=False, network_queries=int(density.size),
        settings=settings, source_provenance=provenance(), source_checkpoint_sha256=request["checkpoint_sha256"],
        checkpoint_validation={"transforms_sha256": saved.get("transforms_sha256"),
                               "training_inputs": saved.get("training_inputs")},
        density_policy="position-only learned density in inverse meters; no ray-terminal adjustment or held-out input")
    np.save(output / "surface-preview.npy", vertices[::max(1, (len(vertices) + 11999) // 12000)])
    return metrics


def main():
    watch_parent()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path); parser.add_argument("request", type=Path); parser.add_argument("output", type=Path)
    args = parser.parse_args()
    from study_progress import configure
    configure(args.output)
    try: result = extract(args.directory, json.loads(args.request.read_text()), args.output)
    except Exception as error: result = {"error": str(error)}
    finally: configure(None)
    (args.output / "surface-result.json").write_text(json.dumps(result, allow_nan=False) + "\n")
    return int("error" in result)


if __name__ == "__main__":
    raise SystemExit(main())
