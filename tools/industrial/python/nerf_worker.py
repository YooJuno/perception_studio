"""Isolated small CPU training using unmodified NeRF-pytorch network/render code."""

from importlib.metadata import version
from pathlib import Path
import argparse
import json
import sys
import time
from types import SimpleNamespace

from nerf_assets import REVISION, provenance, verify_assets
from runtime_environment import watch_parent


def load_source(directory):
    import torch
    verify_assets(directory)
    if version("torch").split("+")[0] != "2.6.0":
        raise ValueError("Reinstall the pinned NeRF PyTorch runtime")
    sys.path.insert(0, str(directory / "source.zip" / f"nerf-pytorch-{REVISION}"))
    import run_nerf
    run_nerf.device = torch.device("cpu")
    torch.set_num_threads(2)
    return run_nerf


def finite_terminal(raw):
    # NeRF's original integrator gives the final sample an infinite interval.
    # Our measured-depth box ends at far: that terminal sample is empty space.
    result = raw.clone()
    result[:, -1, 3] = -1.
    return result


def opacity_supervision(raw, z, directions, foreground):
    """Stable foreground/background likelihood, including fully opaque errors."""
    import torch
    distance = (z[:, 1:] - z[:, :-1]).clamp(min=0) * torch.linalg.vector_norm(directions, dim=-1)[:, None]
    thickness = torch.sum(torch.relu(raw[:, :-1, 3]) * distance, dim=-1)
    foreground_loss = -torch.log((-torch.expm1(-thickness)).clamp(min=1e-12))
    return torch.where(foreground, foreground_loss, thickness).mean()


def train(directory, request, output):
    import cv2
    import numpy as np
    import torch
    from foundationpose_inputs import digest
    from study_data import bounded, image
    from study_nerf_data import open_export, rays, visible_training_rays
    from study_progress import checkpoint

    source = load_source(directory)
    seed = int(bounded(request, "seed", 0, 0, 2**31 - 1))
    torch.manual_seed(seed); np.random.seed(seed); torch.use_deterministic_algorithms(True)
    random = np.random.default_rng(seed)
    root, manifest, bounds = open_export(request["export_manifest"])
    steps = int(bounded(request, "training_steps", 500, 5, 3000))
    batch_size = int(bounded(request, "training_rays", 256, 32, 1024))
    samples = int(bounded(request, "ray_samples", 32, 16, 64))
    depth_weight = bounded(request, "depth_loss_weight", 0., 0., 1.)
    opacity_weight = bounded(request, "opacity_loss_weight", .05 if depth_weight else 0., 0., 1.)
    rgbd = depth_weight > 0 or opacity_weight > 0
    settings = {"layers": 4, "width": 64, "position_frequencies": 6, "direction_frequencies": 4,
                "ray_samples": samples, "hierarchical_samples": 0, "seed": seed, "training_steps": steps,
                "training_rays": batch_size, "learning_rate": .001, "density_bias": .1, "gradient_norm_limit": 1.,
                "objective": "RGB MSE; annotated foreground and black background; no test RGB/depth loss"}
    settings.update(depth_loss_weight=depth_weight, opacity_loss_weight=opacity_weight,
                    density_activation="softplus" if rgbd else "relu", depth_huber_m=.01, visibility_margin_m=.003)
    if rgbd: settings["objective"] = "RGB + measured training depth + opacity; background integrates only observed free space"
    model_folder = output / "model"; model_folder.mkdir(exist_ok=True)
    args = SimpleNamespace(multires=6, i_embed=0, use_viewdirs=True, multires_views=4, N_importance=0,
        netdepth=4, netwidth=64, netdepth_fine=4, netwidth_fine=64, netchunk=8192, lrate=.001,
        basedir=str(output), expname="model", ft_path=None, no_reload=True, perturb=1., N_samples=samples,
        white_bkgd=False, raw_noise_std=0., dataset_type="bop", no_ndc=True, lindisp=False)
    training, evaluation, _, _, optimizer = source.create_nerf(args)
    for key in ("ndc", "use_viewdirs"):
        training.pop(key, None); evaluation.pop(key, None)
    original_query = training["network_query_fn"]
    ray_state = {"batch": None, "z": None}
    def bounded_query(points, viewdirs, network):
        raw = original_query(points, viewdirs, network)
        if rgbd:
            raw = torch.cat((raw[..., :3], torch.nn.functional.softplus(raw[..., 3:4] - 1.)), dim=-1)
        if ray_state["batch"] is not None:
            batch = ray_state["batch"]
            direction = batch[:, None, 3:6]
            ray_state["z"] = torch.sum((points - batch[:, None, :3]) * direction, dim=-1) / torch.sum(direction ** 2, dim=-1)
        return finite_terminal(raw)
    training["network_query_fn"] = evaluation["network_query_fn"] = bounded_query
    settings["ray_boundary"] = "finite training-depth box; terminal sample has zero density; black outside"
    model = training["network_fn"]
    with torch.no_grad(): model.alpha_linear.bias.fill_(.1)
    banks, input_records = [], []
    for frame in manifest["frames"]:
        if frame["split"] != "train": continue
        rgb = cv2.cvtColor(image(root / frame["file_path"], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB).astype(np.float32) / 255
        if rgb.shape[:2] != frame["mask"].shape: raise ValueError("Training RGB and mask grids differ")
        foreground = np.column_stack(np.nonzero(frame["mask"]))[:, ::-1]
        if len(foreground) < 16: raise ValueError("Need sixteen foreground pixels per training view")
        low, high = foreground.min(axis=0) - 16, foreground.max(axis=0) + 17
        low = np.maximum(low, 0); high = np.minimum(high, [frame["width"], frame["height"]])
        region = frame["mask"][low[1]:high[1], low[0]:high[0]]
        background = np.column_stack(np.nonzero(~region))[:, ::-1] + low
        if rgbd:
            frame["training_depth_m"] = image(root / frame["depth_file_path"], cv2.IMREAD_UNCHANGED).astype(np.float32) * .001
            if frame["training_depth_m"].shape != frame["mask"].shape:
                raise ValueError("Training depth and RGB grids differ")
        banks.append((frame, rgb, foreground, background))
        input_records.append({"source": frame["source"], "capture_id": frame["capture_id"], "sha256": frame["sha256"]})
    rendering = bool(request.get("render_checkpoint"))
    restored = None
    if rendering:
        restored_path = Path(request["render_checkpoint"]).resolve(strict=True)
        if not request.get("checkpoint_sha256") or digest(restored_path) != request["checkpoint_sha256"]:
            raise ValueError("The saved NeRF checkpoint changed or has no provenance hash")
        restored = torch.load(restored_path, map_location="cpu", weights_only=True)
        saved_settings = dict(restored.get("settings", {}))
        for name, value in (("depth_loss_weight", 0.), ("opacity_loss_weight", 0.), ("density_activation", "relu"), ("depth_huber_m", .01), ("visibility_margin_m", .003)):
            saved_settings.setdefault(name, value)
        if (saved_settings != settings or restored.get("bounds") != bounds or
            restored.get("training_inputs") != input_records or restored.get("transforms_sha256") != manifest["transforms_sha256"] or
            restored.get("seed_pointcloud_sha256") != manifest["seed_pointcloud_sha256"] or restored.get("provenance", {}).get("revision") != REVISION):
            raise ValueError("Saved NeRF settings, training inputs or camera frame do not match this export")
        model.load_state_dict(restored["state_dict"])
    probe_random, probes = np.random.default_rng(seed + 1), []
    for frame, rgb, foreground, _ in banks:
        pixels = foreground[probe_random.integers(len(foreground), size=64)]
        batch, hit = rays(frame, pixels, bounds)
        probes.append((batch, hit, torch.from_numpy(rgb[pixels[:, 1], pixels[:, 0]])))
    def probe_mse():
        errors = []
        with torch.no_grad():
            for batch, hit, target in probes:
                predicted = torch.zeros_like(target)
                if hit.any(): predicted[torch.from_numpy(hit)] = source.render_rays(torch.from_numpy(batch), **evaluation)["rgb_map"]
                errors.append(torch.mean((predicted - target) ** 2))
        return float(torch.stack(errors).mean())
    before_probe = probe_mse()
    losses, started = [], time.perf_counter()
    depth_rays, clipped_rays, ignored_rays = 0, 0, 0
    checkpoint("Training the small NeRF CPU network", .05)
    for step in range(0 if rendering else steps):
        checkpoint()
        frame, rgb, foreground, background = banks[int(random.integers(len(banks)))]
        count = batch_size * 3 // 4 if len(background) else batch_size
        pixels = foreground[random.integers(len(foreground), size=count)]
        if count < batch_size: pixels = np.vstack((pixels, background[random.integers(len(background), size=batch_size - count)]))
        target = rgb[pixels[:, 1], pixels[:, 0]].copy()
        is_foreground = frame["mask"][pixels[:, 1], pixels[:, 0]]
        target[~is_foreground] = 0
        batch, hit = rays(frame, pixels, bounds)
        measured = None
        if rgbd:
            measured = frame["training_depth_m"][pixels[:, 1], pixels[:, 0]]
            batch, hit, clipped, ignored = visible_training_rays(batch, hit, is_foreground, measured, bounds["scale_m"])
            clipped_rays += clipped; ignored_rays += ignored
        if not hit.any(): raise ValueError("No sampled training rays intersect the measured-depth bounds")
        predicted = torch.zeros((batch_size, 3))
        tensor = torch.from_numpy(batch)
        ray_state["batch"] = tensor if rgbd else None
        rendered = source.render_rays(tensor, retraw=rgbd, **training)
        ray_state["batch"] = None
        predicted[torch.from_numpy(hit)] = rendered["rgb_map"]
        pixel_weight = torch.ones(batch_size) if not rgbd else torch.from_numpy((is_foreground | (measured > 0)).astype(np.float32))
        rgb_loss = torch.sum(torch.mean((predicted - torch.from_numpy(target)) ** 2, dim=1) * pixel_weight) / pixel_weight.sum().clamp(min=1)
        depth_loss, opacity_loss = torch.tensor(0.), torch.tensor(0.)
        if rgbd:
            # The original volume integral in float64 keeps tiny alpha values
            # stable for the auxiliary depth loss; RGB rendering stays float32.
            _, _, opacity, _, weighted_depth = source.raw2outputs(rendered["raw"].double(), ray_state["z"].double(), tensor[:, 3:6].double())
            expected_depth = weighted_depth / opacity.clamp(min=1e-8) * bounds["scale_m"]
            ids = np.flatnonzero(hit)
            valid_depth = is_foreground[ids] & (measured[ids] > 0)
            valid_depth &= (measured[ids] >= batch[:, 6] * bounds["scale_m"] - .01) & (measured[ids] <= batch[:, 7] * bounds["scale_m"] + .01)
            if valid_depth.any():
                index = torch.from_numpy(valid_depth)
                depth_loss = torch.nn.functional.smooth_l1_loss(expected_depth[index] / .01, torch.from_numpy(measured[ids[valid_depth]]).double() / .01)
                depth_rays += int(valid_depth.sum())
            valid_opacity = is_foreground[ids] | (measured[ids] > 0)
            if valid_opacity.any():
                index = torch.from_numpy(valid_opacity)
                opacity_loss = opacity_supervision(rendered["raw"][index].double(), ray_state["z"][index].double(), tensor[index, 3:6].double(),
                                                   torch.from_numpy(is_foreground[ids[valid_opacity]]))
        loss = rgb_loss + depth_weight * depth_loss + opacity_weight * opacity_loss
        if not torch.isfinite(loss): raise ValueError("NeRF training diverged")
        optimizer.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True); optimizer.step()
        if step == 0 or (step + 1) % 25 == 0 or step + 1 == steps:
            losses.append({"step": step + 1, "rgb_mse": float(rgb_loss.detach()), "depth_huber": float(depth_loss.detach()),
                           "opacity_bce": float(opacity_loss.detach()), "total_loss": float(loss.detach())})
        if (step + 1) % 10 == 0 or step + 1 == steps:
            checkpoint(f"NeRF CPU training: {step + 1}/{steps} steps", .05 + .65 * (step + 1) / steps)
    train_ms = (time.perf_counter() - started) * 1000
    after_probe = probe_mse()
    checkpoint_file = output / "nerf-checkpoint.pt"
    if rendering:
        import shutil
        shutil.copyfile(restored_path, checkpoint_file)
    else:
        torch.save({"state_dict": model.state_dict(), "settings": settings, "bounds": bounds,
                    "training_inputs": input_records, "provenance": provenance(), "training_ms": train_ms,
                    "transforms_sha256": manifest["transforms_sha256"],
                    "seed_pointcloud_sha256": manifest["seed_pointcloud_sha256"]}, checkpoint_file)
    model.eval()
    render_rows, render_started = [], time.perf_counter()
    held = [frame for frame in manifest["frames"] if frame["split"] == "test"]
    with torch.inference_mode():
        for number, frame in enumerate(held):
            checkpoint(f"Rendering held-out NeRF view: {frame['source']}", .7 + .25 * number / len(held))
            left, top, right, bottom = frame["render_roi"]
            y, x = np.mgrid[top:bottom, left:right]
            pixels = np.column_stack((x.ravel(), y.ravel()))
            rgb = np.zeros((frame["height"], frame["width"], 3), np.uint8)
            depth = np.zeros((frame["height"], frame["width"]), np.float32)
            opacity_image = np.zeros((frame["height"], frame["width"]), np.float32)
            hits = 0
            for start in range(0, len(pixels), 512):
                checkpoint()
                selected = pixels[start:start + 512]
                batch, hit = rays(frame, selected, bounds)
                if not hit.any(): continue
                tensor = torch.from_numpy(batch)
                result = source.render_rays(tensor, retraw=True, **evaluation)
                z = tensor[:, 6:7] * (1 - torch.linspace(0, 1, samples)) + tensor[:, 7:8] * torch.linspace(0, 1, samples)
                *_, weights, weighted_depth = source.raw2outputs(result["raw"], z, tensor[:, 3:6])
                opacity = result["acc_map"]
                metric_depth = torch.where(opacity >= .5, weighted_depth / torch.clamp(opacity, min=1e-8) * bounds["scale_m"], 0)
                at = selected[hit]
                rgb[at[:, 1], at[:, 0]] = np.rint(result["rgb_map"].numpy().clip(0, 1) * 255).astype(np.uint8)
                depth[at[:, 1], at[:, 0]] = metric_depth.numpy()
                opacity_image[at[:, 1], at[:, 0]] = opacity.numpy()
                hits += int(hit.sum())
            name = Path(frame["file_path"]).name
            if not cv2.imwrite(str(output / name), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
                raise ValueError("Could not save the NeRF render")
            np.save(output / (Path(name).stem + "-depth.npy"), depth)
            cv2.imwrite(str(output / (Path(name).stem + "-opacity.png")), np.rint(opacity_image.clip(0, 1) * 255).astype(np.uint8))
            estimated_mask = opacity_image[top:bottom, left:right] >= .5
            actual_mask = frame["mask"][top:bottom, left:right]
            iou = float(np.sum(estimated_mask & actual_mask) / max(1, np.sum(estimated_mask | actual_mask)))
            render_rows.append({"source": frame["source"], "rays_requested": len(pixels), "rays_inside_train_bounds": hits,
                                "render_roi": list(frame["render_roi"]), "roi_opacity_mask_iou": iou})
    metadata = {"status": "rendered_saved_model" if rendering else "completed_step_budget",
        "method": "saved CPU NeRF checkpoint rendering" if rendering else
            "small CPU RGB-D NeRF-pytorch training and held-out rendering" if rgbd else "small CPU NeRF-pytorch training and held-out rendering",
        "settings": settings, "bounds": bounds, "training_inputs": input_records, "training_loss": losses,
        "fixed_foreground_train_probe": {"rays": len(probes) * 64, "before_mse": before_probe, "after_mse": after_probe,
                                         "policy": "same training foreground rays before/after; not a held-out score"},
        "training_ms": train_ms, "render_ms": (time.perf_counter() - render_started) * 1000,
        "depth_supervised_rays": depth_rays, "visibility_clipped_rays": clipped_rays, "occluded_rays_ignored": ignored_rays,
        "checkpoint_file": checkpoint_file.name, "checkpoint_sha256": digest(checkpoint_file),
        "checkpoint_transforms_sha256": manifest["transforms_sha256"], "optimizer_updates": 0 if rendering else steps,
        "provenance": {**provenance(), "torch": version("torch"), "device": "cpu"}, "rendered_views": render_rows,
        "depth_policy": "expected camera z conditional on opacity >=0.5, converted back to meters",
        "render_scope": "rectangular annotation bounds plus margin; no per-pixel mask clipping of the prediction",
        "opacity_scope": "opacity >=0.5 versus visible annotation within the rendered rectangle; no occluder model",
        "convergence": "fixed small-network step budget; no claim of convergence or paper-quality reproduction"}
    (output / "nerf-model.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
    return metadata


def main():
    watch_parent()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("request", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    from study_progress import configure
    configure(args.output)
    try: result = train(args.directory, json.loads(args.request.read_text()), args.output)
    except Exception as error: result = {"error": str(error)}
    finally: configure(None)
    pending = args.output / "nerf-result.pending"
    pending.write_text(json.dumps(result, allow_nan=False) + "\n")
    pending.replace(args.output / "nerf-result.json")
    return int("error" in result)


if __name__ == "__main__":
    raise SystemExit(main())
