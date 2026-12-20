"""Fit the front/rear image classifier on nuScenes Mini training scenes."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

if __package__:
    from . import fusion_replay as replay, fusion_vehicle_face as face
    from .fusion_sweeps import replay_pairs
    from .processing_queue import write_json
else:
    import fusion_replay as replay
    import fusion_vehicle_face as face
    from fusion_sweeps import replay_pairs
    from processing_queue import write_json


def fit(x, y):
    if len(set(y)) != 2 or not np.isfinite(x).all():
        raise ValueError("Expect finite examples of both vehicle ends")
    mean = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), 1.e-6)
    design = np.c_[np.ones(len(x)), np.clip((x - mean) / scale, -3., 3.)]

    def objective(w):
        z = design @ w
        loss = np.logaddexp(0., z * (1. - 2. * y)).sum() + 75. * (w @ w)
        return loss, design.T @ (expit(z) - y) + 150. * w

    solution = minimize(objective, np.zeros(design.shape[1]), jac=True, method="L-BFGS-B")
    if not solution.success:
        raise ValueError("Vehicle face fitting failed to converge")
    return mean, scale, solution.x


def train(samples):
    scenes = np.array([scene for scene, _, _ in samples])
    if set(scenes) != set(face.nusc.MINI_TRAIN):
        raise ValueError("Only the eight Mini training scenes can be used together")
    x = np.asarray([features for _, features, _ in samples], float)
    y = np.asarray([label for _, _, label in samples], int)
    folds = {}
    for scene in sorted(face.nusc.MINI_TRAIN):
        test = scenes == scene
        model = fit(x[~test], y[~test])
        scores = np.array([face.logit(model, features) for features in x[test]])
        folds[scene] = dict(samples=int(test.sum()), correct=int(np.sum((scores > 0) == y[test])))
    mean, scale, coef = fit(x, y)
    return dict(version=1, scenes=sorted(face.nusc.MINI_TRAIN), samples=len(y), front=int(y.sum()),
                leave_one_scene_out=folds, mean=mean.tolist(), scale=scale.tolist(), coefficients=coef.tolist())


def examples(scene, frames, groups, root):
    if scene not in face.nusc.MINI_TRAIN or any(f["scene"] != scene for f in frames):
        raise ValueError("Expected one Mini training scene")
    for frame, group in zip(frames, groups, strict=True):
        world = np.asarray(frame["world_from_lidar"])
        label = json.loads((root / scene / frame["frame"] / "scene.json").read_text())
        if label["source"] != "ground_truth" or label["timestamp_ns"] != frame["timestamp_ns"]:
            raise ValueError("Expected matching reference boxes")
        truth = [replay.transform_box(b, world) for b in label["boxes"] if b["class_name"] == "vehicle.car"]
        views = frame["cameras"]
        cache = {}
        for b in group:
            if b["class_name"] != "car" or b["coasting"]:
                continue
            end = face.visible_end(b, world, views, frame["timestamp_ns"])
            if end is None:
                continue
            index, pixels, sign = end
            x = face.features(face.crop(views[index], pixels, cache))
            nearby = [(np.linalg.norm(np.subtract(b["center"][:2], other["center"][:2])), j)
                      for j, other in enumerate(truth)]
            if not nearby or min(nearby)[0] > 2.:
                continue
            ref = truth[min(nearby)[1]]
            front = face.rotation_xyzw(ref["orientation_xyzw"])[:2, 0]
            visible = face.rotation_xyzw(b["orientation_xyzw"])[:2, 0] * sign
            yield scene, x, int(front @ visible > 0.)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    for option in ("runner", "cache", "python-root", "detector-config", "sweep-cache", "output"):
        parser.add_argument("--" + option, type=Path, required=True)
    args = parser.parse_args()
    manifest = args.recording / "frames.jsonl"
    content = manifest.read_bytes()
    args.cache.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(2)
    samples = []
    for scene in sorted(face.nusc.MINI_TRAIN):
        frames, truth = replay.read_scene(manifest, content, scene)
        native = replay.native_boxes(args.cache, frames, args.runner, args.python_root, args.detector_config)
        sweeps, _ = replay_pairs(manifest, scene, args.detector_config, args.python_root, args.runner.parent,
                                 args.sweep_cache)
        with replay.install_lock(args.cache / ".lock", wait=True):
            replay.detect_frames(args.cache, frames)
        streams = dict(lidar=native["boxes"], sweeps=sweeps)
        rows, _ = replay.replay(frames, truth, streams, replay.load_weights(), ("all", 1, 1, 0., 0), "normal",
                                replay.mini_policy(pedestrian_motion=True), recovery=True, offline=True,
                                routing=replay.fusion_routing.load_router(), vehicle_geometry=False)
        samples.extend(examples(scene, frames, [r["tracks"] for r in rows], args.recording / "labels"))
        print(f"{scene} · {len(samples)} examples", flush=True)
    if manifest.read_bytes() != content:
        raise ValueError("Training recording changed")
    write_json(args.output, train(samples))


if __name__ == "__main__":
    main()
