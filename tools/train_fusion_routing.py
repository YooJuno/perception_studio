"""Fit the CPU sparse recovery decision on nuScenes Mini training scenes only."""
import argparse
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

if __package__:
    from . import fusion_replay as replay
    from .fusion_routing import FEATURES, MINIMUM, SparseRouter, nusc, world_xy
    from .processing_queue import write_json
else:
    import fusion_replay as replay
    from fusion_routing import FEATURES, MINIMUM, SparseRouter, nusc, world_xy
    from processing_queue import write_json


class CandidateCollector(SparseRouter):
    def __init__(self):
        super().__init__(None)
        self.rows, self.fixed, self.candidates = [], [], []

    def route(self, frame, fixed, candidates, views, ego_xy):
        self.rows = self.describe(frame, fixed, candidates, views, ego_xy)
        self.fixed = fixed
        self.candidates = candidates
        return []


def scene_samples(scene, frames, truth, detections, weights):
    if scene not in nusc.MINI_TRAIN or any(frame["scene"] != scene for frame in frames):
        raise ValueError("Sparse recovery training is restricted to Mini training scenes")
    collector = CandidateCollector()
    result = []
    for frame, targets, boxes in zip(frames, truth, detections, strict=True):
        world = np.asarray(frame["world_from_lidar"])
        ego = np.linalg.solve(world, frame["world_from_ego"])[:2, 3]
        cameras, _ = replay.camera_events(frame, "normal", "all", 0., 0)
        scored, _ = replay.rescore(boxes, cameras, weights, ego, global_assignment=True)
        replay.recover(frame, scored, cameras, ego, router=collector)

        # Labels are consulted only after feature extraction. Give existing
        # detections first claim so a duplicate does not become a positive.
        obs = replay.local_objects([replay.transform_box(b, world) for b in collector.fixed], frame)
        seen = {i for i, _ in replay.match_centers(targets, obs)[2]}
        missed = [target for i, target in enumerate(targets) if i not in seen]
        extra = [dict(kind="person" if b["class_name"] == "pedestrian" else "car", xy=world_xy(b, world))
                 for b in collector.candidates]
        true = {j for _, j in replay.match_centers(missed, extra)[2]}
        result.extend((scene, row, int(i in true)) for i, row in enumerate(collector.rows))
    return result


def fit(x, y):
    if len(set(y)) != 2:
        raise ValueError("Training needs positive and negative sparse examples")

    def loss(w):
        logits = x @ w
        penalty = w.copy()
        penalty[0] = 0.
        return (np.logaddexp(0, logits).sum() - y @ logits + 1.5 * penalty @ penalty,
                x.T @ (expit(logits) - y) + 3. * penalty)

    solution = minimize(loss, np.zeros(x.shape[1]), method="L-BFGS-B", jac=True)
    if not solution.success:
        raise RuntimeError(solution.message)
    return solution.x


def train(samples, yolo_sha):
    scenes = np.array([record[0] for record in samples])
    if set(scenes) != set(nusc.MINI_TRAIN):
        raise ValueError("Provide sparse samples from all eight Mini training scenes")
    x = np.asarray([record[1] for record in samples], dtype=float)
    y = np.asarray([record[2] for record in samples], dtype=float)
    folds = {}
    for scene in sorted(nusc.MINI_TRAIN):
        test = scenes == scene
        w = fit(x[~test], y[~test])
        accepted = expit(x[test] @ w) >= MINIMUM
        folds[scene] = dict(samples=int(test.sum()), selected=int(accepted.sum()), matched=int(y[test][accepted].sum()))
    return dict(features=FEATURES, coefficients=fit(x, y).tolist(), scenes=sorted(nusc.MINI_TRAIN),
                proposals=len(y), positives=int(y.sum()), yolox_sha256=yolo_sha,
                score_model_sha256=sha256(replay.WEIGHTS.read_bytes()).hexdigest(),
                detector="Autoware CenterPoint tiny v4.1", range_m=30., leave_one_scene_out=folds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    for arg in ("cache", "runner", "python-root", "detector-config", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    manifest = args.recording / "frames.jsonl"
    content = manifest.read_bytes()
    args.cache.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(4)
    samples = []
    for scene in sorted(nusc.MINI_TRAIN):
        frames, truth = replay.read_scene(manifest, content, scene)
        native = replay.native_boxes(args.cache, frames, args.runner, args.python_root, args.detector_config)
        with replay.install_lock(args.cache / ".lock", wait=True):
            yolo = replay.detect_frames(args.cache, frames)
        samples.extend(scene_samples(scene, frames, truth, native["boxes"], replay.load_weights()))
        print(f"{scene} · {len(samples)} sparse examples", flush=True)
    write_json(args.output, train(samples, yolo))


if __name__ == "__main__":
    main()
