"""Train and query the NAVSIM fusion block in its own Python environment."""
from base64 import b64encode
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import cv2
import numpy as np

if __package__:
    from .imitate import key
    from .planner_benchmark import motion_features
    from .planner_sensors import cloud
else:
    from imitate import key
    from planner_benchmark import motion_features
    from planner_sensors import cloud


def images(views):
    return np.stack([cv2.resize(v, (48, 24), interpolation=cv2.INTER_AREA) for v in views])


def bev(points):
    # 2 m grid with separate ground and elevated returns in ego coordinates.
    x, y, z = points.T
    keep = (x >= -12) & (x < 40) & (y >= -20) & (y < 20) & (z >= -1) & (z < 3.5)
    if not keep.any():
        raise ValueError("No LiDAR points in the fusion grid")
    ix = ((x[keep] + 12) * .5).astype(np.int32).clip(max=25)
    iy = ((y[keep] + 20) * .5).astype(np.int32).clip(max=19)
    idx = ix * 20 + iy + (z[keep] >= .25) * 520
    grid = np.bincount(idx, minlength=1040).reshape(2, 26, 20)
    return (np.log1p(grid) / np.log(256.)).astype(np.float32)


def batch_inputs(path, frames, groups, rig):
    targets = [target for scene in sorted(groups) for target in groups[scene]]

    def example(row):
        frame = frames[key(row)]
        views = []
        for camera in sorted(frame["cameras"], key=lambda c: c["camera_id"]):
            v = cv2.imread(camera["image"], cv2.IMREAD_GRAYSCALE)
            if v is None or list(v.shape[::-1]) != camera["image_size"]:
                raise ValueError("Missing or mismatched camera image")
            views.append(cv2.resize(v, (144, 72), interpolation=cv2.INTER_AREA))
        return images(views), bev(cloud(frame)[1])

    with ThreadPoolExecutor(max_workers=3) as pool:
        camera, lidar = zip(*pool.map(example, targets))
    np.savez(path, camera=np.stack(camera), lidar=np.stack(lidar), rig=rig,
             scene=[r["scene"] for r in targets], frame=[r["frame"] for r in targets],
             history=motion_features(targets), reference=[r["recorded_xy"] for r in targets],
             prior=[r["constant_velocity_xy"] for r in targets])


def encoded(data):
    return b64encode(np.ascontiguousarray(data)).decode("ascii")


class NeuralPlanner:
    def __init__(self, process):
        self.process = process

    def request(self, **payload):
        self.process.stdin.write(json.dumps(payload, allow_nan=False) + "\n")
        self.process.stdin.flush()
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError("NAVSIM fusion worker stopped. Check the run log.")
        reply = json.loads(line)
        if "error" in reply:
            raise ValueError(reply["error"])
        return reply

    def predict(self, row, camera, lidar):
        reply = self.request(history=motion_features([row])[0].tolist(),
                             camera=encoded(camera), lidar=encoded(lidar.astype("<f4", copy=False)))
        residual = np.asarray(reply["residual"])
        if residual.shape != (6, 2) or not np.isfinite(residual).all():
            raise ValueError("Invalid fusion network trajectory")
        return np.asarray(row["constant_velocity_xy"]) + residual


@contextmanager
def training(cache, stage, frames, groups, rig, environment=None):
    if __package__:
        from .navsim_workflow import prepare_environment, REVISION, install_lock
    else:
        from navsim_workflow import prepare_environment, REVISION, install_lock
    cache.mkdir(parents=True, exist_ok=True)
    device = "cuda" if environment else "cpu"
    with install_lock(cache / ".training.lock"):
        python, versions = prepare_environment(SimpleNamespace(cache=cache, device=device, environment=environment))
    data = stage.parent / "inputs.npz"
    print("Preparing synchronized camera and LiDAR tensors", flush=True)
    batch_inputs(data, frames, groups, rig)
    worker = Path(__file__).with_name("feedback_transfuser.py")
    proc = subprocess.Popen([str(python), "-IBu", str(worker), str(data), str(stage), device],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        planner = NeuralPlanner(proc)
        config = planner.request(ready=True)
        yield planner, dict(config, revision=REVISION, runtime=versions, device=device, camera_channels=rig, folds=[])
    finally:
        try:
            proc.stdin.close()
            proc.wait(timeout=4)
        except (BrokenPipeError, subprocess.TimeoutExpired):
            proc.kill()
            proc.wait()
        proc.stdout.close()
