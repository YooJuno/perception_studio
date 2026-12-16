"""Replay frozen, held-out sensor planners under isolated camera replacements."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from feedback_transfuser import Planner


@torch.inference_mode()
def replay(folder, tensors):
    report = json.loads((folder / "report.json").read_text())
    network = report["network"]
    with np.load(tensors, allow_pickle=False) as bundle:
        data = dict(bundle)
    rig = data["rig"].tolist()
    unique = sorted(set(data["scene"]))
    if (network["camera_channels"] != rig or len(data["scene"]) != network["frames"] or
            [f["test_scene"] for f in network["folds"]] != unique):
        raise ValueError("Select the original recordings and camera rig")
    output = []
    for index, fold in enumerate(network["folds"], 1):
        scene = fold["test_scene"]
        test = data["scene"] == scene
        path = folder / f"fusion-{index:02d}.npz"
        if (fold["checkpoint"] != path.name or path.is_symlink() or path.stat().st_size > 4_000_000
                or hashlib.sha256(path.read_bytes()).hexdigest() != fold["sha256"]):
            raise ValueError("The trained fusion checkpoint is missing or modified")
        net = Planner(len(rig))
        with np.load(path, allow_pickle=False) as weights:
            if (weights["held"].item() != scene or weights["training_scenes"].tolist() != sorted(set(unique)-{scene})
                    or weights["rig"].tolist() != rig or int(test.sum()) != fold["test_frames"]):
                raise ValueError("Wrong camera checkpoint or training split")
            net.load_state_dict({k: torch.tensor(weights[k]) for k in net.state_dict()}, strict=True)
        net.eval()
        camera = torch.from_numpy(data["camera"][test])
        lidar = torch.from_numpy(data["lidar"][test])
        history = torch.from_numpy(data["history"][test]).float()
        avg = torch.tensor(data["camera"][~test].mean(0).round().astype(np.uint8))
        paths = []
        for mode in range(len(rig)+2):
            views = camera.clone()
            if mode == 1:
                views[:] = avg
            elif mode >= 2:
                views[:, mode-2] = avg[mode-2]
            paths.append(net(views, lidar, history).numpy()+data["prior"][test])
        paths = np.stack(paths, axis=1)
        errors = np.linalg.norm(paths-data["reference"][test, None], axis=-1)
        for i, original in enumerate([fold, fold.get("input_check", {}).get("camera")]):
            if original and not np.allclose([errors[:, i].mean(), errors[:, i, -1].mean()],
                                            [original["ade_m"], original["fde_m"]], atol=2.e-5, rtol=1.e-5):
                raise ValueError(f"The recorded sensor inputs no longer reproduce {scene}")
        output.extend(dict(scene=scene, frame=frame, paths=xy.tolist()) for frame, xy in zip(data["frame"][test], paths))
    return output


if __name__ == "__main__":
    torch.set_num_threads(2)
    rows = replay(Path(sys.argv[1]), Path(sys.argv[2]))
    Path(sys.argv[3]).write_text(json.dumps(rows, allow_nan=False))
