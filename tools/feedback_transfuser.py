"""Isolated training worker. NAVSIM owns GPT, Studio owns the sensor encoders and waypoint head."""
from base64 import b64decode
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "modules/navsim"))
from navsim.agents.transfuser.transfuser_backbone import GPT, TransfuserConfig

WIDTH = 24
EPOCHS = 10
SEED = 2026


def encoder(channels, shape):
    return nn.Sequential(nn.Conv2d(channels, 12, 5, stride=3, padding=2), nn.SiLU(),
                         nn.Conv2d(12, WIDTH, 3, stride=2, padding=1), nn.SiLU(),
                         nn.AdaptiveAvgPool2d(shape))


class Planner(nn.Module):
    def __init__(self, cameras):
        super().__init__()
        self.camera = encoder(1, (2, 3))
        self.lidar = encoder(2, (4, 4))
        config = TransfuserConfig(img_vert_anchors=2, img_horz_anchors=cameras*3,
                                  lidar_vert_anchors=4, lidar_horz_anchors=4)
        self.fusion = GPT(WIDTH, config, lidar_time_frames=1)
        self.readout = nn.Linear(WIDTH, 4)
        self.motion = nn.Sequential(nn.Linear(21, 32), nn.SiLU())
        self.plan = nn.Sequential(nn.Linear(32 + (6*cameras+16)*4, 64), nn.SiLU(), nn.Dropout(.1), nn.Linear(64, 12))
        self.register_buffer("center", torch.zeros(21))
        self.register_buffer("scale", torch.ones(21))
        self.register_buffer("horizon", (torch.arange(1, 7).float() * .5).pow(1.5).reshape(1, 6, 1))

    def forward(self, camera, lidar, history):
        batch, count = camera.shape[:2]
        image = self.camera(camera.reshape(-1, 1, 24, 48).float()/127.5 - 1.)
        image = image.view(batch, count, WIDTH, 2, 3).permute(0, 2, 3, 1, 4).reshape(batch, WIDTH, 2, -1)
        visual, spatial = self.fusion(image, self.lidar(lidar))
        tokens = torch.cat([visual.flatten(2), spatial.flatten(2)], dim=2)
        sensors = self.readout(tokens.transpose(1, 2)).flatten(1)
        motion = self.motion(((history - self.center) / self.scale).clamp(-6., 6.))
        return self.plan(torch.cat([motion, sensors], dim=1)).view(batch, 6, 2) * self.horizon


def weights(module):
    return {k: t.detach().cpu().numpy().copy() for k, t in module.state_dict().items()}


def input_check(model, data, train, test, args):
    """Restore the same weights and history for each training-mean replacement."""
    camera, lidar, history = args
    average_camera = data["camera"][train].mean(0).round().astype(np.uint8)
    average_lidar = data["lidar"][train].mean(0)
    cam = torch.as_tensor(average_camera, device=camera.device).expand_as(camera)
    grid = torch.as_tensor(average_lidar, device=lidar.device).expand_as(lidar)
    scores = {}
    for mode, views, points in (("camera", cam, lidar), ("lidar", camera, grid), ("both", cam, grid)):
        predicted = model(views, points, history).cpu().numpy() + data["prior"][test]
        errors = np.linalg.norm(predicted-data["reference"][test], axis=-1)
        scores[mode] = dict(ade_m=float(errors.mean()), fde_m=float(errors[:, -1].mean()))
    return scores


def fit(data, held, path, device):
    train = np.flatnonzero(data["scene"] != held)
    test = np.flatnonzero(data["scene"] == held)
    if not len(test) or not len(train):
        raise ValueError("Training and evaluation require separate recordings")
    torch.manual_seed(SEED)
    rig = data["rig"]
    net = Planner(len(rig)).to(device)
    training_scenes = sorted(set(data["scene"][train]))
    camera, lidar, history = [torch.as_tensor(data[k], device=device) for k in ("camera", "lidar", "history")]
    history = history.float()
    net.center.copy_(history[train].mean(0))
    net.scale.copy_(history[train].std(0, unbiased=False).clamp_min(.08))
    labels = torch.as_tensor((data["reference"]-data["prior"])[train], dtype=torch.float32, device=device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=.002, weight_decay=.01)
    before = weights(net)
    losses = []
    for _ in range(EPOCHS):
        total = 0.
        for batch in torch.randperm(len(train)).split(64):
            ids = train[batch.numpy()]
            optimizer.zero_grad(set_to_none=True)
            residual = net(camera[ids], lidar[ids], history[ids])
            loss = F.smooth_l1_loss(residual/net.horizon, labels[batch]/net.horizon, beta=.2)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            total += loss.item()*len(ids)
        losses.append(total/len(train))
    after = weights(net)
    changes = {name: float(np.sqrt(sum(np.sum((v-before[k])**2) for k, v in after.items() if k.startswith(name+"."))))
               for name in ("camera", "lidar", "fusion", "motion", "plan")}
    if not all(np.isfinite(v) and v > 0. for v in changes.values()):
        raise ValueError("A training branch did not update")
    with path.open("xb") as output:
        np.savez(output, **after, training_scenes=training_scenes, rig=rig, held=held)
    restored = Planner(len(rig)).to(device)
    with np.load(path, allow_pickle=False) as archive:
        if archive["training_scenes"].tolist() != training_scenes or held in archive["training_scenes"]:
            raise ValueError("Invalid held-out split")
        restored.load_state_dict({k: torch.tensor(archive[k]) for k in restored.state_dict()}, strict=True)
    with torch.inference_mode():
        args = camera[test], lidar[test], history[test]
        pred = restored.eval()(*args)
        torch.testing.assert_close(net.eval()(*args), pred, rtol=0, atol=0)
        xy = pred.cpu().numpy()+data["prior"][test]
        errors = np.linalg.norm(xy-data["reference"][test], axis=-1)
        checks = input_check(restored, data, train, test, args)
    metrics = dict(test_scene=held, training_scenes=training_scenes, training_frames=len(train), test_frames=len(test),
                   checkpoint=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(), update_l2=changes,
                   loss=losses, input_check=checks, ade_m=float(errors.mean()), fde_m=float(errors[:, -1].mean()))
    return restored, dict(metrics=metrics, predictions=dict(zip(data["frame"][test], xy.tolist())))


def serve(input_file, output, device):
    torch.set_num_threads(2)
    with np.load(input_file, allow_pickle=False) as archive:
        data = dict(archive)
    model = None
    for line in sys.stdin:
        request = json.loads(line)
        if "ready" in request:
            answer = dict(block="navsim.agents.transfuser.transfuser_backbone.GPT", width=WIDTH, epochs=EPOCHS,
                          seed=SEED, camera_hw=[24,48], lidar_chw=[2,26,20], lidar_cell_m=2.)
        elif "scene" in request:
            path = Path(output) / f"fusion-{int(request['fold']):02d}.npz"
            model, answer = fit(data, request["scene"], path, device)
        else:
            camera = np.frombuffer(b64decode(request["camera"]), np.uint8).reshape(1, len(data["rig"]), 24, 48)
            lidar = np.frombuffer(b64decode(request["lidar"]), "<f4").reshape(1, 2, 26, 20)
            history = np.asarray(request["history"], np.float32).reshape(1, 21)
            with torch.inference_mode():
                output_xy = model(*(torch.tensor(v, device=device) for v in (camera, lidar, history)))
            answer = dict(residual=output_xy[0].cpu().tolist())
        print(json.dumps(answer, allow_nan=False), flush=True)


if __name__ == "__main__":
    try:
        serve(*sys.argv[1:])
    except (ValueError, RuntimeError, OSError, KeyError) as problem:
        print(json.dumps(dict(error=str(problem))), flush=True)
        raise
