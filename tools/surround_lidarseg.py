"""Point-wise diagnostic of SegFormer masks using the separate nuScenes Mini lidarseg labels."""

import hashlib
import json
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory

import cv2
import numpy as np

if __package__:
    from .nuscenes_download import download, install_lock
    from .surround_near_field import ego_points, evaluate_near_field
else:
    from nuscenes_download import download, install_lock
    from surround_near_field import ego_points, evaluate_near_field

URL = "https://www.nuscenes.org/data/nuScenes-lidarseg-mini-v1.0.tar.bz2"
SHA = "c268ecd7bfbcc5e3b66c716998fdecbc0a91a1f98f825dbd794f357957209945"
CLASSES = ("Road", "Sidewalk", "Road users", "Other")


def annotations(root):
    root.mkdir(parents=True, exist_ok=True)
    path = root / "lidarseg-mini.tar.bz2"
    with install_lock(root / ".labels.lock"):
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
            with TemporaryDirectory(dir=root) as temp:
                candidate = Path(temp) / path.name
                download(candidate, URL, label="nuScenes lidarseg Mini", max_bytes=2_000_000)
                if hashlib.sha256(candidate.read_bytes()).hexdigest() != SHA:
                    raise ValueError("Unexpected nuScenes lidarseg Mini checksum")
                candidate.replace(path)
    labels = {}
    with tarfile.open(path, "r:bz2") as archive:
        for member in archive:
            if member.isfile() and member.name.endswith("_lidarseg.bin"):
                token = Path(member.name).name.split("_")[0]
                labels[token] = np.frombuffer(archive.extractfile(member).read(), np.uint8)
    if len(labels) != 404:
        raise ValueError("Incomplete lidarseg Mini labels")
    return labels


def projection(points, camera):
    pose = np.asarray(camera["T_camera_source"])
    xyz = points @ pose[:3, :3].T + pose[:3, 3]
    idx = np.flatnonzero(xyz[:, 2] > 0.5)
    uv = xyz[idx] @ np.asarray(camera["K"]).T
    xy = np.rint(uv[:, :2] / uv[:, 2:]).astype(int)
    inside = ((xy >= 0) & (xy < camera["image_size"])).all(1)
    return idx[inside], xy[inside], xyz[idx[inside], 2]


def point_predictions(points, cameras, masks):
    # A return contributes once, using the view closest to its optical axis.
    best = np.full(len(points), -np.inf)
    chosen = np.full(len(points), -1)
    pred = np.zeros(len(points), np.uint8)
    pixels_chosen = np.empty((len(points), 2), int)
    for view, (cam, mask) in enumerate(zip(cameras, masks, strict=True)):
        if mask.shape != tuple(cam["image_size"][::-1]) or np.any(mask > 18):
            raise ValueError("Expected a full resolution Cityscapes mask")
        ids, xy, depth = projection(points, cam)
        # At a shared pixel the closest return occludes any more distant return.
        pixels = xy[:, 1] * mask.shape[1] + xy[:, 0]
        order = np.argsort(depth, kind="stable")
        _, take = np.unique(pixels[order], return_index=True)
        keep = order[take]
        ids = ids[keep]
        cosine = depth[keep] / np.linalg.norm(
            points[ids] - np.linalg.inv(np.asarray(cam["T_camera_source"]))[:3, 3], axis=1
        )
        better = cosine > best[ids]
        ids = ids[better]
        best[ids] = cosine[better]
        chosen[ids] = view
        x, y = xy[keep[better]].T
        pred[ids] = mask[y, x]
        pixels_chosen[ids] = xy[keep[better]]
    return pred, chosen, pixels_chosen


def compare(points, cameras, masks, truth, *, errors=None, diagnostics=None):
    if len(truth) != len(points) or np.any(truth > 31):
        raise ValueError("LiDAR scan does not match lidarseg labels")
    pred, chosen, pixels_chosen = point_predictions(points, cameras, masks)
    if diagnostics is not None:
        diagnostics["road"] = (chosen >= 0) & (pred == 0)
    valid = (chosen >= 0) & (truth != 0) & (truth != 31)
    target = np.select(
        [truth == 24, truth == 26, ((truth >= 2) & (truth <= 8)) | ((truth >= 14) & (truth <= 23))],
        [0, 1, 2],
        default=3,
    )
    estimate = np.select([pred == 0, pred == 1, pred >= 11], [0, 1, 2], default=3)

    if errors is not None:
        mismatch = valid & (target != estimate)
        for v in range(len(cameras)):
            wrong = mismatch & (chosen == v)
            errors.append((pixels_chosen[wrong], target[wrong], estimate[wrong]))

    def counts(use):
        return np.bincount(4 * target[use] + estimate[use], minlength=16).reshape(4, 4)

    return np.stack([counts(valid & (chosen == v)) for v in range(len(cameras))])


def metrics(matrix):
    stats = []
    for i, name in enumerate(CLASSES):
        n = int(matrix[i].sum())
        p = int(matrix[:, i].sum())
        tp = int(matrix[i, i])
        union = n + p - tp
        stats.append(
            dict(
                name=name,
                labels=n,
                predictions=p,
                matched=tp,
                iou=tp / union if union else None,
                precision=tp / p if p else None,
                recall=tp / n if n else None,
            )
        )
    return dict(points=int(matrix.sum()), classes=stats, confusion=matrix.tolist())


def cached_mask(root, engine, image, data):
    path = root / (hashlib.sha256(data).hexdigest() + ".png")
    if path.is_file():
        encoded = path.read_bytes()
        if encoded:
            mask = cv2.imdecode(np.frombuffer(encoded, np.uint8), cv2.IMREAD_UNCHANGED)
            if (
                mask is not None
                and mask.dtype == np.uint8
                and mask.shape == image.shape[:2]
                and mask.max() <= 18
            ):
                return mask, None
    mask, meta = engine.predict(image)
    root.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=root) as work:
        tmp = Path(work) / "mask.png"
        tmp.write_bytes(cv2.imencode(".png", mask)[1].tobytes())
        tmp.replace(path)
    return mask, meta["processing_ms"]


def model(home):
    import studio_models

    installed = studio_models.install_model("segformer_b0_cityscapes")
    engine = studio_models.SegFormerSegmentation()
    key = hashlib.sha256(json.dumps(installed["files"], sort_keys=True).encode()).hexdigest()
    cache = home / "surround-semantics" / "masks-v1" / key
    return engine, cache, installed["files"][-1]["sha256"]


def evaluate(home, output, scope):
    if __package__:
        from .perception_data import nusc_frames
    else:
        from perception_data import nusc_frames
    import studio_models

    root = home / "surround-semantics"
    labels = annotations(root)
    frames = list(nusc_frames(home / "datasets/nuscenes-mini/raw", "v1.0-mini", None, None))
    if len(frames) != 404:
        raise ValueError("Expected 404 nuScenes Mini keyframes")
    chosen = set()
    jobs = []
    for number, frame in enumerate(frames, 1):
        if scope == "scenes" and frame["scene"] in chosen:
            continue
        chosen.add(frame["scene"])
        jobs.append((number, frame))
    engine, cache, weights = model(home)
    totals = np.zeros((6, 4, 4), np.int64)
    samples = []
    for j, (number, frame) in enumerate(jobs, 1):
        print(f"Scoring {j}/{len(jobs)}", flush=True)
        masks = []
        for camera in frame["cameras"]:
            data = Path(camera["image"]).read_bytes()
            image = cv2.imdecode(np.frombuffer(data, np.uint8), 1)
            mask, _ = cached_mask(cache, engine, image, data)
            masks.append(mask)
        points = np.fromfile(frame["lidar"], dtype="<f4").reshape(-1, 5)[:, :3]
        truth = labels[frame["frame"]]
        diagnostic = {}
        counts = compare(points, frame["cameras"], masks, truth, diagnostics=diagnostic)
        near = evaluate_near_field(ego_points(points, frame), diagnostic["road"], truth)
        totals += counts
        samples.append(
            dict(scene=frame["scene"], sample=frame["sample_token"], frame=number,
                 near_field=near, **metrics(counts.sum(0)))
        )
    result = dict(
        type="SurroundLidarseg",
        schema_version=1,
        scope=scope,
        labels_sha256=SHA,
        weights=weights,
        revision=studio_models.HF_REVISION,
        frames=samples,
        cameras=[
            dict(name=cam["camera_id"], **metrics(matrix))
            for cam, matrix in zip(frame["cameras"], totals, strict=True)
        ],
        **metrics(totals.sum(0)),
    )
    output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=output.parent) as work:
        stage = Path(work) / "result"
        stage.mkdir()
        (stage / "report.json").write_text(json.dumps(result, allow_nan=False))
        stage.rename(output)
