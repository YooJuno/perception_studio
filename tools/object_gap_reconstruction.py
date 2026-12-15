"""Rebuild missing shapes from bracketing measurements and optionally score them on Panoptic Mini."""

import argparse
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation, Slerp

if __package__:
    from . import object_cloud_purity as purity
    from .nuscenes_download import download, install_lock
    from .perception_data import rigid_transform, rotation_xyzw, transform
else:
    import object_cloud_purity as purity
    from nuscenes_download import download, install_lock
    from perception_data import rigid_transform, rotation_xyzw, transform

RADIUS = 0.20
STRIDE = {"nuscenes": 5, "kitti-raw": 4, "boreas-objects-v1": 4}


def reference(cache):
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / "nuScenes-panoptic-v1.0-mini.tar.gz"
    with install_lock(cache / ".panoptic.lock"):
        if not path.exists():
            with TemporaryDirectory(dir=cache) as temp:
                part = Path(temp) / "mini.tar.gz"
                download(part, purity.PANOPTIC_URL, label="Panoptic Mini", max_bytes=purity.PANOPTIC_BYTES)
                if purity.digest(part) != purity.PANOPTIC_SHA256:
                    raise ValueError("Panoptic Mini download failed verification")
                part.rename(path)
        with path.open("rb") as src:
            data = src.read(purity.PANOPTIC_BYTES + 1)
        if sha256(data).hexdigest() != purity.PANOPTIC_SHA256:
            raise ValueError(f"Invalid Panoptic Mini archive in {cache}")
        return data


def world_box(row):
    box = row["box_lidar"]
    return rigid_transform(row["world_from_lidar"]) @ rigid_transform(
        transform(rotation_xyzw(box["orientation_xyzw"]), box["center_m"])
    )


def local(points, box):
    return (points - box["center_m"]) @ rotation_xyzw(box["orientation_xyzw"])


def reconstruct(left, right, before, after, target):
    """All output coordinates are relative to the original gap box, for visual comparison."""
    start, end = left["timestamp_ns"], right["timestamp_ns"]
    if not start < target["timestamp_ns"] < end:
        raise ValueError("Target must lie strictly between measurements")
    t = (target["timestamp_ns"] - start) / (end - start)
    a, b = world_box(left), world_box(right)
    # A vehicle box may flip by pi without changing its footprint. Change the
    # endpoint basis and its crop together so no measured world point moves.
    if left["class_name"] in ("car", "bus", "truck", "trailer") and a[:3, 0] @ b[:3, 0] < 0:
        b[:3, :2] *= -1
        after = after * [-1, -1, 1]
    pose = np.eye(4)
    pose[:3, :3] = Slerp([0, 1], Rotation.from_matrix([a[:3, :3], b[:3, :3]]))(t).as_matrix()
    pose[:3, 3] = (1 - t) * a[:3, 3] + t * b[:3, 3]
    relative = np.linalg.solve(world_box(target), pose)
    template = np.vstack([before, after])
    return template, template @ relative[:3, :3].T + relative[:3, 3], relative


def dominant(codes, categories, label):
    # Require a strict majority of the entire crop, including non-object returns.
    ident, count = Counter(map(int, codes)).most_common(1)[0]
    name = categories.get(ident // 1000)
    if ident % 1000 and count >= 3 and count * 2 > len(codes) and purity.CATEGORY.get(name, name) == label:
        return ident
    return None


def preview_stride(length):
    return max(1, (length + 2047) // 2048)


def preview(points):
    return points[::preview_stride(len(points))].round(4).tolist()


def assess(first, last, codes, target, baseline, prediction):
    if first is None or last is None:
        return {"status": "uncertain"}
    if first != last:
        return {"status": "id_change"}
    observed = target[codes == first]
    result = {"instance_code": first, "observed": len(observed)}
    if not len(observed):
        return dict(result, status="no_returns")

    original = cKDTree(baseline).query(observed)[0] <= RADIUS
    recovered = cKDTree(prediction).query(observed)[0] <= RADIUS
    stride = preview_stride(len(observed))
    return dict(
        result,
        status="scored",
        original_hits=int(original.sum()),
        recovered_hits=int(recovered.sum()),
        reference=preview(observed),
        reference_matches=np.column_stack((original[::stride], recovered[::stride])).tolist(),
    )


def brackets(rows, order):
    """Same strictly contiguous, same-clock runs as IndexObjectGaps in the viewer."""

    def adjacent(a, b):
        return (
            order.get(a["frame"], -2) + 1 == order.get(b["frame"], -2)
            and a["timestamp_domain"]
            and a["timestamp_domain"] == b["timestamp_domain"]
            and a["timestamp_ns"] < b["timestamp_ns"]
        )

    for i, row in enumerate(rows):
        if row["status"] != "measured":
            continue
        j = i + 1
        while j < len(rows) and "visibility" in rows[j] and adjacent(rows[j - 1], rows[j]):
            j += 1
        if j > i + 1 and j < len(rows) and rows[j]["status"] == "measured" and adjacent(rows[j - 1], rows[j]):
            yield i, j


def build(bundle, labels=None):
    bundle = bundle.resolve(strict=True)
    index = bundle / "objects/index.json"
    raw = index.read_bytes()
    original = json.loads(raw)
    if (original["type"], original["schema_version"], original["frame_id"], original["units"]) != (
        "ObjectClouds",
        1,
        "object",
        "meters",
    ):
        raise ValueError("Select an object cloud result")
    manifest = Path(original["source_recording"]).resolve(strict=True)
    if purity.digest(manifest) != original["source_manifest_sha256"]:
        raise ValueError("The recording has changed since object extraction")
    frames = purity.frame_index(manifest)
    prepared = purity.frame_index(bundle / "frames.jsonl")
    order = {}
    for n, (scene, token) in enumerate(prepared):
        order.setdefault(scene, {})[token] = n

    @lru_cache(maxsize=8)
    def read(path, checksum, fields, token):
        if path.suffix.lower() != ".bin" or not 0 < path.stat().st_size <= 64 * 1024**2:
            raise ValueError("Invalid raw LiDAR scan")
        data = path.read_bytes()
        if sha256(data).hexdigest() != checksum:
            raise ValueError("Source scan changed since object extraction")
        points = np.frombuffer(data, dtype="<f4").reshape(-1, fields)[:, :3]
        if not np.isfinite(points).all():
            raise ValueError("Nonfinite LiDAR returns")
        return points, labels.instance_codes(token, len(points)) if labels else None

    def scan(scene, row, endpoint):
        key = scene, row["frame"]
        frame = frames[key]
        if any(
            row[k] != source[k]
            for source in (frame, prepared[key])
            for k in ("timestamp_ns", "timestamp_domain")
        ):
            raise ValueError("Inconsistent scan clock")
        path = (manifest.parent / frame["lidar"]).resolve(strict=True)
        if path != Path(row["source_scan"]).resolve(strict=True) or (
            labels and frame["dataset"] != "nuscenes"
        ):
            raise ValueError("Source scan differs from recording or reference")
        points, codes = read(path, row["source_scan_sha256"], STRIDE[frame["dataset"]], row["frame"])
        identity = None
        if endpoint:
            if row["evidence"] != "observed" or row["points"] < 1:
                raise ValueError("Expected a measured crop at both endpoints")
            indices = purity.point_indices(bundle, row["source_point_indices"], row["points"], len(points))
            points = points[indices]
            if labels:
                identity = dominant(codes[indices], labels.categories, row["class_name"])
        return local(points, row["box_lidar"]), codes, identity

    results = []
    for track_index, track in enumerate(original["tracks"]):
        scene, rows = track["scene"], track["observations"]
        for i, j in brackets(rows, order.get(scene, {})):
            left, right = rows[i], rows[j]
            before, _, first = scan(scene, left, True)
            after, _, last = scan(scene, right, True)
            for k in range(i + 1, j):
                row = rows[k]
                entry = dict(track=track_index, row=k, frame=row["frame"], before=i, after=j)
                results.append(entry)
                if "world_from_lidar" not in row:
                    entry.update(status="missing_pose")
                    continue
                if left["class_name"] != row["class_name"] or right["class_name"] != row["class_name"]:
                    entry.update(status="class_change")
                    continue
                baseline, predicted, relative = reconstruct(left, right, before, after, row)
                entry.update(
                    status="unverified",
                    points=len(predicted),
                    original=preview(baseline),
                    predicted=preview(predicted),
                    box_from_estimate=relative.tolist(),
                )
                if labels:
                    target, codes, _ = scan(scene, row, False)
                    entry.update(assess(first, last, codes, target, baseline, predicted))
    if (
        purity.digest(manifest) != original["source_manifest_sha256"]
        or purity.digest(index) != sha256(raw).hexdigest()
    ):
        raise ValueError("Object bundle changed during reconstruction")
    return {
        "type": "ObjectGapReconstruction",
        "schema_version": 1,
        "index_sha256": sha256(raw).hexdigest(),
        "reference_sha256": purity.PANOPTIC_SHA256 if labels else None,
        "radius_m": RADIUS,
        "counts": dict(Counter(r["status"] for r in results)),
        "frames": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--verify", type=Path, help="Panoptic Mini cache, downloaded on first use")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.output.exists():
            raise ValueError("Choose a new result directory")
        if args.verify:
            with tarfile.open(fileobj=BytesIO(reference(args.verify)), mode="r:gz") as archive:
                report = build(args.bundle, purity.PanopticMini(archive))
        else:
            report = build(args.bundle)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.output.parent) as temp:
            stage = Path(temp) / "result"
            stage.mkdir()
            (stage / "report.json").write_text(json.dumps(report, allow_nan=False), encoding="utf-8")
            stage.rename(args.output)
        print(json.dumps(report["counts"]))
    except (KeyError, TypeError, ValueError, OSError, tarfile.TarError) as error:
        parser.exit(1, f"Gap reconstruction failed: {error}\n")


if __name__ == "__main__":
    main()
