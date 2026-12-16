"""Review overlaps in a calibrated ground-plane surround view."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import cv2
import numpy as np

VISION = Path(__file__).resolve().parents[1] / "modules" / "vision" / "python"
sys.path.insert(0, str(VISION))
from fetch_examples import fetch_dataset
from studio_surround import SurroundSource
if __package__:
    from .parking_parkocc import ParkOccSource, sample_manifest
else:
    from parking_parkocc import ParkOccSource, sample_manifest

PAIRS = (("front", "left"), ("front", "right"), ("back", "left"), ("back", "right"))


def overlap_crop(a, b, views):
    x, y = max(a.x, b.x), max(a.y, b.y)
    right, bottom = min(a.x + a.w, b.x + b.w), min(a.y + a.h, b.y + b.h)
    if right <= x or bottom <= y:
        return None
    sa = np.s_[y-a.y:bottom-a.y, x-a.x:right-a.x]
    sb = np.s_[y-b.y:bottom-b.y, x-b.x:right-b.x]
    shared = (a.valid[sa] != 0) & (b.valid[sb] != 0)
    if not shared.any():
        return None
    ys, xs = np.nonzero(shared)
    crop = np.s_[ys.min():ys.max()+1, xs.min():xs.max()+1]
    bounds = [int(x+xs.min()), int(y+ys.min()), int(xs.max()-xs.min()+1), int(ys.max()-ys.min()+1)]
    return bounds, shared[crop], views[a.name][sa][crop], views[b.name][sb][crop]


def texture_matches(first, second, shared):
    # Limit keypoints to shared coverage, away from artificial projection edges.
    mask = cv2.erode(shared.astype(np.uint8) * 255, np.ones((13, 13), np.uint8),
                     borderType=cv2.BORDER_CONSTANT, borderValue=0)
    sift = cv2.SIFT_create(800)
    points_a, desc_a = sift.detectAndCompute(cv2.cvtColor(first, cv2.COLOR_BGR2GRAY), mask)
    points_b, desc_b = sift.detectAndCompute(cv2.cvtColor(second, cv2.COLOR_BGR2GRAY), mask)
    if desc_a is None or desc_b is None or min(len(desc_a), len(desc_b)) < 2:
        return []
    matcher = cv2.BFMatcher(cv2.NORM_L2)

    def matches(a, b):
        return {nearest.queryIdx: nearest.trainIdx for nearest, runner_up in matcher.knnMatch(a, b, k=2)
                if nearest.distance < .78 * runner_up.distance}

    forward = matches(desc_a, desc_b)
    reverse = matches(desc_b, desc_a)
    rows = []
    for i, j in forward.items():
        if reverse.get(j) != i:
            continue
        a, b = points_a[i].pt, points_b[j].pt
        distance = float(np.linalg.norm(np.subtract(b, a)))
        if distance <= 48 and not any(np.linalg.norm(np.subtract(a, row["first"])) < 3 or
                                      np.linalg.norm(np.subtract(b, row["second"])) < 3 for row in rows):
            rows.append(dict(first=list(a), second=list(b), separation_px=distance))
    return sorted(rows, key=lambda row: -row["separation_px"])


def save_png(path, image):
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise ValueError(f"Could not save {path.name}")
    path.write_bytes(encoded.tobytes())


def offset_summary(matches):
    if len(matches) < 3:
        return {}
    values = [row["separation_px"] for row in matches]
    return dict(median_px=float(np.median(values)), p90_px=float(np.percentile(values, 90)))


def pair_evidence(source, stamps, first, second):
    pair = dict(cameras=[first, second], pixels=0, matches=[], crop=None)
    if stamps:
        pair["exposure_gap_ms"] = abs(stamps[first] - stamps[second]) / 1e6
    overlap = overlap_crop(source.cameras[first], source.cameras[second], source.warped)
    if overlap:
        bounds, shared, a, b = overlap
        pair.update(crop=bounds, pixels=int(np.count_nonzero(shared)), matches=texture_matches(a, b, shared))
        pair.update(offset_summary(pair["matches"]))
    if isinstance(source, ParkOccSource):
        count = dict(supported=0, no_floor_return=0, foreground_return=0)
        for match in pair["matches"]:
            a,b = (np.asarray(match[key])+bounds[:2] for key in ("first","second"))
            status = (source.support_at(first,a),source.support_at(second,b))
            reason = ("foreground_return" if "foreground_return" in status else
                      "no_floor_return" if "no_floor_return" in status else "supported")
            match["ground_status"] = reason
            count[reason] += 1
        supported = [row for row in pair["matches"] if row["ground_status"] == "supported"]
        pair["ground"] = dict(matches=count["supported"],no_floor_return=count["no_floor_return"],
                              foreground_return=count["foreground_return"],**offset_summary(supported))
    return pair, overlap


def frame_digest(source, stamps, calibration, geometry=None):
    evidence = dict(calibration=calibration, stamps=stamps,
                    images={name: sha256(image.tobytes()).hexdigest() for name, image in source.raw.items()})
    if geometry is not None:
        evidence["geometry"] = geometry
    return sha256(json.dumps(evidence, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def open_source(manifest, contents):
    data = json.loads(contents)
    if data.get("kind") == "parkocc_avm":
        return ParkOccSource(manifest, data)
    return SurroundSource(manifest)


def analyze(home, output, local=None, frame=0, parkocc=False):
    cv2.setNumThreads(3)
    if parkocc:
        manifest = sample_manifest(home)
    elif local is None:
        example = fetch_dataset("surround_avm_example", home / "avm-alignment" / "examples",
                                max_bytes=10_000_000,
                                progress=lambda row: print(row.get("message") or row["phase"], flush=True))
        manifest = Path(example["path"]) / "surround.json"
    else:
        manifest = local.resolve(strict=True)
        if manifest.name != "surround.json" or not manifest.is_file():
            raise ValueError("Select the calibrated recording's surround.json file")
    manifest_bytes = manifest.read_bytes()
    source = open_source(manifest, manifest_bytes)
    avm, _ = source.frame(frame)
    group, stamps = source.groups[frame]
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as work:
        stage = Path(work) / "result"
        stage.mkdir()
        save_png(stage / "surround.png", avm)
        pairs = []
        for i, (first, second) in enumerate(PAIRS):
            pair, overlap = pair_evidence(source, stamps, first, second)
            if overlap:
                _, shared, a, b = overlap
                save_png(stage / f"pair-{i}-mask.png", shared.astype(np.uint8) * 255)
                for side, image in enumerate((a, b)):
                    name = f"pair-{i}-{side}.png"
                    save_png(stage / name, np.where(shared[:, :, None], image, image // 4))
            pairs.append(pair)
        if manifest.read_bytes() != manifest_bytes:
            raise ValueError("The camera manifest changed during analysis. Run the frame again")
        geometry = source.frame_geometry(frame) if isinstance(source, ParkOccSource) else None
        report = dict(
            type="ParkingAvmAlignment", schema_version=1, recording="local" if local or parkocc else "example",
            source=str(manifest), input_digest=sha256(manifest_bytes).hexdigest(), name=source.name,
            frame=frame, frame_count=source.count, camera_timestamps_ns=stamps, canvas=list(source.canvas),
            frame_source_sha256=frame_digest(source, stamps, source.frame_calibration(), geometry),
            image_files={name: path.relative_to(source.root).as_posix() for name, path in group.items()},
            pairs=pairs,
        )
        if geometry is not None:
            report["geometry"] = geometry
            grid = source.elevation_grid()
            (stage / "lidar-grid.json").write_text(json.dumps(grid,separators=(",", ":")),encoding="utf-8")
            report["lidar_grid"] = True
        (stage / "report.json").write_text(json.dumps(report, allow_nan=False), encoding="utf-8")
        stage.rename(output)


def scan_sequence(manifest, output, first, last, step, expected=None):
    """Score a frame interval using the same warped views as the detail review."""
    cv2.setNumThreads(3)
    manifest = manifest.resolve(strict=True)
    if manifest.name != "surround.json":
        raise ValueError("Select the calibrated recording's surround.json file")
    manifest_bytes = manifest.read_bytes()
    digest = sha256(manifest_bytes).hexdigest()
    if expected is not None and digest != expected:
        raise ValueError("The camera manifest changed. Reopen it before scanning")
    source = open_source(manifest, manifest_bytes)
    if not 0 <= first <= last < source.count or step < 1:
        raise ValueError("Frame range is outside the recording")
    indices = range(first, last + 1, step)
    if len(indices) > 4096:
        raise ValueError("Increase the frame step to scan at most 4,096 samples at a time")
    calibration = source.frame_calibration()
    rows = []
    for progress, frame in enumerate(indices, 1):
        print(f"Alignment frames {progress}/{len(indices)}", flush=True)
        try:
            # The pinned Vision module already decodes and warps this frame.
            # The fused canvas and PNGs are only needed for the detail view.
            source._prepare(frame)
        except (ValueError, OSError, cv2.error) as error:
            rows.append(dict(frame=frame, pairs=[None] * len(PAIRS), error=str(error)))
            continue
        _, stamps = source.groups[frame]
        pairs = []
        for first_cam, second_cam in PAIRS:
            score, _ = pair_evidence(source, stamps, first_cam, second_cam)
            score["matches"] = len(score["matches"])
            del score["cameras"], score["crop"]
            pairs.append(score)
        geometry = source.frame_geometry(frame) if isinstance(source, ParkOccSource) else None
        row = dict(frame=frame, time_s=source.time(frame), pairs=pairs,
                   frame_source_sha256=frame_digest(source, stamps, calibration, geometry))
        if geometry is not None:
            row["recorded_frame"] = geometry["recorded_frame"]
        rows.append(row)
    if manifest.read_bytes() != manifest_bytes:
        raise ValueError("The camera manifest changed during analysis. Reopen it and scan again")
    report = dict(type="ParkingAvmTimeline", schema_version=1, source=str(manifest), input_digest=digest,
                  first=first, last=last, step=step, pairs=PAIRS, frames=rows)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as work:
        stage = Path(work) / "result"
        stage.mkdir()
        (stage / "report.json").write_text(json.dumps(report, allow_nan=False), encoding="utf-8")
        stage.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("home", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--frame", type=int, default=0)
    parser.add_argument("--parkocc", action="store_true")
    parser.add_argument("--scan", type=int, nargs=3, metavar=("FIRST", "LAST", "STEP"))
    parser.add_argument("--manifest-sha256")
    args = parser.parse_args()
    if args.scan:
        if args.source is None:
            parser.error("--scan needs --source")
        scan_sequence(args.source, args.output, *args.scan, expected=args.manifest_sha256)
    else:
        analyze(args.home, args.output, args.source, args.frame, parkocc=args.parkocc)


if __name__ == "__main__":
    main()
