"""Local, calibrated 600 px AVM clips. Labels and gear are evaluation inputs only."""

import json
import math
from pathlib import Path

import cv2
import numpy as np


def finite(value, limit):
    return type(value) in (int, float) and math.isfinite(value) and abs(value) <= limit


def slot_polygon(slot):
    if len(slot) == 5:
        return None
    return [slot[:2], slot[2:4], slot[5:7], slot[7:9]]


def read_clip(folder):
    manifest = folder / "frames.jsonl"
    if manifest.exists():
        if manifest.is_symlink() or manifest.stat().st_size > 8 * 1024 * 1024:
            raise ValueError("Use a local frames.jsonl up to 8 MB.")
        with manifest.open(encoding="utf-8-sig") as source:
            entries = [json.loads(line) for line in source if line.strip()]
    else:
        names = sorted(p.name for p in folder.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
        entries = [dict(image=name, timestamp_ns=i * 100_000_000) for i, name in enumerate(names)]
    if not 2 <= len(entries) <= 3000:
        raise ValueError("Select a folder containing 2 to 3,000 square BEV images.")
    previous = -1
    for i, entry in enumerate(entries, 1):
        if not isinstance(entry, dict):
            raise ValueError(f"Expected a frame object at row {i}")
        name = entry.get("image")
        stamp = entry.get("timestamp_ns")
        if type(stamp) is not int or not previous < stamp < 2**63:
            raise ValueError(f"Expected increasing integer timestamps in ns at row {i}")
        previous = stamp
        if not isinstance(name, str) or Path(name).name != name or Path(name).suffix.lower() not in (
            ".jpg", ".jpeg", ".png"
        ):
            raise ValueError(f"Expected a local JPG or PNG filename at row {i}")
        path = folder / name
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 4 * 1024 * 1024:
            raise ValueError(f"Missing or invalid image at row {i}")
        wheel, gyro = entry.get("wheel_kmh"), entry.get("gyro_z")
        if wheel is not None and (
            not isinstance(wheel, list) or len(wheel) != 4 or not all(finite(x, 100) for x in wheel)
        ):
            raise ValueError(f"Expected four wheel speeds at row {i}")
        if gyro is not None and not finite(gyro, 10):
            raise ValueError(f"Invalid gyro_z at row {i}")
        if entry.get("gear") not in (None, "R", "D", "N", "P"):
            raise ValueError(f"Expected R, D, N or P at row {i}")
        slots = entry.get("slots")
        if slots is not None:
            if not isinstance(slots, list) or len(slots) > 32:
                raise ValueError(f"Expected at most 32 parking slots at row {i}")
            for slot in slots:
                if (not isinstance(slot, list) or len(slot) not in (5, 9)
                        or not all(finite(x, 600) and 0 <= x < 600 for x in slot[:4])
                        or math.dist(slot[:2], slot[2:4]) < 1
                        or slot[4] not in (None, 0, 1)):
                    raise ValueError(f"Expected [x1, y1, x2, y2, occupied] with optional back corners at row {i}")
                if len(slot) == 9:
                    if not all(finite(x, 2400) for x in slot[5:]):
                        raise ValueError(f"Invalid back corners at row {i}")
                    polygon = np.asarray(slot_polygon(slot), dtype=np.float32)
                    if not cv2.isContourConvex(polygon) or abs(cv2.contourArea(polygon)) < 1.0:
                        raise ValueError(f"Expected a convex slot in entrance-to-back order at row {i}")
    return entries, not manifest.exists()


def evaluate(rows, metrics):
    """Require reverse gear and negative wheel velocity. Unlabeled frames do not count as empty."""
    reverse = []
    for row in rows:
        speeds = row["wheel"]
        row["reverse"] = bool(row["gear"] == "R" and speeds and max(speeds) <= -0.9)
        if row["reverse"]:
            reverse.append(row)
        row["occupancy_errors"] = []
        for det, label in row["pairs"] or []:
            state = row["detected"][det]["state"]
            truth = row["occupied"][label]
            if truth is not None and state is not None and state != truth:
                row["occupancy_errors"].append(det)
    metrics["reverse_frames"] = len(reverse)
    for key, boxes, pairs in (
        ("causal", "causal", "causal_pairs"),
        ("markings", "markings", "marking_pairs"),
        ("temporal", "temporal", "temporal_pairs"),
        ("vps", "detected", "pairs"),
    ):
        valid = [r for r in reverse if r[pairs] is not None]
        metrics[key]["reverse"] = dict(
            scored=len(valid),
            labels=sum(len(r["truth"]) for r in valid),
            predictions=sum(len(r[boxes]) for r in valid),
            matched=sum(len(r[pairs]) for r in valid),
        )
    for section, samples in (("all", rows), ("reverse", reverse)):
        matched = [
            (row["occupied"][label], row["detected"][det]["state"])
            for row in samples for det, label in row["pairs"] or []
            if row["occupied"][label] is not None
        ]
        metrics["vps"][section + "_occupancy"] = dict(
            labeled=len(matched),
            classified=sum(pred is not None for _, pred in matched),
            correct=sum(gt == pred for gt, pred in matched),
            false_vacant=sum(gt == 1 and pred == 0 for gt, pred in matched),
        )


def run(home, folder, output):
    import torch
    from tempfile import TemporaryDirectory
    if __package__:
        from . import parking_sequence as seq
        from .parking_tracks import track
    else:
        import parking_sequence as seq
        from parking_tracks import track

    entries, assumed = read_clip(folder)
    root = home / "parking-vision"
    root.mkdir(parents=True, exist_ok=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    rows = []
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "result"
        images = stage / "images"
        images.mkdir(parents=True)
        with seq.install_lock(root / ".lock"):
            classify = seq.load_classifier(root, Path(tmp), device)
            predict = seq.load_detector(root, Path(tmp), device)
        for i, entry in enumerate(entries):
            raw = (folder / entry["image"]).read_bytes()
            image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            if image is None or image.shape != (600, 600, 3):
                raise ValueError(f"Expected a 600 x 600 BEV image at frame {i + 1}")
            polygons, angles = predict(image)
            states = classify(image, polygons, polygons)
            for state, angle in zip(states, angles, strict=True):
                state["angle"] = angle
            stamp = entry["timestamp_ns"]
            (images / f"{stamp}.jpg").write_bytes(cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes())
            sensors = dict(timestamp_ns=stamp, wheel=entry.get("wheel_kmh"), gyro_z=entry.get("gyro_z"))
            rows.append(dict(**sensors, causal_sensors=sensors, detected=states))
            if i % 5 == 0:
                print(f"Parking {i+1}/{len(entries)}", flush=True)
        for row, entry in zip(rows, entries, strict=True):
            slots = entry.get("slots")
            row["truth"] = None if slots is None else [[s[:2], s[2:4]] for s in slots]
            row["occupied"] = [s[4] for s in slots or []]
            if any(len(s) == 9 for s in slots or []):
                row["truth_polygons"] = [slot_polygon(s) for s in slots]
            row["gear"] = entry.get("gear")
        metrics = track(rows, images, seq.PPM)
        evaluate(rows, metrics)
        seq.score_geometry(rows, metrics, seq.PPM)
        report = dict(
            type="ParkingSequence", schema_version=1, recording="local", quick=False, assumed_10hz=assumed,
            detector="VPS-Net", vps_revision=seq.VPS_REVISION, device=device, frames=rows, metrics=metrics,
        )
        data = json.dumps(report, allow_nan=False, separators=(",", ":")).encode()
        if len(data) > 16 * 1024 * 1024:
            raise ValueError("Report exceeds 16 MB. Import a shorter clip.")
        (stage / "report.json").write_bytes(data)
        stage.rename(output)
