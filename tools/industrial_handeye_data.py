"""Prepare public USDA robot-world hand-eye recordings for Industrial 3D."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re

import cv2
import numpy as np


def read_recording(root):
    fields = dict(line.split() for line in (root / "calibration_object.txt").read_text().splitlines() if line.strip())
    columns, rows = int(fields["chess_width"]), int(fields["chess_height"])
    square = float(fields["chess_mm_width"]) * .001
    if square != float(fields["chess_mm_height"]) * .001 or min(columns, rows) < 3 or square <= 0:
        raise ValueError("Expected a metric checkerboard with equal row and column spacing")
    values = (root / "robot_cali.txt").read_text().split()
    count = int(values[0])
    robot = np.asarray(values[1:], dtype=float).reshape((-1, 4, 4))
    if len(robot) != count or not np.isfinite(robot).all():
        raise ValueError("Robot pose count does not match the recording header")
    points = np.zeros((rows * columns, 3), dtype=np.float32)
    points[:, :2] = np.mgrid[:columns, :rows].T.reshape((-1, 2)) * square
    # The publication stores B_i as tool-from-base, with translations in millimetres.
    robot[:, :3, 3] *= .001
    return (columns, rows, square), points, np.linalg.inv(robot)


def observe(images, pattern):
    def find(path):
        frame = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if frame is None:
            raise ValueError(f"Cannot read {path}")
        ok, corners = cv2.findChessboardCornersSB(frame, pattern, cv2.CALIB_CB_NORMALIZE_IMAGE)
        return path, frame.shape[::-1], corners if ok else None

    cv2.setNumThreads(1)
    with ThreadPoolExecutor(max_workers=5) as pool:
        return list(pool.map(find, images))


def rotation_angles(rotations):
    return np.arccos(np.clip((np.trace(rotations, axis1=-2, axis2=-1) - 1) / 2, -1, 1))


def orient_checkerboard(samples, board, intrinsics, distortion):
    """Resolve the 180° ambiguity using rotation angles of paired robot motions."""
    train = np.array([i for i, sample in enumerate(samples) if not sample["held_out"]])
    robot = np.array([np.array(sample["T_base_tool"])[:3, :3] for sample in samples])
    targets = []
    for sample in samples:
        ok, rotation, _ = cv2.solvePnP(board, np.array(sample["corners_px"], np.float32), intrinsics, distortion)
        if not ok:
            raise ValueError("Could not determine checkerboard orientation")
        targets.append(cv2.Rodrigues(rotation)[0])
    targets = np.array(targets)
    inverse = targets.swapaxes(-1, -2)
    relative = rotation_angles(robot[:, None] @ robot.swapaxes(-1, -2)[None, :])
    same = abs(relative - rotation_angles(targets[:, None] @ inverse[None, :]))
    opposite = abs(relative - rotation_angles(targets[:, None] @ np.diag([-1, -1, 1]) @ inverse[None, :]))
    pairs = np.ix_(train, train)

    def training_error(anchor):
        labels = same[anchor, train] > opposite[anchor, train]
        return np.where(labels[:, None] == labels, same[pairs], opposite[pairs]).mean()

    anchor = min(train, key=training_error)
    flipped = same[anchor] > opposite[anchor]
    if flipped[train].sum() > len(train) / 2:
        flipped = ~flipped
    for i, sample in enumerate(samples):
        if sample["held_out"]:
            keep = np.where(flipped[train], opposite[i, train], same[i, train])
            reverse = np.where(flipped[train], same[i, train], opposite[i, train])
            flipped[i] = reverse.mean() < keep.mean()
        if flipped[i]:
            sample["reverse_corners"] = True
    return int(flipped.sum())


def prepare(root, camera, every, method):
    (columns, rows, square), board, poses = read_recording(root)
    folder = root / "images" / f"camera{camera}"
    capture = {}
    for image in folder.iterdir():
        match = re.fullmatch(r"(?:image|colorFrame_0_)(\d+)\.(?:png|tiff?|jpe?g|bmp)", image.name, re.IGNORECASE)
        if match:
            index = int(match[1])
            if index >= len(poses) or index in capture:
                raise ValueError(f"Repeated or unpaired robot/camera sample: {image}")
            capture[index] = image
    if not capture:
        raise ValueError("The selected camera contains no usable files")
    ids = sorted(capture)
    observed = observe((capture[index] for index in ids), (columns, rows))
    samples = []
    fitting_corners = []
    size = observed[0][1]
    for index, (image, dimensions, corners) in zip(ids, observed):
        if dimensions != size:
            raise ValueError("Camera resolution changed within a recording")
        if corners is None:
            continue
        held_out = (index + 1) % every == 0
        samples.append({"image": str(image), "corners_px": corners.reshape((-1, 2)).tolist(),
                        "T_base_tool": poses[index].tolist(), "held_out": held_out})
        if not held_out:
            fitting_corners.append(corners)
    internals = root / "internal_images" / f"camera{camera}"
    if internals.is_dir():
        paths = sorted(p for p in internals.iterdir() if p.suffix.lower() in (".png", ".tif", ".tiff", ".jpg", ".jpeg", ".bmp"))
        fitting_corners.extend(corners for _, dimensions, corners in observe(paths, (columns, rows))
                               if dimensions == size and corners is not None)
    if sum(not row["held_out"] for row in samples) < 3:
        raise ValueError("Too few complete checkerboard captures")
    supplied = folder / "colorIntrinsics.txt"
    if supplied.is_file():
        values = supplied.read_text().splitlines()
        intrinsics = np.asarray([list(map(float, row.split())) for row in values[:3]])
        distortion = np.asarray(list(map(float, values[3].split())))
        error = None
    else:
        if len(fitting_corners) < 6:
            raise ValueError("Too few complete checkerboards to calibrate camera intrinsics")
        error, intrinsics, distortion, _, _ = cv2.calibrateCamera(
            [board] * len(fitting_corners), fitting_corners, size, None, None)
    reversed_count = orient_checkerboard(samples, board, intrinsics, distortion)
    annotation = {"name": root.name, "camera": camera, "robot_poses": len(poses),
                  "camera_images": len(observed), "usable_checkerboards": len(samples),
                  "intrinsic_fit_rmse_px": error, "reversed_checkerboards": reversed_count}
    return {"schema_version": 1, "units": "meters", "recording": annotation,
            "calibration": {"mount": "eye_in_hand", "method": method, "camera_matrix": intrinsics.tolist(),
                            "distortion": distortion.ravel().tolist(),
                            "board": {"columns": columns, "rows": rows, "square_m": square},
                            "samples": samples}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--held-out-every", type=int, default=5)
    parser.add_argument("--method", choices=("park", "daniilidis", "horaud"), default="park")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.camera < 0 or args.held_out_every < 2:
            raise ValueError("Choose a nonnegative camera and a held-out spacing of at least two")
        job = prepare(args.recording.resolve(), args.camera, args.held_out_every, args.method)
        with args.output.open("x", encoding="utf-8") as destination:
            json.dump(job, destination, allow_nan=False)
        print(json.dumps(job["recording"]))
    except (OSError, ValueError, KeyError, cv2.error, np.linalg.LinAlgError) as error:
        parser.exit(1, f"USDA hand-eye data: {error}\n")


if __name__ == "__main__":
    main()
