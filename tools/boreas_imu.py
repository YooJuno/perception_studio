"""Attach raw Boreas IMU, calibration and individual laser timestamps to the revisit recordings."""

import argparse
import csv
from decimal import Decimal
import json
from pathlib import Path
import struct
import tempfile

import numpy as np

if __package__:
    from .boreas_gnss import RAW_LOGS, pos_frames
    from .boreas_multisession import WINDOWS, prepare
    from .boreas_recording import CLOCK, calibration, download
    from .research_results import records
else:
    from boreas_gnss import RAW_LOGS, pos_frames
    from boreas_multisession import WINDOWS, prepare
    from boreas_recording import CLOCK, calibration, download
    from research_results import records

NANOSECONDS = 1_000_000_000
IMU_FIELDS = ("accelx", "accely", "accelz", "angvel_x", "angvel_y", "angvel_z")


def read_imu(path, begin, end):
    with path.open(newline="") as source:
        reader = csv.DictReader(source)
        rows = []
        for row in reader:
            # The published raw IMU CSV already uses the Boreas capture clock.
            stamp = int(round(Decimal(row["GPSTime"]) * NANOSECONDS))
            if stamp < begin:
                continue
            if stamp > end:
                break
            values = tuple(float(row[field]) for field in IMU_FIELDS)
            if not np.isfinite(values).all():
                raise ValueError(f"Nonfinite raw IMU value in {path}")
            rows.append((stamp, *values))
    times = np.asarray([row[0] for row in rows], dtype=np.int64)
    if (len(times) < 2 or times[0] - begin > 20_000_000 or end - times[-1] > 20_000_000
            or not np.all((np.diff(times) > 0) & (np.diff(times) <= 20_000_000))):
        raise ValueError(f"Raw IMU timestamps do not continuously cover the scan window in {path}")
    return rows


def imu_mount(sequence, group, cache):
    raw_key = f"{sequence}/applanix/raw_logs/{RAW_LOGS[group]}"
    configuration = {
        struct.unpack_from("<3f", frame, 13)
        for marker, number, length, frame in pos_frames(download(raw_key, cache / raw_key))
        if marker == b"$MSG" and number == 20 and length == 84
    }
    if configuration != {(0., 0., 0.)}:
        raise ValueError(f"Expected a shared Applanix reference and raw IMU origin in {raw_key}")
    # Raw IMU is backward/left/down. Published Applanix is right/forward/up.
    imu_from_applanix = np.eye(4)
    imu_from_applanix[:3, :3] = ((0, -1, 0), (-1, 0, 0), (0, 0, -1))
    key = f"{sequence}/calib/T_applanix_lidar.txt"
    return imu_from_applanix @ calibration(download(key, cache / key))


def atomic_write(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(data)
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def attach_group(directory, sequence, group, cache):
    rows = list(records(directory / "frames.jsonl"))
    if not rows or any(row["scene"] != sequence or row["timestamp_domain"] != CLOCK for row in rows):
        raise ValueError(f"Expected {sequence} scans using the Boreas clock in {directory}")
    stamps = [row["timestamp_ns"] for row in rows]
    if any(a >= b for a, b in zip(stamps, stamps[1:])):
        raise ValueError(f"Boreas scans must be in capture order in {directory}")
    mount = imu_mount(sequence, group, cache)
    key = f"{sequence}/applanix/imu_raw.csv"
    samples = read_imu(download(key, cache / key), stamps[0] - 2*NANOSECONDS, stamps[-1] + 200_000_000)

    path_to_scans = directory / "scans"
    for row, stamp in zip(rows, stamps):
        token = str(stamp // 1000)
        scan = path_to_scans / f"{token}.npy"
        if row["lidar"] != f"scans/{scan.name}" or row["frame"] != token or stamp % 1000:
            raise ValueError(f"Prepared Boreas scan name and timestamps disagree at {stamp}")
        key = f"{sequence}/lidar/{token}.bin"
        raw = np.fromfile(download(key, cache / key), dtype="<f4").reshape(-1, 6)
        if not len(raw) or not np.isfinite(raw).all() or not np.array_equal(np.load(scan), raw[:, :4]):
            raise ValueError(f"Prepared point order does not match original data for {scan.name}")
        relative = np.rint(raw[:, 5].astype(np.float64) * NANOSECONDS).astype(np.int64)
        start, end = int(relative.min()), int(relative.max())
        if not -500_000_000 < start < 0 < end < 500_000_000:
            raise ValueError(f"Expected signed offsets from scan midpoint in {scan.name}")
        offsets = (relative - start).astype("<u4")
        atomic_write(scan.with_suffix(".times"), struct.pack("<8sqq", b"SCANTIME", stamp + start, stamp)
                     + offsets.tobytes())

    atomic_write(path_to_scans / "timed-imu.tsv", "".join(
        "\t".join(map(str, row)) + "\n" for row in samples).encode("ascii"))
    atomic_write(path_to_scans / "imu-from-lidar.txt", "".join(
        " ".join(f"{value:.16g}" for value in row) + "\n" for row in mount[:3]).encode("ascii"))
    metadata = {"type": "PreparedLidarImu", "schema_version": 1, "scene": sequence, "timestamp_domain": CLOCK,
                "source": "Boreas applanix/imu_raw.csv", "imu_frame": "boreas_imu_raw", "lidar_frame": "boreas_lidar"}
    atomic_write(directory / "session-imu.json", (json.dumps(metadata, indent=2) + "\n").encode("utf-8"))
    print(f"{group}: {len(rows)} timed scans, {len(samples)} raw IMU samples", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prepared", type=Path)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--install", action="store_true", help="Download and prepare the scenes if missing")
    args = parser.parse_args()
    try:
        if args.install and not args.prepared.exists():
            prepare(args.cache, args.prepared, attach_motion=attach_group)
        else:
            for group, (sequence, _, _) in WINDOWS.items():
                directory = args.prepared / group
                if not args.install or not (directory / "session-imu.json").is_file():
                    attach_group(directory, sequence, group, args.cache)
    except (OSError, ValueError, KeyError, ArithmeticError) as error:
        parser.exit(1, f"Boreas IMU: {error}\n")


if __name__ == "__main__":
    main()
