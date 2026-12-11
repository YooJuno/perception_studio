"""Extract independently logged Trimble receiver fixes for the prepared Boreas revisit."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import struct

import numpy as np

if __package__:
    from .boreas_multisession import WINDOWS, WORLD_FRAME
    from .boreas_recording import calibration, download
    from .research_results import records
else:
    from boreas_multisession import WINDOWS, WORLD_FRAME
    from boreas_recording import calibration, download
    from research_results import records

RAW_LOGS = {"reference": "default1126_185009.003", "revisit": "default.111"}
# Published origin shared by the Boreas captures (latitude, longitude, height).
ORIGIN = (0.7641426285531766, -1.3869452891985545, 153.67129211034626)
GPS_EPOCH_UNIX = 315_964_800


def pos_frames(path):
    data = path.read_bytes()
    offset = 0
    while offset < len(data):
        if len(data) - offset < 8:
            raise ValueError(f"Incomplete POS LV frame in {path.name}")
        marker, number, length = struct.unpack_from("<4sHH", data, offset)
        end = offset + 8 + length
        if marker not in (b"$GRP", b"$MSG") or length < 4 or end > len(data) or data[end-2:end] != b"$#":
            raise ValueError(f"Invalid POS LV frame at byte {offset} in {path.name}")
        yield marker, number, length, data[offset:end]
        offset = end


def primary_receiver(path):
    stream = bytearray()
    configurations = set()
    wheel = []
    for marker, number, length, frame in pos_frames(path):
        if (marker, number) == (b"$MSG", 20) and length == 84:
            configurations.add((struct.unpack_from("<3f", frame, 25), struct.unpack_from("<3f", frame, 73)))
        if (marker, number) == (b"$GRP", 10006) and length == 48 and frame[32] & 15 == 1:
            wheel.append((struct.unpack_from("<d", frame, 8)[0], struct.unpack_from("<I", frame, 38)[0]))
        if (marker, number) == (b"$GRP", 10001):
            if len(frame) < 46:
                raise ValueError("Incomplete primary receiver group")
            count = struct.unpack_from("<H", frame, 40)[0]
            if count > len(frame) - 46:
                raise ValueError("Invalid primary receiver payload length")
            stream.extend(frame[42:42 + count])
    if len(configurations) != 1 or not stream or not wheel:
        raise ValueError("Expected one GNSS installation setting, receiver stream and timed wheel pulses")
    return stream, configurations.pop(), np.asarray(wheel)


def gsof_records(stream):
    offset = 0
    while offset + 6 <= len(stream):
        start, _, packet_type, size = stream[offset:offset + 4]
        end = offset + 4 + size
        if (start != 2 or end + 2 > len(stream) or stream[end + 1] != 3 or
                sum(stream[offset + 1:end]) % 256 != stream[end]):
            offset += 1
            continue
        packet = stream[offset + 4:end]
        offset = end + 2
        if packet_type != 0x40 or len(packet) < 3 or packet[1:3] != b"\0\0":
            continue
        records = {}
        index = 3  # Transmission number, page index and final page index.
        while index + 2 <= len(packet):
            field, length = packet[index:index + 2]
            stop = index + 2 + length
            if stop > len(packet):
                break
            records[field] = bytes(packet[index + 2:stop])
            index = stop
        if index == len(packet):
            yield records


def receiver_fixes(stream):
    for row in gsof_records(stream):
        if any(len(row.get(key, b"")) != size for key, size in ((1, 10), (2, 24), (12, 38), (16, 9))):
            continue
        millis, week, satellites, position_flags, solution_flags, _ = struct.unpack(">IH4B", row[1])
        _, utc_week, offset, valid_utc = struct.unpack(">IHhB", row[16])
        if (valid_utc & 3 != 3 or utc_week != week or not 0 <= offset <= 64 or millis >= 604_800_000
                or satellites < 4 or position_flags & 13 != 13):
            continue
        llh = struct.unpack(">3d", row[2])
        _, east, north, _, up = struct.unpack_from(">5f", row[12])
        sigma = (east, north, up)
        if not np.isfinite((*llh, *sigma)).all() or min(sigma) <= 0:
            continue
        timestamp = (GPS_EPOCH_UNIX + week * 604_800) * 1_000_000_000 + millis * 1_000_000
        yield timestamp, week, offset, llh, sigma, satellites, solution_flags


def capture_clock(wheel, published, week, utc_offset):
    with published.open(newline="") as source:
        data = np.asarray([(float(row["GPSTime"]), int(row["pulse_count"])) for row in csv.DictReader(source)])
    if len(data) < 2 or not np.all(np.diff(data[:, 0]) > 0):
        raise ValueError("Published Boreas wheel timestamps are not increasing")
    matches = {}
    for offset in {0, utc_offset}:
        times = GPS_EPOCH_UNIX + week * 604_800 + wheel[:, 0] - offset
        right = np.clip(np.searchsorted(data[:, 0], times), 1, len(data) - 1)
        left_is_closer = np.abs(data[right - 1, 0] - times) < np.abs(data[right, 0] - times)
        nearest = right - left_is_closer
        near = np.abs(data[nearest, 0] - times) <= .0025
        exact = near & (data[nearest, 1] == wheel[:, 1])
        if len(np.unique(wheel[exact, 1])) >= 2 and np.count_nonzero(exact) >= .95*np.count_nonzero(near):
            matches[offset] = int(np.count_nonzero(exact))
    if len(matches) != 1:
        raise ValueError("GNSS time does not uniquely match the published wheel pulse clock")
    return next(iter(matches.items()))


def extract(prepared, cache):
    from pymap3d import geodetic2enu
    from scipy.spatial.transform import Rotation

    observations, sources = [], []
    for group, (sequence, _, _) in WINDOWS.items():
        manifest = (prepared / group / "frames.jsonl").resolve()
        rows = list(records(manifest))
        if not rows or any(row.get("reference_world_frame") != WORLD_FRAME or row["scene"] != sequence for row in rows):
            raise ValueError(f"Expected the prepared {sequence} Boreas recording in the shared ENU frame")
        raw_key = f"{sequence}/applanix/raw_logs/{RAW_LOGS[group]}"
        transform_key = f"{sequence}/calib/T_applanix_lidar.txt"
        wheel_key = f"{sequence}/applanix/dmi.csv"
        raw = download(raw_key, cache / raw_key)
        applanix_from_lidar = calibration(download(transform_key, cache / transform_key))
        stream, (antenna, reference_in_vehicle), wheel = primary_receiver(raw)
        # The configured POS reference and the published Applanix frame may
        # use different axes; both have the vehicle origin.
        vehicle_from_reference = Rotation.from_euler("ZYX", reference_in_vehicle[::-1], degrees=True)
        vehicle_from_applanix = np.array([[0., 1., 0.], [1., 0., 0.], [0., 0., -1.]])
        antenna_applanix = vehicle_from_applanix.T @ vehicle_from_reference.apply(antenna)
        arm = np.linalg.solve(applanix_from_lidar, (*antenna_applanix, 1.))[:3]
        fixes = list(receiver_fixes(stream))
        clock_options = {(week, utc_offset) for _, week, utc_offset, *_ in fixes}
        if len(clock_options) != 1:
            raise ValueError("Expected one stable GPS week and UTC offset in the Boreas window")
        week, utc_offset = clock_options.pop()
        clock_shift, wheel_matches = capture_clock(wheel, download(wheel_key, cache / wheel_key), week, utc_offset)
        begin, end = rows[0]["timestamp_ns"], rows[-1]["timestamp_ns"]
        count = 0
        for stamp, _, _, llh, sigma, satellites, flags in fixes:
            stamp -= clock_shift * 1_000_000_000
            if begin <= stamp <= end:
                enu = geodetic2enu(*llh, *ORIGIN, deg=False)
                observations.append({"recording": str(manifest), "scene": sequence, "timestamp_ns": stamp,
                                     "timestamp_domain": rows[0]["timestamp_domain"], "position_m": list(enu),
                                     "sigma_m": list(sigma), "lidar_to_antenna_m": arm.tolist(),
                                     "satellites": satellites, "receiver_solution_flags": flags})
                count += 1
        if count < 3:
            raise ValueError(f"Raw receiver stream does not cover {sequence} scan timestamps")
        sources.append({"scene": sequence, "receiver_fixes": count, "raw_log": raw_key,
                        "sha256": hashlib.sha256(raw.read_bytes()).hexdigest(), "calibration": transform_key,
                        "gps_week": week, "gps_to_capture_clock_shift_s": clock_shift,
                        "wheel_clock_source": wheel_key, "matching_wheel_pulses": wheel_matches})
    return {"type": "GnssPositionObservations", "schema_version": 1, "reference_world_frame": WORLD_FRAME,
            "source": "Trimble primary receiver GSOF", "sources": sources, "observations": observations}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prepared", type=Path)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = extract(args.prepared, args.cache)
        with args.output.open("x", encoding="utf-8") as destination:
            json.dump(result, destination, indent=2, allow_nan=False)
        print(f"Extracted {len(result['observations'])} primary receiver fixes")
    except (ImportError, OSError, ValueError) as error:
        parser.exit(1, f"Boreas GNSS: {error}\n")


if __name__ == "__main__":
    main()
