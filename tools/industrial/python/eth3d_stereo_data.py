"""Pinned public ETH3D training pairs and original-grid disparity scores."""

import ctypes
from ctypes.util import find_library
import hashlib
from io import BytesIO
from pathlib import Path
import re
from stat import S_IFREG

import cv2
import numpy as np

from artifact_download import download_verified
from study_progress import checkpoint


DATASET_ID = "eth3d-stereo-training"
DEFAULT_CASE = "delivery_area_1l"
DATASET_URL = "https://www.eth3d.net/datasets"
METRICS_URL = "https://www.eth3d.net/low_res_two_view"
LICENSE = "CC BY-NC-SA 4.0"
LICENSE_URL = "https://creativecommons.org/licenses/by-nc-sa/4.0/"
IMAGE_ARCHIVE = "two_view_training.7z"
REFERENCE_ARCHIVE = "two_view_training_gt.7z"
ARCHIVES = {
    IMAGE_ARCHIVE: ("https://www.eth3d.net/data/two_view_training.7z",
                    "cb7683a01ba037759f30b5a4f561d302453e20f1f7095cbdc51c8564b218224b"),
    REFERENCE_ARCHIVE: ("https://www.eth3d.net/data/two_view_training_gt.7z",
                        "e440f7ec4444dfd2af33a44495f325a3aed06762432e2419277596ba7dcb9b40"),
}
ARCHIVE_SIZES = {IMAGE_ARCHIVE: 14_283_045, REFERENCE_ARCHIVE: 14_863_383}
MAX_MEMBER_BYTES = 8 * 1024 * 1024


def provenance():
    return {
        "dataset": "ETH3D low-res two-view training", "dataset_id": DATASET_ID,
        "dataset_url": DATASET_URL, "metrics_url": METRICS_URL, "license": LICENSE, "license_url": LICENSE_URL,
        "archives": {name: {"url": url, "sha256": digest, "size_bytes": ARCHIVE_SIZES[name]}
                     for name, (url, digest) in ARCHIVES.items()},
    }


def download_assets(folder, budget):
    """Download the two official training archives using the caller's byte budget."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    download_verified(folder, budget, ARCHIVES, ARCHIVE_SIZES)


def archive_members(folder, name, case, members):
    path = Path(folder) / name
    if not path.is_file():
        raise ValueError("Download the official ETH3D training images and ground truth first")
    with path.open("rb") as stream:
        payload = stream.read(ARCHIVE_SIZES[name] + 1)
    if len(payload) != ARCHIVE_SIZES[name] or hashlib.sha256(payload).hexdigest() != ARCHIVES[name][1]:
        raise ValueError(f"{name} does not match the pinned ETH3D archive")

    library_path = find_library("archive")
    if library_path is None:
        raise ValueError("ETH3D archives require libarchive with 7-Zip support")
    try:
        library = ctypes.CDLL(library_path)
    except OSError as error:
        raise ValueError("ETH3D archives require libarchive with 7-Zip support") from error
    pointer, integer, string, count = ctypes.c_void_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_size_t

    def bind(symbol, result, *arguments):
        function = getattr(library, symbol)
        function.restype = result
        function.argtypes = arguments
        return function

    new = bind("archive_read_new", pointer)
    support = bind("archive_read_support_format_7zip", integer, pointer)
    open_memory = bind("archive_read_open_memory", integer, pointer, string, count)
    next_header = bind("archive_read_next_header", integer, pointer, ctypes.POINTER(pointer))
    read_data = bind("archive_read_data", ctypes.c_ssize_t, pointer, pointer, count)
    read_skip = bind("archive_read_data_skip", integer, pointer)
    close = bind("archive_read_free", integer, pointer)
    error = bind("archive_error_string", string, pointer)
    member_name = bind("archive_entry_pathname", string, pointer)
    member_size = bind("archive_entry_size", ctypes.c_int64, pointer)
    member_type = bind("archive_entry_filetype", ctypes.c_uint, pointer)
    reader = new()
    if not reader:
        raise ValueError("Cannot initialize the ETH3D archive reader")
    expected = {f"{case}/{member}".encode(): member for member in members}
    found = {}

    def check(code):
        if code != 0:
            reason = (error(reader) or b"invalid archive data").decode(errors="replace")
            raise ValueError(f"Cannot read the official ETH3D {name}: {reason}")

    try:
        check(support(reader))
        check(open_memory(reader, payload, len(payload)))
        entry = pointer()
        while (status := next_header(reader, ctypes.byref(entry))) == 0:
            checkpoint()
            member = expected.get(member_name(entry))
            if member is None:
                check(read_skip(reader))
                continue
            size = member_size(entry)
            if member in found or member_type(entry) != S_IFREG or not 0 < size <= MAX_MEMBER_BYTES:
                raise ValueError(f"Invalid official ETH3D archive member: {member}")
            buffer = ctypes.create_string_buffer(size)
            position = 0
            while position < size:
                received = read_data(reader, ctypes.byref(buffer, position), size - position)
                if received <= 0:
                    raise ValueError(f"Incomplete official ETH3D archive member: {member}")
                position += received
            found[member] = buffer.raw
        if status != 1:  # ARCHIVE_EOF
            check(status)
    finally:
        close(reader)
    if found.keys() != set(members):
        raise ValueError(f"Choose a complete ETH3D low-res two-view training case. Missing members for {case}.")
    return found


def read_calibration(data):
    fields = dict(line.strip().split("=", 1) for line in data.decode("ascii").splitlines() if line.strip())

    def camera(key):
        matrix = fields[key].strip()
        if not (matrix.startswith("[") and matrix.endswith("]")):
            raise ValueError("Invalid ETH3D intrinsics")
        return np.asarray([float(value) for value in matrix[1:-1].replace(";", " ").split()]).reshape(3, 3)

    try:
        left, right = camera("cam0"), camera("cam1")
        width, height = int(fields["width"]), int(fields["height"])
        baseline_m, offset = float(fields["baseline"]) * .001, float(fields["doffs"])
    except (KeyError, ValueError) as error:
        raise ValueError("Invalid ETH3D rectified camera calibration") from error
    if (not np.isfinite(left).all() or not np.array_equal(left, right) or min(left[0, 0], left[1, 1]) <= 0 or
            not np.array_equal(left[2], [0, 0, 1]) or left[0, 1] != 0 or left[1, 0] != 0 or
            not np.isfinite(baseline_m) or baseline_m <= 0 or offset != 0 or
            not 32 <= min(width, height) <= max(width, height) <= 2048 or width * height > 1_600_000):
        raise ValueError("ETH3D stereo requires shared rectified intrinsics, zero disparity offset and a metric baseline")
    return left, baseline_m, (height, width)


def read_disparity(data, shape):
    source = BytesIO(data)
    if source.readline(32).strip() != b"Pf":
        raise ValueError("Expected a grayscale ETH3D ground-truth PFM")
    try:
        width, height = map(int, source.readline(64).split())
        scale = float(source.readline(32))
    except ValueError as error:
        raise ValueError("Invalid ETH3D disparity PFM header") from error
    raw = source.read()
    if (height, width) != shape or not np.isfinite(scale) or scale == 0 or len(raw) != width * height * 4:
        raise ValueError("ETH3D ground truth does not match the original image grid")
    disparity = np.frombuffer(raw, dtype="<f4" if scale < 0 else ">f4")
    return np.ascontiguousarray(np.flipud(disparity.reshape(shape)) * abs(scale), dtype=np.float32)


def read_case(folder, case=DEFAULT_CASE):
    """Return the original RGB pair, left K, baseline in m, reference px, mask and provenance."""
    if not isinstance(case, str) or not re.fullmatch(r"[a-z0-9_]{1,48}", case):
        raise ValueError("Choose an ETH3D training case such as delivery_area_1l")
    inputs = archive_members(folder, IMAGE_ARCHIVE, case, ("calib.txt", "im0.png", "im1.png"))
    reference = archive_members(folder, REFERENCE_ARCHIVE, case, ("disp0GT.pfm", "mask0nocc.png"))
    k, baseline, shape = read_calibration(inputs["calib.txt"])

    def decode(data, flags):
        image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), flags)
        if image is None or image.shape[:2] != shape:
            raise ValueError("ETH3D image or mask does not match the original rectified grid")
        return image

    left, right = [cv2.cvtColor(decode(inputs[name], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
                   for name in ("im0.png", "im1.png")]
    disparity = read_disparity(reference["disp0GT.pfm"], shape)
    mask = decode(reference["mask0nocc.png"], cv2.IMREAD_GRAYSCALE) == 255
    finite = np.isfinite(disparity)
    if not finite.any() or not mask.any() or np.any(mask & ~finite):
        raise ValueError("ETH3D non-occluded pixels must have valid reference disparities")
    inputs_info = {
        **provenance(), "eth3d_case": case,
        "rectification": "official rectified left/right images at their original resolution",
        "left_intrinsics": k.tolist(), "baseline_m": baseline,
        "left_sha256": hashlib.sha256(inputs["im0.png"]).hexdigest(),
        "right_sha256": hashlib.sha256(inputs["im1.png"]).hexdigest(),
        "rectified_left_sha256": hashlib.sha256(left.tobytes()).hexdigest(),
        "rectified_right_sha256": hashlib.sha256(right.tobytes()).hexdigest(),
        "files_sha256": {name: hashlib.sha256(data).hexdigest() for name, data in {**inputs, **reference}.items()},
    }
    return left, right, k, baseline, disparity, mask, inputs_info


def score_disparity(prediction_px, reference_disparity_px, nonoccluded_mask):
    """Score official reference masks. Missing predictions count as bad pixels."""
    prediction, reference = np.asarray(prediction_px), np.asarray(reference_disparity_px)
    mask = np.asarray(nonoccluded_mask)
    if reference.ndim != 2 or prediction.shape != reference.shape or mask.shape != reference.shape or mask.dtype != np.bool_:
        raise ValueError("Disparities and the Boolean mask must share the original ETH3D left-image grid")
    if any(not np.issubdtype(values.dtype, np.number) or not np.isrealobj(values) for values in (prediction, reference)):
        raise ValueError("Expected real predicted and reference disparities in pixels")
    truth, supplied = np.isfinite(reference), np.isfinite(prediction)
    scores = {}
    for name, population in (("all_gt", truth), ("nonoccluded_gt", truth & mask)):
        scored = population & supplied
        total, valid = int(population.sum()), int(scored.sum())
        error = np.abs(prediction[scored].astype(np.float64) - reference[scored])
        missing = total - valid
        scores[name] = {
            "pixels": total, "valid_predictions": valid, "coverage": valid / total if total else None,
            "bad_0_5_percent": float(100 * (missing + np.count_nonzero(error > .5)) / total) if total else None,
            "bad_1_percent": float(100 * (missing + np.count_nonzero(error > 1)) / total) if total else None,
            "bad_2_percent": float(100 * (missing + np.count_nonzero(error > 2)) / total) if total else None,
            "mae_px": float(error.mean()) if valid else None,
            "rmse_px": float(np.sqrt(np.mean(error ** 2))) if valid else None,
        }
    return scores
