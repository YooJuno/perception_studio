"""Full-vertex BOP pose distances, with explicit symmetry and metric provenance."""

from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from study_data import read_json, rigid, transform
from study_neural import digest
from study_progress import checkpoint

BOP_REVISION = "de5451f78c675ac0aaaf4e9e3852e479aa0963fc"
BOP_SOURCE = f"https://github.com/thodan/bop_toolkit/blob/{BOP_REVISION}/bop_toolkit_lib/pose_error.py"


def ply_vertices(path):
    """Read every vertex, preserving the original CAD discretization and units."""
    types = {"float": "f4", "float32": "f4", "double": "f8", "float64": "f8",
             "char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1", "short": "i2",
             "ushort": "u2", "int16": "i2", "uint16": "u2", "int": "i4", "uint": "u4",
             "int32": "i4", "uint32": "u4"}
    with Path(path).open("rb") as stream:
        if stream.readline().strip() != b"ply":
            raise ValueError("Expected the original BOP PLY model")
        properties, count, kind, element = [], None, None, None
        for _ in range(2048):
            line = stream.readline(4096).decode("ascii").strip().split()
            if not line:
                raise ValueError("Incomplete PLY header")
            if line[0] == "format":
                kind = line[1]
            elif line[0] == "element":
                if count is None and line[1] != "vertex":
                    raise ValueError("PLY vertices must be the first data element")
                element = line[1]
                if element == "vertex": count = int(line[2])
            elif line[0] == "property" and element == "vertex":
                if len(line) != 3 or line[1] not in types:
                    raise ValueError("Unsupported PLY vertex property")
                properties.append((line[2], types[line[1]]))
            elif line[0] == "end_header":
                break
        else:
            raise ValueError("PLY header exceeds the supported size")
        names = [name for name, _ in properties]
        if count is None or not 0 < count <= 2_000_000 or len(properties) > 32 or not {"x", "y", "z"}.issubset(names):
            raise ValueError("Expected a bounded CAD vertex set with XYZ")
        if np.dtype(properties).itemsize * count > 128_000_000:
            raise ValueError("CAD vertex payload exceeds the evaluation memory budget")
        if kind == "ascii":
            points = np.loadtxt(stream, max_rows=count, usecols=[names.index(axis) for axis in "xyz"], ndmin=2)
        elif kind in ("binary_little_endian", "binary_big_endian"):
            endian = "<" if kind == "binary_little_endian" else ">"
            rows = np.fromfile(stream, dtype=np.dtype([(name, endian + data) for name, data in properties]), count=count)
            points = np.column_stack([rows[axis] for axis in "xyz"]).astype(np.float64)
        else:
            raise ValueError("Unsupported PLY encoding")
    if points.shape != (count, 3) or not np.isfinite(points).all():
        raise ValueError("Incomplete or nonfinite CAD vertices")
    return points


def symmetries(info, scale, step=.01):
    """Use the BOP continuous discretization and continuous * discrete order."""
    if not .001 <= step <= .1:
        raise ValueError("Symmetry discretization must be between .001 and .1 diameters")
    discrete = [np.eye(4)]
    for values in info.get("symmetries_discrete", []):
        matrix = np.asarray(values, np.float64).reshape(4, 4)
        matrix[:3, 3] *= scale
        discrete.append(rigid(matrix))
    continuous = []
    for row in info.get("symmetries_continuous", []):
        axis, offset = np.asarray(row["axis"], np.float64), np.asarray(row["offset"], np.float64) * scale
        if axis.shape != (3,) or offset.shape != (3,) or not np.isfinite(axis).all() or not np.isfinite(offset).all() or np.linalg.norm(axis) < 1e-8:
            raise ValueError("Invalid continuous CAD symmetry")
        axis /= np.linalg.norm(axis)
        count = int(np.ceil(np.pi / step))
        for index in range(count):
            matrix = np.eye(4)
            matrix[:3, :3] = Rotation.from_rotvec(axis * (2 * np.pi * index / count)).as_matrix()
            matrix[:3, 3] = offset - matrix[:3, :3] @ offset
            continuous.append(matrix)
    if len(discrete) * max(1, len(continuous)) > 4096:
        raise ValueError("CAD symmetry set exceeds the exact evaluation budget")
    return [rotation @ fixed for fixed in discrete for rotation in continuous] if continuous else discrete


def distances(points, estimated, reference, K, equivalents):
    estimated, reference = rigid(estimated), rigid(reference)
    K = np.asarray(K, np.float64)
    if K.shape != (3, 3) or not np.isfinite(K).all() or min(K[0, 0], K[1, 1]) <= 0:
        raise ValueError("Expected a finite calibrated camera matrix")
    if len(points) * len(equivalents) > 500_000_000:
        raise ValueError("Full-vertex symmetry evaluation exceeds the operation budget")
    predicted, target = transform(points, estimated), transform(points, reference)
    add = float(np.linalg.norm(predicted - target, axis=1).mean())
    # BOP ADI queries ground-truth vertices against the estimated vertex tree.
    adi = float(cKDTree(predicted).query(target)[0].mean())
    positive = bool(np.all(predicted[:, 2] > 1e-8))
    prediction_pixels = predicted @ K.T
    prediction_pixels = prediction_pixels[:, :2] / prediction_pixels[:, 2, None] if positive else None
    mssd, mspd = np.inf, np.inf
    for index, symmetry in enumerate(equivalents):
        if index % 8 == 0: checkpoint()
        observed = transform(points, reference @ symmetry)
        mssd = min(mssd, float(np.linalg.norm(predicted - observed, axis=1).max()))
        if positive and np.all(observed[:, 2] > 1e-8):
            projection = observed @ K.T
            projection = projection[:, :2] / projection[:, 2, None]
            mspd = min(mspd, float(np.linalg.norm(prediction_pixels - projection, axis=1).max()))
    return {"add_m": add, "adi_m": adi, "mssd_m": mssd,
            "mspd_px": mspd if np.isfinite(mspd) else None,
            "projection_status": "measured" if np.isfinite(mspd) else "model vertices are behind the camera"}


class PoseMetrics:
    def __init__(self): self.models = {}

    def score(self, report):
        try:
            inputs = report["inference"]["inputs"]
            source = inputs["files"]["model"]
            path = Path(source["path"]).resolve(strict=True)
            info_path = path.parent / "models_info.json"
            scale = float(inputs["model_scale_m"])
            if not np.isfinite(scale) or scale <= 0:
                raise ValueError("Invalid model-to-metre scale")
            key = str(path), scale, report["dataset"]["object_id"]
            if key not in self.models:
                model_hash = digest(path)
                if model_hash != source["sha256"]:
                    raise ValueError("CAD model changed after pose inference")
                info = read_json(info_path)[str(key[2])]
                points = ply_vertices(path) * scale
                equivalent = symmetries(info, scale)
                diameter = float(info["diameter"]) * scale
                if not np.isfinite(diameter) or diameter <= 0:
                    raise ValueError("Invalid CAD diameter")
                self.models[key] = points, equivalent, diameter, model_hash, digest(info_path)
            points, equivalent, diameter, model_hash, info_hash = self.models[key]
            if model_hash != source["sha256"]:
                raise ValueError("CAD hash differs between benchmark cases")
            provenance = {"source": BOP_SOURCE, "revision": BOP_REVISION, "vertices": len(points),
                "symmetry_transforms": len(equivalent), "continuous_discretization_diameter_fraction": .01,
                "model_sha256": model_hash, "model_info_sha256": info_hash, "model_diameter_m": diameter,
                "point_policy": "all original CAD vertices; no surface subsampling",
                "scope": "fixed-case distances; no VSD or official BOP aggregate score"}
            results = {"status": "measured", "provenance": provenance}
            for method, pose_report in (("foundationpose", report), ("pcl", report.get("pose_comparison", {}).get("pcl", {}))):
                if not pose_report.get("object", {}).get("T_camera_object"):
                    results[method] = {"status": "unavailable", "reason": "No estimated pose"}
                    continue
                errors = distances(points, pose_report["object"]["T_camera_object"], report["reference"]["T_camera_object"],
                                   inputs["camera_matrix"], equivalent)
                results[method] = {"status": "measured", **errors, "mssd_diameter_fraction": errors["mssd_m"] / diameter}
            return results
        except InterruptedError:
            raise
        except (OSError, ValueError, KeyError, TypeError) as error:
            return {"status": "unavailable", "reason": str(error)}
