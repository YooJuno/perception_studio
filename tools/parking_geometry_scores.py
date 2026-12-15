"""Compare matched parking-slot geometry with the annotated marking lines."""

import math

import numpy as np

MODELS = {
    "vps": ("detected", "pairs"),
    "markings": ("markings", "marking_pairs"),
    "temporal": ("temporal", "temporal_pairs"),
    "causal": ("causal", "causal_pairs"),
}


def geometry_error(predicted, marked, ppm):
    p, q = (np.asarray(c, dtype=float) for c in (predicted, marked))
    if p.shape != (4, 2) or q.shape != (4, 2) or not np.isfinite([p, q]).all():
        return None
    # Directed centerline from the entrance to the far edge of each slot.
    a, b = (c[2:].mean(axis=0) - c[:2].mean(axis=0) for c in (p, q))
    if np.linalg.norm(a) < 1 or np.linalg.norm(b) < 1:
        return None
    direction = math.degrees(math.atan2(abs(a[0]*b[1] - a[1]*b[0]), a @ b))
    width = abs(np.linalg.norm(p[1]-p[0]) - np.linalg.norm(q[1]-q[0])) / ppm
    return dict(direction_deg=direction, width_m=float(width))


def score_geometry(rows, metrics, ppm):
    for method, (prediction_key, pair_key) in MODELS.items():
        all_errors = []
        for row in rows:
            refs = row.get("truth_polygons")
            if refs is None or row[pair_key] is None:
                continue
            errors = []
            for i, j in row[pair_key]:
                if refs[j] is None:
                    continue
                box = row[prediction_key][i]["polygon"]
                if (error := geometry_error(box, refs[j], ppm)) is not None:
                    errors.append(dict(prediction=i, reference=j, **error))
            if errors:
                row.setdefault("geometry", {})[method] = errors
                all_errors.extend(errors)
        if all_errors:
            angles = [error["direction_deg"] for error in all_errors]
            widths = [error["width_m"] for error in all_errors]
            metrics[method]["geometry"] = dict(
                matched=len(all_errors),
                direction_median=float(np.median(angles)),
                direction_p90=float(np.percentile(angles, 90)),
                wrong_side=sum(angle > 90.0 for angle in angles),
                width_median=float(np.median(widths)),
            )
