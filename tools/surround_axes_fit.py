"""Isolated adapter for the original PythonRobotics search on pre-clustered points."""

import json
import os
from pathlib import Path
import sys

import numpy as np


def fit(root):
    os.environ["MPLBACKEND"] = "Agg"
    sys.path.insert(0, str(root))
    from Mapping.rectangle_fitting.rectangle_fitting import LShapeFitting

    model = LShapeFitting()
    model.criteria = model.Criteria.CLOSENESS
    results = []
    groups = json.loads((root / "points.json").read_text())
    for i, group in enumerate(groups):
        if i % 100 == 0:
            print(f"Fitting {i+1}/{len(groups)}", flush=True)
        x, y = np.asarray(group).T
        rect = model._rectangle_search(x, y)
        theta = np.degrees(np.arctan2(rect.b[0], rect.a[0]))
        if rect.c[2] - rect.c[0] < rect.c[3] - rect.c[1]:
            theta += 90
        results.append(float(theta % 180))
    (root / "angles.json").write_text(json.dumps(results, allow_nan=False))


if __name__ == "__main__":
    fit(Path(sys.argv[1]))
