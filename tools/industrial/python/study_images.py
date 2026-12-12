"""Bounded visual evidence for calibration correspondences and feature tracks."""

import cv2
import numpy as np


def match_preview(source, target, rows, output, name):
    # Rows carry original-grid pixels and their fitting/evaluation classification.
    panels, scales = [], []
    for view in (source, target):
        height, width = view.rgb.shape[:2]
        scale = min(600 / width, 300 / height)
        panels.append(cv2.resize(cv2.cvtColor(view.rgb, cv2.COLOR_RGB2BGR), (round(width * scale), round(height * scale))))
        scales.append(scale)
    height = max(panel.shape[0] for panel in panels)
    width = sum(panel.shape[1] for panel in panels)
    image = np.full((height + 60, width, 3), 20, np.uint8)
    offset = 0
    for panel, view in zip(panels, (source, target)):
        image[50:50 + panel.shape[0], offset:offset + panel.shape[1]] = panel
        cv2.putText(image, view.label, (offset + 8, 41), cv2.FONT_HERSHEY_SIMPLEX, .45, (230, 230, 230), 1, cv2.LINE_AA)
        offset += panel.shape[1]
    cv2.putText(image, "Green: fitting   Orange: held-out   Red: outside reprojection limit", (8, 18),
                cv2.FONT_HERSHEY_SIMPLEX, .44, (230, 230, 230), 1, cv2.LINE_AA)
    colors = {"fit": (80, 220, 80), "held": (0, 180, 255), "outside": (70, 70, 240)}
    selected = np.linspace(0, len(rows) - 1, min(len(rows), 80), dtype=int) if rows else []
    for index in selected:
        first, second, state = rows[index]
        a = np.rint(first * scales[0] + [0, 50]).astype(int)
        b = np.rint(second * scales[1] + [panels[0].shape[1], 50]).astype(int)
        color = colors[state]
        cv2.line(image, tuple(a), tuple(b), color, 1, cv2.LINE_AA)
        cv2.circle(image, tuple(a), 2, color, -1, cv2.LINE_AA)
        cv2.circle(image, tuple(b), 2, color, -1, cv2.LINE_AA)
    file = output / name
    if not cv2.imwrite(str(file), image):
        raise ValueError("Could not save the feature correspondence preview")
    return {"label": f"{source.sensor} / {target.sensor} · {source.number}", "file": str(file.resolve()),
            "total_matches": len(rows), "shown_matches": len(selected)}
