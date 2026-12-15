"""Adapter for the upstream VPS-Net entrance, angle and stall geometry model."""

import io
from zipfile import ZipFile

import cv2
import numpy as np

if __package__:
    from .parking_data import acquire, VPS_REVISION
else:
    from parking_data import acquire, VPS_REVISION


def load_detector(root, work, device):
    # load_classifier has already installed the checked VPS-Net archive on sys.path.
    import torch
    from vps_detect.ps_detect import PsDetect, Darknet
    from utils.utils import compute_four_points

    config = work / ("VPS-Net-" + VPS_REVISION) / "config/ps-4.cfg"

    class PortableDetector(PsDetect):
        def __init__(self):
            self.img_size = 416
            self.device = device
            self.model_yolov3 = Darknet(str(config), img_size=self.img_size)
            with ZipFile(acquire(root, "vps-weights.zip")) as archive:
                state = torch.load(
                    io.BytesIO(archive.read("weights/yolov3_4.pth")), weights_only=True, map_location="cpu"
                )
            self.model_yolov3.load_state_dict(state)
            self.model_yolov3.to(device).eval()

    detector = PortableDetector()

    @torch.inference_mode()
    def predict(image):
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        polygons, angles = [], []
        # Upstream fallback sums 8-bit intensities in a Python loop. NumPy 2 may
        # overflow there; feed the same normalized float image to both stages.
        for a, b, degree in detector.detect_ps(rgb.astype(np.float32) / 255, 0.9, 0.5):
            if not np.isfinite([a, b]).all() or np.linalg.norm(b - a) < 1:
                continue
            polygons.append(compute_four_points(degree, a, b))
            angles.append(int(degree))
        return polygons, angles

    return predict


def score_angles(report):
    for row in report["frames"]:
        row["angle_errors"] = []
        for i, j in row["pairs"]:
            predicted, truth = row["angles"][i], row["truth_angles"][j]
            error = abs(predicted - truth)
            if error > 10:
                row["angle_errors"].append(i)
            for key in ("All", row["group"]):
                scores = report["metrics"][key].setdefault(
                    "angles", dict(matched=0, within_10=0, total_error=0)
                )
                scores["matched"] += 1
                scores["within_10"] += int(error <= 10)
                scores["total_error"] += error
