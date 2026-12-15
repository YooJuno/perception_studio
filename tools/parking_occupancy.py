"""VPS-Net classification on detected entrances, with separate extended PS2.0 labels."""

import io
from pathlib import Path
import sys
from zipfile import ZipFile
import cv2
import numpy as np
from scipy.io import loadmat

if __package__:
    from .parking_data import acquire, VPS_REVISION
else:
    from parking_data import acquire, VPS_REVISION


def load_classifier(root, work, device):
    import torch
    from torchvision import transforms

    with ZipFile(acquire(root, "vps-src.zip")) as src:
        src.extractall(work)
    sys.path.insert(0, str(work / ("VPS-Net-" + VPS_REVISION)))
    from vps_detect.vps_classify import vpsClassify, CustomizedAlexNet
    from utils.utils import compute_two_points

    with ZipFile(acquire(root, "vps-weights.zip")) as archive:
        state = torch.load(
            io.BytesIO(archive.read("weights/Customized.pth")), weights_only=True, map_location="cpu"
        )

    class PortableClassifier(vpsClassify):
        # Keep original inference and preprocessing. The upstream loader assumes a CUDA host.
        def __init__(self):
            self.device = device
            self.model_customized = CustomizedAlexNet()
            self.model_customized.load_state_dict(state)
            self.model_customized.to(device).eval()
            self.transform = transforms.Compose(
                [
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ]
            )

    classifier = PortableClassifier()

    @torch.inference_mode()
    def classify(image, entrances, polygons=None):
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        answers = []
        for index, entrance in enumerate(entrances):
            if polygons is None:
                a, b = np.array(entrance).reshape(2, 2) * 600 - 0.5
                # DMPR-PS gives directed endpoints, but does not predict an angle.
                c, d = compute_two_points(90, a, b)
                polygon = np.rint([a, b, c, d]).astype(np.int32)
            else:
                polygon = polygons[index]
            try:
                with np.errstate(divide="ignore", invalid="ignore"):
                    status = classifier.vps_classify(rgb, polygon.copy())
            except (cv2.error, ZeroDivisionError, OverflowError, ValueError):
                status = None
            answers.append(dict(state=status, polygon=polygon.tolist()))
        return answers

    return classify


def evaluate_occupancy(root, report):
    # Attach extended annotations only after all slot detections and classifications.
    with ZipFile(acquire(root, "vps-labels.zip")) as archive:
        labels = io.BytesIO(archive.read("annotation_vps/ps2.0.zip"))
    with ZipFile(labels) as annotations:
        for frame in report["frames"]:
            path = "ps2.0/testing_vps/all/" + Path(frame["image"]).stem + ".mat"
            data = loadmat(io.BytesIO(annotations.read(path)))
            truth = {}
            for a, b, kind, *_ in data["slots"]:
                ends = (np.asarray(data["marks"])[[int(a) - 1, int(b) - 1], :2].flatten() - 0.5) / 600
                truth[tuple(np.round(ends, 5))] = int(kind)
            frame["status"] = [truth.get(tuple(np.round(e, 5))) for e in frame["truth"]]
            frame["errors"] = []
            for key in ("All", frame["group"]):
                scores = report["metrics"][key].setdefault(
                    "occupancy",
                    dict(
                        correct=0,
                        classified=0,
                        excluded=0,
                        false_free=0,
                        false_busy=0,
                        unknown=0,
                        occupied=0,
                        vacant=0,
                    ),
                )
                for i, j in frame["pairs"]:
                    actual = frame["status"][j]
                    prediction = frame["occupancy"][i]["state"]
                    if actual not in (0, 1):
                        scores["excluded"] += 1
                    elif prediction is None:
                        scores["unknown"] += 1
                    else:
                        scores["classified"] += 1
                        scores["occupied" if actual else "vacant"] += 1
                        if prediction == actual:
                            scores["correct"] += 1
                        else:
                            scores["false_free" if actual else "false_busy"] += 1
                            if key == "All":
                                frame["errors"].append(i)
    report["vps_revision"] = VPS_REVISION
