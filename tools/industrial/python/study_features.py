"""Shared image matching with verified learned models in an isolated worker."""

import json
import os
from pathlib import Path
import subprocess
import time

import cv2
import numpy as np

from study_progress import checkpoint


def checked_pairs(row, source, target):
    ids = np.asarray(row["keypoint_ids0"], dtype=np.int64)
    first = np.asarray(row["points0"], dtype=np.float64).reshape(-1, 2)
    second = np.asarray(row["points1"], dtype=np.float64).reshape(-1, 2)
    if ids.ndim != 1 or len(ids) != len(first) or len(ids) != len(second) or len(ids) > 1024:
        raise ValueError("Invalid learned feature correspondence count")
    if len(set(ids.tolist())) != len(ids) or np.any(ids < 0) or np.any(ids >= 1024) or not np.isfinite(first).all() or not np.isfinite(second).all():
        raise ValueError("Invalid learned feature indices or coordinates")
    for points, view in ((first, source), (second, target)):
        height, width = view.depth.shape
        if np.any(points < 0) or np.any(points >= [width, height]):
            raise ValueError("Learned feature coordinates do not match the original image grid")
    return [(int(index), a, b) for index, a, b in zip(ids, first, second)]


class FeaturePairs:
    def __init__(self, pairs, options, output):
        self.method = options.get("feature_method", "sift")
        self.cache, self.learned = {}, {}
        self.provenance = {"method": self.method}
        if self.method not in ("sift", "orb", "lightglue"):
            raise ValueError("Select sift, orb or lightglue for image features")
        self.detector = None
        if self.method == "lightglue":
            self._prepare(pairs, options, output)
        else:
            self.detector = cv2.SIFT_create(nfeatures=6000, contrastThreshold=.02) if self.method == "sift" else cv2.ORB_create(nfeatures=6000)

    def _prepare(self, pairs, options, output):
        from matching_assets import MODEL_ID, verify_assets
        model = Path(options.get("matcher_directory", Path(options.get("model_cache", Path.home() / ".local/share/perception-studio/datasets/industrial")) / MODEL_ID))
        verify_assets(model)
        python = model / "runtime" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        if not python.is_file():
            raise ValueError("Download SuperPoint + LightGlue from Downloads first")
        folder = output / "features"
        folder.mkdir()
        saved = {}
        for source, target in pairs:
            for view in (source, target):
                if view.label in saved:
                    continue
                stem = str(len(saved))
                image, mask = folder / (stem + ".png"), folder / (stem + "-mask.png")
                if not cv2.imwrite(str(image), cv2.cvtColor(view.rgb, cv2.COLOR_RGB2BGR)) or not cv2.imwrite(str(mask), view.mask.astype(np.uint8) * 255):
                    raise ValueError("Could not snapshot feature matching inputs")
                saved[view.label] = str(image), str(mask)
        request = {"pairs": [{"source": a.label, "target": b.label,
            "image0": saved[a.label][0], "mask0": saved[a.label][1],
            "image1": saved[b.label][0], "mask1": saved[b.label][1]} for a, b in pairs]}
        request_path, reply = folder / "request.json", folder / "result.json"
        request_path.write_text(json.dumps(request))
        checkpoint("Matching original SuperPoint + LightGlue features on CPU")
        command = [str(python), str(Path(__file__).with_name("matching_worker.py")), str(model), str(request_path), str(reply)]
        started = time.monotonic()
        with (folder / "worker.log").open("w") as log, subprocess.Popen(command, stdout=log, stderr=log) as process:
            try:
                while process.poll() is None:
                    checkpoint()
                    if time.monotonic() - started > 300:
                        raise TimeoutError("Learned feature matching timed out; select fewer views")
                    time.sleep(.1)
            finally:
                if process.poll() is None:
                    process.kill(); process.wait()
        if not reply.is_file():
            raise ValueError(f"Learned feature worker failed; see {folder / 'worker.log'}")
        result = json.loads(reply.read_text())
        if "error" in result:
            raise ValueError("Learned feature matching: " + result["error"])
        if process.returncode or len(result["pairs"]) != len(pairs):
            raise ValueError("Learned feature worker returned incomplete pairs")
        identities = {}
        for row, (source, target) in zip(result["pairs"], pairs):
            if (row["source"], row["target"]) != (source.label, target.label):
                raise ValueError("Learned feature pair identity changed")
            checked = checked_pairs(row, source, target)
            for index, first, _ in checked:
                key = source.label, index
                if key in identities and not np.allclose(identities[key], first, atol=1e-4, rtol=0):
                    raise ValueError("Learned anchor feature identity changed between target images")
                identities[key] = first
            self.learned[source.label, target.label] = checked
        self.provenance.update(result["provenance"], elapsed_ms=result["elapsed_ms"])

    def _detect(self, view):
        if view.label not in self.cache:
            self.cache[view.label] = self.detector.detectAndCompute(cv2.cvtColor(view.rgb, cv2.COLOR_RGB2GRAY), view.mask.astype(np.uint8) * 255)
        key, description = self.cache[view.label]
        if description is None:
            raise ValueError("No anchor image features" if not self.cache or len(self.cache) == 1 else "No image features in the selected region")
        return key, description

    def pair(self, source, target):
        if self.method == "lightglue":
            return self.learned[source.label, target.label]
        key, description = self._detect(source)
        other, descriptors = self._detect(target)
        matcher = cv2.BFMatcher(cv2.NORM_L2 if self.method == "sift" else cv2.NORM_HAMMING)
        reverse = {match.queryIdx: match.trainIdx for match in matcher.match(descriptors, description)}
        pairs = [a for matches in matcher.knnMatch(description, descriptors, k=2) if len(matches) == 2
                 for a, b in [matches] if a.distance < .8 * b.distance and reverse.get(a.trainIdx) == a.queryIdx]
        return [(match.queryIdx, np.asarray(key[match.queryIdx].pt), np.asarray(other[match.trainIdx].pt))
                for match in sorted(pairs, key=lambda row: row.queryIdx)]
