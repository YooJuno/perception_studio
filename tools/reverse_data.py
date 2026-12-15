"""Small, pinned front camera and annotation subset of nuScenes trainval."""

from pathlib import Path
import json
import tarfile
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import ijson

if __package__:
    from .parking_data import acquire, TestArchive
else:
    from parking_data import acquire, TestArchive

REVISION = "c2a6deff22771a163e33837f4d44f017cadcb4b4"
BASE = f"https://huggingface.co/datasets/Xiaodong/Nuscenes-v1.0-trainval-CAM_FRONT/resolve/{REVISION}/"
TOTAL = 5072500997
SCENES = ("0778", "0731", "0945")
PARTS = {
    "metadata.tgz": (
        BASE + "v1.0-trainval_meta.tgz",
        None,
        461179800,
        "668f991320b28832cb0d89fa4c6ea170682e523337eada585dab3be40d4c322d",
    ),
    "front.tail": (
        BASE + "samples.zip",
        TOTAL - 8000000,
        8000000,
        "c3d88453922f46fc98e148c552356d92d736e511bcbe53b4a5386041848a36b9",
    ),
    "0731.bin": (
        BASE + "samples.zip?part=0731",
        1036308739,
        8701751,
        "45ed5134638fe52d6f8a5422ced9e78b48ba2a8bf4cf28886adf64886a1b27ec",
    ),
    "0778.bin": (
        BASE + "samples.zip?part=0778",
        1233111333,
        7225921,
        "d9d939faad912375767c42b7dfdd1bb88759be6c64ac6a6e1d3bef1973e88dbf",
    ),
    "0945.bin": (
        BASE + "samples.zip?part=0945",
        3427782067,
        7128843,
        "2439eea3ec3159cfd3d0a63004d7742aab04efbf334fa8ff4295c31ca698c460",
    ),
}


class Parts:
    def __init__(self, paths):
        self.blocks = [(PARTS[k][1], v.read_bytes()) for k, v in paths.items() if k.endswith(".bin")]

    def seek(self, pos):
        self.pos = pos

    def read(self, size):
        for start, data in self.blocks:
            offset = self.pos - start
            if 0 <= offset <= len(data) - size:
                return data[offset : offset + size]
        raise ValueError("Frame outside the requested nuScenes drives")


def subset(path, files):
    # The pinned tar orders camera data before annotations and sample records.
    stamps = {int(name[-20:-4]) for name in files}
    poses, cameras, labels, drives = {}, {}, {}, {}
    tables = {}
    with tarfile.open(path, "r|gz", bufsize=2**20) as archive:
        for item in archive:
            if not item.name.startswith("v1.0-trainval/") or not item.name.endswith(".json"):
                continue
            table = item.name.split("/")[-1][:-5]
            print("Reading", table, flush=True)
            stream = archive.extractfile(item)
            if table in ("scene", "category", "instance", "calibrated_sensor"):
                tables[table] = {r["token"]: r for r in json.load(stream)}
            elif table == "ego_pose":
                poses = {
                    r["token"]: r
                    for r in ijson.items(stream, "item", use_float=True)
                    if r["timestamp"] in stamps
                }
            elif table == "sample_data":
                for row in ijson.items(stream, "item", use_float=True):
                    if row["filename"] in files and row["is_key_frame"]:
                        cameras[row["sample_token"]] = row
            elif table == "sample_annotation":
                for row in ijson.items(stream, "item", use_float=True):
                    if row["sample_token"] in cameras:
                        cat = tables["instance"][row["instance_token"]]["category_token"]
                        row["category"] = tables["category"][cat]["name"]
                        labels.setdefault(row["sample_token"], []).append(row)
            elif table == "sample":
                for row in json.load(stream):
                    scene = tables["scene"][row["scene_token"]]["name"]
                    if scene[6:] not in SCENES:
                        continue
                    key = row["token"]
                    cam = cameras[key]
                    drives.setdefault(scene[6:], []).append(
                        dict(
                            sample=key,
                            timestamp=cam["timestamp"],
                            filename=cam["filename"],
                            calibration=tables["calibrated_sensor"][cam["calibrated_sensor_token"]],
                            pose=poses[cam["ego_pose_token"]],
                            annotations=labels[key],
                        )
                    )
                break
    for scene in SCENES:
        rows = drives[scene]
        rows.sort(key=lambda r: r["timestamp"])
        if len(rows) != next(
            s["nbr_samples"] for s in tables["scene"].values() if s["name"] == "scene-" + scene
        ):
            raise ValueError("Incomplete nuScenes scene")
    return drives


def prepare(root):
    paths = {k: acquire(root, k, PARTS, TOTAL) for k in PARTS}
    parts = Parts(paths)
    cache = root / f"{REVISION}-v1.json"
    (root / "images").mkdir(exist_ok=True)
    with ZipFile(TestArchive(parts, paths["front.tail"].read_bytes(), TOTAL, TOTAL)) as z, TemporaryDirectory(
        dir=root
    ) as work:
        if not cache.exists():
            files = {
                f.filename
                for f in z.infolist()
                if f.filename.endswith(".jpg")
                and any(start <= f.header_offset < start + len(data) for start, data in parts.blocks)
            }
            drives = subset(paths["metadata.tgz"], files)
            staged = Path(work) / "metadata.json"
            staged.write_text(json.dumps(drives))
            staged.replace(cache)
        else:
            drives = json.loads(cache.read_bytes())
        for rows in drives.values():
            for row in rows:
                name = str(int(row["timestamp"])) + ".jpg"
                staged = Path(work) / name
                staged.write_bytes(z.read(row["filename"]))
                staged.replace(root / "images" / name)
    return drives
