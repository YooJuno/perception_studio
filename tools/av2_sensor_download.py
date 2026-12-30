"""Download individual official Argoverse 2 Sensor assets for a Studio replay."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from hashlib import file_digest, md5, sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen
from xml.etree import ElementTree
import re
import shutil

import numpy as np
from av2.datasets.sensor.constants import RingCameras
from av2.utils.synchronization_database import SynchronizationDB, find_closest_integer_in_ref_arr

if __package__:
    from .recording_progress import report_progress
    from .av2_examples import SCENES, log_id as resolve_log
    from .nuscenes_download import install_lock, tls_context
else:
    from recording_progress import report_progress
    from av2_examples import SCENES, log_id as resolve_log
    from nuscenes_download import install_lock, tls_context


STORE = "https://argoverse.s3.amazonaws.com"
META = ("annotations.feather", "city_SE3_egovehicle.feather", "calibration/egovehicle_SE3_sensor.feather",
        "calibration/intrinsics.feather")
LIDAR = "sensors/lidar/"
CAMERAS = {camera.value: f"sensors/cameras/{camera.value}/" for camera in RingCameras}


@dataclass(frozen=True)
class Asset:
    key: str
    size: int
    etag: str


def list_assets(prefix, context):
    query = {"list-type": 2, "prefix": prefix}
    result = {}
    while True:
        with urlopen(f"{STORE}/?{urlencode(query)}", context=context, timeout=25) as reply:
            page = ElementTree.fromstring(reply.read(4*1024*1024))
        for item in page.findall("{*}Contents"):
            key = item.findtext("{*}Key", "")
            etag = item.findtext("{*}ETag", "").strip('"')
            size = int(item.findtext("{*}Size", "0"))
            if not key.startswith(prefix) or not re.fullmatch(r"[0-9a-f]{32}", etag) or not 0 < size <= 32*1024**2:
                raise ValueError(f"Unexpected object in the AV2 Sensor listing: {key}")
            result[key] = Asset(key,size,etag)
        continuation = page.findtext("{*}NextContinuationToken")
        if not continuation:
            return result
        query["continuation-token"] = continuation


def check(path, asset):
    if not path.is_file() or path.stat().st_size != asset.size:
        return False
    with path.open("rb") as source:
        return file_digest(source,lambda: md5(usedforsecurity=False)).hexdigest() == asset.etag


def fetch(root, prefix, asset, context):
    relative = asset.key.removeprefix(prefix)
    target = root / relative
    if not target.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Invalid AV2 Sensor path: {relative}")
    if check(target,asset):
        return
    target.parent.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile(dir=target.parent,prefix=".av2-",delete=False) as out:
        pending = Path(out.name)
        try:
            request = Request(f"{STORE}/{quote(asset.key,safe='/')}",headers={"If-Match":f'"{asset.etag}"'})
            with urlopen(request,context=context,timeout=30) as response:
                remaining = asset.size
                while remaining and (chunk := response.read(min(remaining,1024**2))):
                    out.write(chunk)
                    remaining -= len(chunk)
                if remaining or response.read(1):
                    raise ValueError(f"The AV2 object length changed: {relative}")
            out.close()
            if not check(pending,asset):
                raise ValueError(f"Could not verify the AV2 Sensor asset {relative}")
            pending.replace(target)
        finally:
            out.close()
            pending.unlink(missing_ok=True)


def capture_assets(objects, prefix, extension):
    return {int(relative.removeprefix(prefix).removesuffix(extension)): asset
            for relative,asset in objects.items()
            if relative.startswith(prefix) and relative.endswith(extension)
            and relative.removeprefix(prefix).removesuffix(extension).isdigit()}


def download_log(home, scene, limit=None):
    log_id = resolve_log(scene)
    root = home / "raw" / log_id
    root.mkdir(parents=True,exist_ok=True)
    prefix = f"datasets/av2/sensor/val/{log_id}/"
    context = tls_context()
    with install_lock(root / ".lock",wait=True), ThreadPoolExecutor(max_workers=10) as pool:
        report_progress("Counting sensor files")
        print("Counting Argoverse 2 sensor files…",flush=True)
        objects = {key.removeprefix(prefix):value for key,value in list_assets(prefix,context).items()}
        lidar = capture_assets(objects,LIDAR,".feather")
        times = sorted(lidar)[:limit]
        if not times:
            raise ValueError("No LiDAR scans were published for this AV2 log")
        chosen = {lidar[time] for time in times}
        chosen.update(objects[name] for name in META)
        for channel in CAMERAS.values():
            camera = capture_assets(objects,channel,".jpg")
            if not camera:
                raise ValueError(f"The AV2 log is missing a ring camera: {channel}")
            stamps = np.array(sorted(camera),dtype=np.int64)
            for scan in times:
                stamp, gap = find_closest_integer_in_ref_arr(scan,stamps)
                if gap <= SynchronizationDB.MAX_LIDAR_RING_CAM_TIMESTAMP_DIFF:
                    chosen.add(camera[stamp])
        assets = sorted(chosen,key=lambda asset: asset.key)
        needed = sum(asset.size for asset in assets if not (root/asset.key.removeprefix(prefix)).is_file())
        if needed > shutil.disk_usage(root).free:
            raise ValueError(f"Free at least {(needed//1024**2)+1} MB for this Argoverse 2 recording")
        total = sum(asset.size for asset in assets)
        verified = 0
        for count,_ in enumerate(pool.map(lambda asset: fetch(root,prefix,asset,context),assets),1):
            # pool.map yields in asset order. Include validated cache hits in the on-disk total.
            verified += assets[count-1].size
            report_progress("Sensor files ready", verified, total)
            if count == 1 or count % 24 == 0 or count == len(assets):
                print(f"Argoverse 2 files {count}/{len(assets)}",flush=True)
        report_progress("Synchronizing sensors", received=verified)
        manifest = root / f"assets-{len(times)}.json"
        content = json.dumps([dict(key=asset.key,size=asset.size,etag=asset.etag) for asset in assets],
                             separators=(",",":")).encode()
        pending = manifest.with_suffix(".pending")
        pending.write_bytes(content)
        pending.replace(manifest)
    return root, times, {"source":f"{STORE}/{prefix}","objects":len(assets),"available_scans":len(lidar),
                         "asset_manifest":str(manifest),"asset_manifest_sha256":sha256(content).hexdigest(),
                         "bytes":sum(asset.size for asset in assets),"scans":len(times)}
