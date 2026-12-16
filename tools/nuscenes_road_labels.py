"""Project the official nuScenes road map onto recorded cameras and an ego grid."""

import argparse
from hashlib import sha256 as new_sha256
import json
from pathlib import Path
import signal
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

import cv2
import numpy as np

if __package__:
    from .fusion_comparison import checked_capture, read_json, sha256, write_json
    from .nuscenes_download import cancel, download, install_lock
    from .perception_data import nusc
else:
    from fusion_comparison import checked_capture, read_json, sha256, write_json
    from nuscenes_download import cancel, download, install_lock
    from perception_data import nusc


MAP_NAME = "nuScenes-map-expansion-v1.3.zip"
MAP_URL = f"https://d36yt3mvayqw5m.cloudfront.net/public/v1.0/{MAP_NAME}"
MAP_BYTES = 398535531
MAP_SHA256 = "9dbc80a095b6b28d9b79fc9a43471a750dc92ca78c6d0db288fd92b34be5a144"
LOCATIONS = ("boston-seaport", "singapore-onenorth", "singapore-queenstown", "singapore-hollandvillage")
LINE_LAYERS = ("lane_divider", "road_divider", "ped_crossing")
GRID_SIZE = 320
CELL_M = .25
HALF_M = GRID_SIZE * CELL_M / 2
CELL_CENTERS = (np.arange(GRID_SIZE) + .5) * CELL_M - HALF_M
NEAR_M = .2
DEPTH_PIXEL_CELL = 8
DEPTH_MARGIN_M = .75


def verify_archive(archive):
    if archive.stat().st_size != MAP_BYTES or sha256(archive) != MAP_SHA256:
        raise ValueError(f"The nuScenes map archive does not match v1.3: {archive}")


def map_archive(cache):
    cache.mkdir(parents=True, exist_ok=True)
    archive = cache / MAP_NAME
    with install_lock(cache / ".download.lock"):
        if archive.exists():
            try:
                verify_archive(archive)
                return archive
            except ValueError:
                print("Replacing the invalid cached nuScenes map archive.", flush=True)
        partial = cache / (MAP_NAME + ".part")
        state = partial.with_suffix(partial.suffix + ".json")
        download(partial, MAP_URL, label="nuScenes road map", max_bytes=MAP_BYTES)
        try:
            verify_archive(partial)
        except ValueError:
            partial.unlink(missing_ok=True)
            state.unlink(missing_ok=True)
            raise
        partial.replace(archive)
        state.unlink(missing_ok=True)
    return archive


def rings(document, polygon):
    return [document.points(polygon["exterior_node_tokens"]),
            *[document.points(hole["node_tokens"]) for hole in polygon.get("holes", [])]]


def edges(points, closed=False):
    if closed:
        points = np.concatenate((points, points[:1]))
    return np.stack((points[:-1], points[1:]), axis=1)


class RoadMap:
    def __init__(self, data):
        if data.get("version") != "1.3":
            raise ValueError("Expected the official nuScenes v1.3 map JSON")
        self.nodes = {row["token"]: (row["x"], row["y"]) for row in data["node"]}
        lines = {row["token"]: row["node_tokens"] for row in data["line"]}
        polygons = {row["token"]: row for row in data["polygon"]}
        self.lines = {layer: np.asarray([pair for row in data[layer]
                      for pair in edges(self.points(lines[row["line_token"]]))]).reshape(-1, 2, 2)
                      for layer in LINE_LAYERS[:2]}
        self.lines["ped_crossing"] = np.asarray([pair for row in data["ped_crossing"]
                                              for ring in rings(self, polygons[row["polygon_token"]])
                                              for pair in edges(ring, closed=True)]).reshape(-1, 2, 2)
        area_tokens = dict.fromkeys(token for entry in data["drivable_area"] for token in entry["polygon_tokens"])
        self.areas = [rings(self, polygons[token]) for token in area_tokens]
        self.area_bounds = np.asarray([(area[0].min(axis=0), area[0].max(axis=0)) for area in self.areas]).reshape(-1, 2, 2)

    def points(self, tokens):
        return np.asarray([self.nodes[token] for token in tokens], dtype=float).reshape(-1, 2)


def read_map(archive, location):
    with ZipFile(archive) as source:
        entry = source.getinfo(f"expansion/{location}.json")
        if not 0 < entry.file_size < 32 * 1024**2:
            raise ValueError("Unexpected nuScenes map geometry size")
        with source.open(entry) as stream:
            return RoadMap(json.load(stream))


def ego_grid(frame):
    pose = np.asarray(frame["world_from_ego"], dtype=float)
    heading = pose[:2, 0]
    norm = np.linalg.norm(heading)
    if norm < 1e-9:
        raise ValueError("The ego pose has no horizontal forward direction")
    x, y = heading / norm
    return np.array([[x, -y], [y, x]]), pose[:2, 3]


def within(edges_world, center):
    # The square ego patch can be rotated by any yaw in the world plane.
    reach = HALF_M * np.sqrt(2)
    return np.all(edges_world.max(axis=1) >= center - reach, axis=1) & np.all(edges_world.min(axis=1) <= center + reach, axis=1)


def fill_ring(mask, ring):
    start, end = ring, np.roll(ring, -1, axis=0)
    # Intersections with the horizontal ray from each row's cell centers.
    rows, edges = np.nonzero((start[:, 1] > CELL_CENTERS[:, None]) != (end[:, 1] > CELL_CENTERS[:, None]))
    if not len(rows):
        return
    a, b = start[edges], end[edges]
    crossings = a[:, 0] + (b[:, 0] - a[:, 0]) * (CELL_CENTERS[rows] - a[:, 1]) / (b[:, 1] - a[:, 1])
    columns = np.searchsorted(CELL_CENTERS, crossings)
    switches = np.zeros((GRID_SIZE, GRID_SIZE + 1), dtype=np.uint8)
    np.bitwise_xor.at(switches, (rows, columns), 255)
    mask ^= np.bitwise_xor.accumulate(switches[:, :-1], axis=1)


def grid_area(road_map, rotation, origin):
    mask = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.uint8)
    for selected, polygon in zip(within(road_map.area_bounds, origin), road_map.areas):
        if not selected:
            continue
        area = np.zeros_like(mask)
        for ring in polygon:
            fill_ring(area, (ring - origin) @ rotation)
        mask |= area
    contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    boundaries = []
    for contour in contours:
        pairs = edges(contour.reshape(-1, 2), closed=True)
        # The patch borders are a crop, not a road boundary.
        border = np.any((pairs[:, 0] == pairs[:, 1]) & ((pairs[:, 0] == 0) | (pairs[:, 0] == GRID_SIZE - 1)), axis=1)
        boundaries.extend(pairs[~border])
    ego = (np.asarray(boundaries).reshape(-1, 2, 2) + .5) * CELL_M - HALF_M
    return mask, ego @ rotation.T + origin


def depth_grid(optical, intrinsic, width, height):
    optical = optical[optical[:, 2] >= NEAR_M]
    projected = optical @ intrinsic.T
    pixels = projected[:, :2] / projected[:, 2:3]
    inside = np.all(pixels >= 0, axis=1) & (pixels[:, 0] < width) & (pixels[:, 1] < height)
    cells = (pixels[inside] / DEPTH_PIXEL_CELL).astype(np.int32)
    shape = ((height + DEPTH_PIXEL_CELL - 1) // DEPTH_PIXEL_CELL, (width + DEPTH_PIXEL_CELL - 1) // DEPTH_PIXEL_CELL)
    depth = np.full(shape, np.inf)
    count = np.zeros(shape, dtype=np.int32)
    indices = cells[:, 1], cells[:, 0]
    np.minimum.at(depth, indices, optical[inside, 2])
    np.add.at(count, indices, 1)
    return depth, count


def sample_edges(lines):
    # Short segments keep the depth hint local and preserve breaks between vectors.
    delta = lines[:, 1] - lines[:, 0]
    count = np.maximum(1, np.ceil(np.linalg.norm(delta, axis=1)).astype(int))
    index = np.repeat(np.arange(len(lines)), count)
    start = (np.arange(len(index)) - np.repeat(np.cumsum(count) - count, count)) / count[index]
    offsets = np.stack((start, start + 1 / count[index]), axis=1)
    return lines[index, 0, None] + delta[index, None] * offsets[..., None]


def clip_ego_edges(lines):
    start_all = lines[:, 0]
    delta_all = lines[:, 1] - start_all
    start,delta = start_all[:,:2],delta_all[:,:2]
    parallel = delta == 0
    outside = np.any(parallel & (np.abs(start) > HALF_M), axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        enter = (-HALF_M - start) / delta
        leave = (HALF_M - start) / delta
    first = np.maximum(0, np.where(parallel, -np.inf, np.minimum(enter, leave)).max(axis=1))
    last = np.minimum(1, np.where(parallel, np.inf, np.maximum(enter, leave)).min(axis=1))
    keep = ~outside & (last > first) & np.any(~parallel, axis=1)
    selected = start_all[keep, None] + delta_all[keep, None] * np.stack((first[keep], last[keep]), axis=1)[..., None]
    selected[...,:2] = np.clip(selected[...,:2], -HALF_M, HALF_M)
    return selected


def project_edges(optical, intrinsic, size, depth, count):
    width, height = size
    optical = optical[np.any(optical[:, :, 2] >= NEAR_M, axis=1)].copy()
    for start in (0, 1):
        hidden = optical[:, start, 2] < NEAR_M
        a, b = optical[hidden, start], optical[hidden, 1 - start]
        optical[hidden, start] = a + (b - a) * ((NEAR_M - a[:, 2]) / (b[:, 2] - a[:, 2]))[:, None]
    homogeneous = optical @ intrinsic.T
    pixels = homogeneous[..., :2] / homogeneous[..., 2, None]
    integer = np.rint(pixels).astype(np.int32)
    midpoint = homogeneous.mean(axis=1)
    midpoint = midpoint[:, :2] / midpoint[:, 2, None]
    normal, occluded = [], []
    for position, segment in enumerate(integer):
        inside, a, b = cv2.clipLine((0, 0, width, height), tuple(segment[0]), tuple(segment[1]))
        if not inside or a == b:
            continue
        x, y = midpoint[position]
        nearer = False
        if 0 <= x < width and 0 <= y < height:
            cell = int(y) // DEPTH_PIXEL_CELL, int(x) // DEPTH_PIXEL_CELL
            nearer = count[cell] >= 2 and depth[cell] + DEPTH_MARGIN_M < optical[position, :, 2].mean()
        (occluded if nearer else normal).append([*a, *b])
    return {"projected": normal, "depth_occluded": occluded}


def frame_labels(frame, road_map, destination):
    rotation, origin = ego_grid(frame)
    mask, boundary = grid_area(road_map, rotation, origin)
    lines = {name: lines[within(lines, origin)] for name, lines in road_map.lines.items()}
    lines["drivable_boundary"] = boundary
    ego_vectors = {name: clip_ego_edges((segments - origin) @ rotation) for name, segments in lines.items()}
    world = {name: sample_edges(segments @ rotation.T + origin) for name, segments in ego_vectors.items()}
    lidar_from_world = np.linalg.inv(np.asarray(frame["world_from_lidar"]))
    scan = np.fromfile(frame["lidar"], dtype="<f4").reshape(-1, 5)[:, :3]
    scan = scan[np.isfinite(scan).all(axis=1)]
    cameras = {}
    for camera in frame["cameras"]:
        from_lidar = np.asarray(camera["T_camera_source"])
        from_world = from_lidar @ lidar_from_world
        intrinsic = np.asarray(camera["K"])
        size = camera["image_size"]
        depth, count = depth_grid(scan @ from_lidar[:3, :3].T + from_lidar[:3, 3], intrinsic, *size)
        # The official expansion is a planar XY map with global ground z=0.
        layers = {name: project_edges(lines @ from_world[:3, :2].T + from_world[:3, 3], intrinsic, size, depth, count)
                  for name, lines in world.items()}
        cameras[camera["camera_id"]] = {"image_size": size, "layers": layers}
    relative = f"bev/{frame['frame']}.png"
    if not cv2.imwrite(str(destination / relative), mask):
        raise OSError("Could not write the drivable-area mask")
    world_from_bev = np.eye(3)
    world_from_bev[:2, :2], world_from_bev[:2, 2] = rotation, origin
    return {"scene": frame["scene"], "timestamp_ns": frame["timestamp_ns"], "cameras": cameras,
            "bev_drivable": relative, "bev_sha256": sha256(destination / relative),
            "drivable_cells": int(np.count_nonzero(mask)),
            "world_xy_from_bev": world_from_bev.tolist(),
            "bev_vectors_xy_m": {name: np.round(segments.reshape(-1, 4), 5).tolist()
                                 for name, segments in ego_vectors.items()}}


def scene_manifest_sha256(manifest, scene):
    digest = new_sha256()
    count = 0
    with manifest.open("rb") as stream:
        for line in stream:
            if line.strip() and json.loads(line)["scene"] == scene:
                digest.update(line.removesuffix(b"\n").removesuffix(b"\r") + b"\n")
                count += 1
    if not count:
        raise ValueError("Road label scene is missing from the recording")
    return digest.hexdigest()


def map_locations(root, release, scenes):
    logs = nusc._index(nusc._records(root / release / "log.json"), "token", "nuScenes log locations")
    locations = {row["name"]: logs[row["log_token"]]["location"]
                 for row in nusc._records(root / release / "scene.json") if row["name"] in scenes}
    if set(locations) != set(scenes) or not set(locations.values()) <= set(LOCATIONS):
        raise ValueError("The selected scene has no official map location")
    return locations


def build_labels(recording, cache, output, selected=()):
    manifest = recording / "frames.jsonl" if recording.is_dir() else recording
    identity = sha256(manifest)
    source = read_json(manifest.parent / "import.json")
    if source.get("type") != "NuScenesImport":
        raise ValueError("Open an imported nuScenes recording before generating road labels")
    root, release = Path(source["source"]["dataset"]), source["source"]["release"]
    scope = None
    if len(set(selected)) == 1:
        scene = next(iter(selected))
        scope = {"scene": scene, "sha256": scene_manifest_sha256(manifest, scene)}
    captures = checked_capture(manifest, root, release, selected, use_prepared_geometry=True)
    scenes = {frame["scene"] for frame in captures}
    locations = map_locations(root, release, scenes)
    if output.exists():
        raise FileExistsError(f"Choose a new road-label directory: {output}")
    archive = map_archive(cache)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".road-labels-", dir=output.parent) as temporary:
        stage = Path(temporary) / "result"
        (stage / "bev").mkdir(parents=True)
        maps, rows = {}, {}
        for index, frame in enumerate(captures, 1):
            location = locations[frame["scene"]]
            if location not in maps:
                maps[location] = read_map(archive, location)
            rows[frame["frame"]] = frame_labels(frame, maps[location], stage)
            if index == 1 or index == len(captures) or index % 10 == 0:
                print(f"Projected road labels · {index} / {len(captures)} frames", flush=True)
        changed = (scene_manifest_sha256(manifest, scope["scene"]) != scope["sha256"]) if scope else sha256(manifest) != identity
        if changed or map_locations(root, release, scenes) != locations:
            raise ValueError("The recording changed during road projection")
        report = {"type": "NuScenesRoadLabels", "schema_version": 1, "prepared_sha256": identity,
                  "map": {"archive_sha256": MAP_SHA256, "url": MAP_URL, "locations": sorted(maps), "world_z_m": 0},
                  "bev": {"cell_m": CELL_M, "shape": [GRID_SIZE, GRID_SIZE], "origin_ego_xy_m": [-HALF_M, -HALF_M],
                          "axes": "ego yaw; columns +x, rows +y; 255 means drivable",
                          "vector_order": ["x0", "y0", "x1", "y1"]},
                  "geometry_source": "prepared_recording",
                  "visibility": {"depth_cell_px": DEPTH_PIXEL_CELL, "margin_m": DEPTH_MARGIN_M,
                                 "minimum_nearer_cell_samples": 2}, "frames": rows}
        if scope:
            report["prepared_scene"] = scope
        write_json(stage / "report.json", report)
        stage.rename(output)
    return {"report": str(output / "report.json"), "frames": len(rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scene", action="append", default=[])
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, cancel)
    try:
        print(json.dumps(build_labels(args.recording, args.cache, args.output, args.scene)), flush=True)
    except (BadZipFile, OSError, ValueError, KeyError, TypeError, cv2.error, np.linalg.LinAlgError) as error:
        parser.exit(1, f"nuScenes road labels: {error}\n")


if __name__ == "__main__":
    main()
