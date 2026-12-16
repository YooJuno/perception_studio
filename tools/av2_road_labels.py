"""Project official AV2 three-dimensional road geometry into a Studio recording."""

import argparse
import json
from pathlib import Path
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory

from av2_import import SDK, runtime
from industrial.python.runtime_environment import watch_parent
from nuscenes_download import cancel


def load_map(raw, log):
    import numpy as np
    from av2.map.lane_segment import LaneMarkType
    from av2.map.map_api import ArgoverseStaticMap
    from av2_sensor_download import fetch, list_assets, tls_context
    from fusion_comparison import sha256
    from nuscenes_download import install_lock
    from nuscenes_road_labels import edges

    prefix = f"datasets/av2/sensor/val/{log}/"
    context = tls_context()
    with install_lock(raw / ".map.lock",wait=True):
        assets = list_assets(prefix+"map/",context)
        if not assets:
            raise ValueError("This Argoverse 2 recording has no published map")
        for asset in assets.values():
            fetch(raw,prefix,asset,context)
        avm = ArgoverseStaticMap.from_map_dir(raw/"map",build_raster=True)
        references = {Path(key).name:sha256(raw/key.removeprefix(prefix)) for key in assets}
    paint = {tuple(sorted(map(tuple,edge))) for lane in avm.vector_lane_segments.values()
             for mark,polyline in ((lane.left_mark_type,lane.left_lane_boundary),
                                    (lane.right_mark_type,lane.right_lane_boundary))
             if mark not in (LaneMarkType.NONE,LaneMarkType.UNKNOWN)
             for edge in edges(polyline.xyz)}
    crossing = [edge for crosswalk in avm.vector_pedestrian_crossings.values()
                for edge in edges(crosswalk.polygon,closed=True)]
    polygons = [[area.xyz[:,:2]] for area in avm.vector_drivable_areas.values()]

    class RoadGeometry:
        lines = dict(lane_divider=np.asarray(sorted(paint)).reshape(-1,2,3),
                     road_divider=np.empty((0,2,3)),ped_crossing=np.asarray(crossing).reshape(-1,2,3))
        areas = polygons
        area_bounds = np.asarray([(ring[0].min(axis=0),ring[0].max(axis=0)) for ring in polygons]).reshape(-1,2,2)

    return avm,RoadGeometry(),dict(source="Argoverse 2 Sensor map",url=f"https://argoverse.s3.amazonaws.com/{prefix}map/",
                                   log_id=log,files_sha256=references,elevation="Published AV2 XYZ and ground surface raster")


def clip_3d_segments(lines, rotation, origin):
    from nuscenes_road_labels import clip_ego_edges, within

    visible = lines[within(lines[:,:,:2],origin)]
    visible[...,:2] = (visible[...,:2]-origin) @ rotation
    clipped = clip_ego_edges(visible)
    clipped[...,:2] = clipped[...,:2] @ rotation.T + origin
    return clipped


def frame_labels(frame, avm, road_map, base, destination):
    import cv2
    import numpy as np
    from fusion_comparison import sha256
    from nuscenes_road_labels import HALF_M, depth_grid, ego_grid, grid_area, project_edges, sample_edges

    rotation,origin = ego_grid(frame)
    mask,boundary = grid_area(road_map,rotation,origin)
    lifted = avm.append_height_to_2d_city_pt_cloud(boundary.reshape(-1,2)).reshape(-1,2,3)
    lines = {name:clip_3d_segments(parts,rotation,origin) for name,parts in road_map.lines.items()}
    lines["drivable_boundary"] = lifted[np.isfinite(lifted).all(axis=(1,2))]
    lidar_from_world = np.linalg.inv(np.asarray(frame["world_from_lidar"]))
    scan = np.fromfile(base/frame["lidar"],dtype="<f4").reshape(-1,5)[:,:3]
    world = {name:sample_edges(parts) for name,parts in lines.items()}
    cameras = {}
    for camera in frame["cameras"]:
        from_lidar = np.asarray(camera["T_camera_source"])
        from_world = from_lidar @ lidar_from_world
        intrinsic = np.asarray(camera["K"])
        size = camera["image_size"]
        depth,count = depth_grid(scan @ from_lidar[:3,:3].T + from_lidar[:3,3],intrinsic,*size)
        layers = {name:project_edges(parts @ from_world[:3,:3].T + from_world[:3,3],intrinsic,size,depth,count)
                  for name,parts in world.items()}
        cameras[camera["camera_id"]] = dict(image_size=size,layers=layers)
    relative = f"bev/{frame['frame']}.png"
    if not cv2.imwrite(str(destination/relative),mask):
        raise OSError("Could not save the AV2 drivable area grid")
    world_from_bev = np.eye(3)
    world_from_bev[:2,:2],world_from_bev[:2,2] = rotation,origin
    vectors = {name:np.clip(np.round(((parts[:,:,:2]-origin) @ rotation).reshape(-1,4),5),
                            -HALF_M,HALF_M).tolist() for name,parts in lines.items()}
    return dict(scene=frame["scene"],timestamp_ns=frame["timestamp_ns"],cameras=cameras,bev_drivable=relative,
                bev_sha256=sha256(destination/relative),drivable_cells=int(np.count_nonzero(mask)),
                world_xy_from_bev=world_from_bev.tolist(),bev_vectors_xy_m=vectors)


def generate(manifest, dataset_root, scene, output, limit):
    from fusion_comparison import sha256, write_json
    from nuscenes_road_labels import CELL_M, DEPTH_MARGIN_M, DEPTH_PIXEL_CELL, GRID_SIZE, HALF_M

    identity = sha256(manifest)
    source = json.loads((manifest.parent/"import.json").read_text(encoding="utf-8"))
    if source["type"] != "Argoverse2Import" or source["log_id"] != scene:
        raise ValueError("Open a prepared Argoverse 2 Sensor recording first")
    frames = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not frames or any(frame["dataset"] != "argoverse2" or frame["scene"] != scene
                         or str(frame["timestamp_ns"]) != frame["frame"] for frame in frames):
        raise ValueError("The selected AV2 recording does not match the official map log")
    frames = frames[:limit]
    avm,geometry,mapping = load_map(dataset_root/"raw"/scene,scene)
    output.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(prefix=".av2-road-labels-",dir=output.parent) as work:
        stage = Path(work)
        (stage/"bev").mkdir()
        captured = {}
        for index,frame in enumerate(frames,1):
            captured[frame["frame"]] = frame_labels(frame,avm,geometry,manifest.parent,stage)
            if index == 1 or index % 10 == 0 or index == len(frames):
                print(f"Projected Argoverse 2 road labels {index}/{len(frames)}",flush=True)
        if identity != sha256(manifest):
            raise ValueError("The AV2 recording changed during road label projection")
        report = dict(type="Argoverse2RoadLabels",schema_version=1,prepared_sha256=identity,map=mapping,
                      geometry_source="prepared_recording",
                      bev=dict(cell_m=CELL_M,shape=[GRID_SIZE,GRID_SIZE],origin_ego_xy_m=[-HALF_M,-HALF_M],
                               axes="ego yaw; columns +x, rows +y; 255 means drivable",
                               vector_order=["x0","y0","x1","y1"]),
                      visibility=dict(depth_cell_px=DEPTH_PIXEL_CELL,margin_m=DEPTH_MARGIN_M,
                                      minimum_nearer_cell_samples=2),frames=captured)
        write_json(stage/"report.json",report)
        if output.exists():
            raise ValueError("The AV2 road label report folder already exists")
        stage.rename(output)
    print(output/"report.json",flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest",type=Path)
    parser.add_argument("--dataset-root",type=Path,required=True)
    parser.add_argument("--scene",required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--limit",type=int)
    parser.add_argument("--worker",action="store_true")
    args = parser.parse_args()
    signal.signal(signal.SIGTERM,cancel)
    try:
        if args.limit is not None and args.limit < 1:
            raise ValueError("Choose at least one AV2 frame")
        if args.worker:
            watch_parent()
            generate(args.manifest,args.dataset_root,args.scene,args.output,args.limit)
        else:
            python = runtime(args.dataset_root/"runtime"/f"sdk-{SDK}",maps=True)
            return subprocess.run([python,"-u",Path(__file__).resolve(),*sys.argv[1:],"--worker"]).returncode
    except (ImportError,OSError,ValueError,KeyError,subprocess.CalledProcessError) as problem:
        parser.exit(1,f"Argoverse 2 road labels: {problem}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
