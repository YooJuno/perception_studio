"""Convert official AV2 sensors and annotations to a Studio prepared recording."""

from collections import defaultdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from av2.geometry.camera.pinhole_camera import PinholeCamera
from av2.geometry.geometry import quat_to_mat
from av2.geometry.se3 import SE3
from av2.utils.io import read_city_SE3_ego, read_ego_SE3_sensor, read_feather
from av2.utils.synchronization_database import SynchronizationDB

if __package__:
    from .av2_sensor_download import CAMERAS, LIDAR
    from .nuscenes_download import install_lock
    from .perception_data import _rotation_quaternion, rectified_camera, save_scene, write_recording
    from .processing_queue import digest as checksum_file
else:
    from av2_sensor_download import CAMERAS, LIDAR
    from nuscenes_download import install_lock
    from perception_data import _rotation_quaternion, rectified_camera, save_scene, write_recording
    from processing_queue import digest as checksum_file


DATASET = "argoverse2"
CLOCK = "av2_city"
PROVENANCE = {"producer":"Argoverse 2 Sensor cuboids","dataset_id":"Argoverse 2 Sensor/val",
              "annotation_origin":"dataset"}
BOX_COLUMNS = ("timestamp_ns","track_uuid","category","length_m","width_m","height_m",
               "qw","qx","qy","qz","tx_m","ty_m","tz_m","num_interior_pts")
POINT_COLUMNS = ("x","y","z","intensity","laser_number")
CAMERA_ORDER = ("ring_front_center","ring_front_left","ring_front_right","ring_side_left","ring_side_right",
                "ring_rear_left","ring_rear_right")


def write_cloud(source, destination, lidar_from_ego):
    scan = read_feather(source,POINT_COLUMNS)
    positions = scan[["x","y","z"]].to_numpy(dtype=np.float64)
    packed = np.empty((len(positions),5),dtype="<f4")
    packed[:,:3] = lidar_from_ego.transform_from(positions)
    packed[:,3] = scan["intensity"].to_numpy(dtype=np.float32)/255.
    packed[:,4] = scan["laser_number"].to_numpy()
    if not len(packed) or not np.isfinite(packed).all():
        raise ValueError(f"Invalid Argoverse 2 LiDAR sweep: {source.name}")
    packed.tofile(destination)
    return len(packed)


def cameras_for_scan(root, sync, cameras, poses, stamp, city_from_lidar, ego_from_lidar):
    result = []
    for channel,camera in cameras.items():
        capture = sync.get_closest_cam_channel_timestamp(stamp,channel,root.name)
        if capture is None or capture not in poses:
            continue
        image = root / CAMERAS[channel] / f"{capture}.jpg"
        if not image.is_file():
            continue
        city_from_camera = poses[capture].compose(camera.ego_SE3_cam)
        projection = city_from_camera.inverse().compose(city_from_lidar).transform_matrix
        record = rectified_camera(channel,f"{root.name}/{channel}",image,int(capture),CLOCK,camera.intrinsics.K,
                                  (int(camera.width_px),int(camera.height_px)),projection)
        record["T_camera_lidar_same_time"] = camera.ego_SE3_cam.inverse().compose(ego_from_lidar).transform_matrix.tolist()
        result.append(record)
    return result


def export_boxes(stage, log, token, stamp, annotations, lidar_from_ego, city_from_lidar, tracks):
    boxes = []
    if annotations is not None and len(annotations):
        rotations = quat_to_mat(annotations[["qw","qx","qy","qz"]].to_numpy())
        centers = lidar_from_ego.transform_from(annotations[["tx_m","ty_m","tz_m"]].to_numpy())
        for index,row in enumerate(annotations.itertuples(index=False)):
            center = centers[index].tolist()
            orientation = _rotation_quaternion(lidar_from_ego.rotation @ rotations[index])
            size = [row.length_m,row.width_m,row.height_m]
            boxes.append(dict(id=row.track_uuid,class_name=row.category,center=center,size=size,
                              orientation_xyzw=orientation))
            tracks[row.track_uuid].append(dict(frame=token,timestamp_ns=stamp,timestamp_domain=CLOCK,
                                               class_name=row.category,evidence="observed",
                                               box_lidar=dict(center_m=center,size_m=size,orientation_xyzw=orientation),
                                               dataset_annotation=dict(lidar_points=int(row.num_interior_pts))))
    save_scene(stage / "labels" / log / token / "scene.json",
               dict(type="SceneSnapshot",schema_version=1,scene_id=token,timestamp_ns=stamp,timestamp_domain=CLOCK,
                    frame_id="lidar_flu",units="meters",source="ground_truth",provenance=PROVENANCE,
                    T_world_frame=city_from_lidar.transform_matrix.tolist(),boxes=boxes))


def write_frames(stage, root, times, stats):
    poses = read_city_SE3_ego(root)
    mount = read_ego_SE3_sensor(root)["up_lidar"]
    # Keep the official vehicle axes and use the upper sensor's measured origin.
    ego_from_lidar = SE3(rotation=np.eye(3),translation=mount.translation)
    lidar_from_ego = ego_from_lidar.inverse()
    detector_from_lidar = np.eye(4)
    detector_from_lidar[2,3] = mount.translation[2]
    cameras = {channel:PinholeCamera.from_feather(root,channel) for channel in CAMERA_ORDER}
    sync = SynchronizationDB(str(root.parent),collect_single_log_id=root.name)
    annotations = dict(tuple(read_feather(root/"annotations.feather",BOX_COLUMNS).groupby("timestamp_ns",sort=False)))
    tracks = defaultdict(list)
    (stage / "scans").mkdir()
    for index,stamp in enumerate(times,1):
        if stamp not in poses:
            raise ValueError(f"No original ego pose at AV2 LiDAR time {stamp}")
        token = str(stamp)
        relative = Path("scans") / f"{token}.pcd.bin"
        count = write_cloud(root / LIDAR / f"{token}.feather",stage/relative,lidar_from_ego)
        city_from_lidar = poses[stamp].compose(ego_from_lidar)
        views = cameras_for_scan(root,sync,cameras,poses,stamp,city_from_lidar,ego_from_lidar)
        export_boxes(stage,root.name,token,stamp,annotations.get(stamp),lidar_from_ego,city_from_lidar,tracks)
        stats["camera_views"] += len(views)
        stats["lidar_returns"] += count
        stats["max_camera_offset_ns"] = max([stats["max_camera_offset_ns"],
                                            *(abs(view["timestamp_ns"]-stamp) for view in views)])
        if index == 1 or index % 20 == 0 or index == len(times):
            print(f"Argoverse 2 synchronized frames {index}/{len(times)}",flush=True)
        yield dict(dataset=DATASET,scene=root.name,frame=token,sample_token=token,timestamp_ns=stamp,
                   timestamp_domain=CLOCK,lidar=relative.as_posix(),cloud=relative.as_posix(),cameras=views,
                   original_lidar_feather=str(root/LIDAR/f"{token}.feather"),ego_timestamp_ns=stamp,
                   world_from_ego=poses[stamp].transform_matrix.tolist(),
                   world_from_lidar=city_from_lidar.transform_matrix.tolist(),
                   detector_from_lidar=detector_from_lidar.tolist(),
                   ego_from_lidar=ego_from_lidar.transform_matrix.tolist())
    with (stage / "labels" / root.name / "tracklets.jsonl").open("x",encoding="utf-8") as output:
        for identity,observations in sorted(tracks.items()):
            row = dict(scene=root.name,profile="Argoverse 2 Sensor annotations",track_id=identity,
                       source="ground_truth",observations=observations)
            output.write(json.dumps(row,allow_nan=False)+"\n")
    stats["boxes"] = sum(map(len,tracks.values()))
    stats["tracks"] = len(tracks)


def prepare(root, times, folder, source):
    suffix = root.name if len(times) == source["available_scans"] else f"{root.name}-{len(times)}"
    folder.mkdir(parents=True,exist_ok=True)
    metadata = {name:checksum_file(root/name) for name in ("annotations.feather","city_SE3_egovehicle.feather",
                                                           "calibration/egovehicle_SE3_sensor.feather",
                                                           "calibration/intrinsics.feather")}
    final = folder / suffix
    with install_lock(folder / f".{suffix}.lock",wait=True):
        if final.exists():
            report = json.loads((final/"import.json").read_text(encoding="utf-8"))
            if (report["metadata_sha256"] == metadata and report["frames"] == len(times)
                    and report["upstream"].get("asset_manifest_sha256") == source.get("asset_manifest_sha256")
                    and report["first_timestamp_ns"] == times[0] and report["last_timestamp_ns"] == times[-1]
                    and checksum_file(final/"frames.jsonl") == report["frames_sha256"]
                    and all((final/"scans"/f"{stamp}.pcd.bin").is_file() for stamp in times)):
                return report | {"recording":str(final/"frames.jsonl"),"reused":True}
            raise ValueError(f"The installed AV2 recording is incomplete: {final}")
        with TemporaryDirectory(prefix=".av2-preparing-",dir=folder) as work:
            stage = Path(work)
            stats = dict(camera_views=0,lidar_returns=0,max_camera_offset_ns=0)
            count = write_recording(stage,write_frames(stage,root,times,stats),detector_path_base=final)
            report = dict(type="Argoverse2Import",schema_version=1,log_id=root.name,frames=count,
                          first_timestamp_ns=times[0],last_timestamp_ns=times[-1],
                          duration_s=(times[-1]-times[0])/1e9,metadata_sha256=metadata,
                          frames_sha256=checksum_file(stage/"frames.jsonl"),upstream=source,**stats)
            (stage / "import.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
            stage.rename(final)
    return report | {"recording":str(final/"frames.jsonl"),"reused":False}
