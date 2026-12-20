"""Exchange an isolated nuScenes scene with the Autoware BEVFusion ROS 2 nodes."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

if __package__:
    from .perception_data import CAMERAS, _rotation_quaternion, rigid_transform, rotation_xyzw
    from .processing_queue import write_json
    from .research_results import records
else:
    from perception_data import CAMERAS, _rotation_quaternion, rigid_transform, rotation_xyzw
    from processing_queue import write_json
    from research_results import records


CLOUD = "/sensing/lidar/concatenated/pointcloud"
CLASSES = {1: "car", 2: "truck", 3: "bus", 4: "trailer", 5: "motorcycle", 6: "bicycle", 7: "pedestrian"}
POINTS = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                   ("intensity", "u1"), ("return_type", "u1"), ("channel", "<u2")])


def cloud_data(path, ego_from_lidar):
    raw = np.fromfile(path, dtype="<f4").reshape(-1, 5)
    if not len(raw) or not np.isfinite(raw).all() or np.any((raw[:, 4] < 0) | (raw[:, 4] > 65535)):
        raise ValueError("Invalid nuScenes LiDAR sample")
    rows = np.zeros(len(raw), dtype=POINTS)
    rows["x"], rows["y"], rows["z"] = (raw[:, :3] @ ego_from_lidar[:3, :3].T + ego_from_lidar[:3, 3]).T
    rows["intensity"] = np.clip(raw[:, 3], 0, 255)
    rows["channel"] = raw[:, 4]
    return rows.view(np.uint8)


def export_bag(manifest, frames, output, cameras):
    from rosbags.interfaces import Qos, QosDurability, QosHistory, QosLiveliness, QosReliability, QosTime
    from rosbags.rosbag2 import Writer
    from rosbags.typesys import Stores, get_typestore

    store = get_typestore(Stores.ROS2_HUMBLE)
    msg = store.types
    connections = {}
    zero = QosTime(0, 0)
    latched = Qos(QosHistory.KEEP_LAST, 1, QosReliability.RELIABLE, QosDurability.TRANSIENT_LOCAL,
                  zero, zero, QosLiveliness.AUTOMATIC, zero, False)

    def header(stamp, frame_id):
        time = msg["builtin_interfaces/msg/Time"](*divmod(stamp, 1_000_000_000))
        return msg["std_msgs/msg/Header"](time, frame_id)

    def transform(stamp, parent, child, matrix):
        translation = msg["geometry_msgs/msg/Vector3"](*matrix[:3, 3])
        orientation = msg["geometry_msgs/msg/Quaternion"](*_rotation_quaternion(matrix[:3, :3]))
        tf = msg["geometry_msgs/msg/Transform"](translation, orientation)
        return msg["geometry_msgs/msg/TransformStamped"](header(stamp, parent), child, tf)

    def send(topic, when, message):
        name = message.__msgtype__
        if topic not in connections:
            qos = [latched] if topic == "/tf_static" else []
            connections[topic] = writer.add_connection(topic, name, typestore=store, offered_qos_profiles=qos)
        writer.write(connections[topic], when, store.serialize_cdr(message, name))

    fields = [msg["sensor_msgs/msg/PointField"](name, POINTS.fields[name][1], dtype, 1)
              for name, dtype in zip(POINTS.names, (7, 7, 7, 2, 2, 4), strict=True)]
    initial = {}
    with Writer(output, version=8) as writer:
        for index, frame in enumerate(frames):
            stamp = frame["timestamp_ns"]
            ego = rigid_transform(frame["world_from_ego"])
            mount = np.linalg.solve(ego, rigid_transform(frame["world_from_lidar"]))
            data = cloud_data(manifest.parent / frame["lidar"], mount)
            cloud = msg["sensor_msgs/msg/PointCloud2"](header(stamp, "base_link"), 1, len(data) // 16,
                                                     fields, False, 16, len(data), data, True)
            views = {camera["camera_id"]: camera for camera in frame["cameras"]}
            if cameras:
                mounts = {channel: mount @ np.linalg.inv(rigid_transform(views[channel]["T_camera_lidar_same_time"]))
                          for channel in cameras}
                if index == 0:
                    initial = mounts
                    static = [transform(stamp, "base_link", k, v) for k, v in mounts.items()]
                    send("/tf_static", stamp - 400_000_000, msg["tf2_msgs/msg/TFMessage"](static))
                    # The fusion node learns its cloud frame before accepting camera extrinsics.
                    send(CLOUD, stamp - 250_000_000, cloud)
                elif any(not np.allclose(initial[k], v, atol=1.e-6, rtol=0) for k, v in mounts.items()):
                    raise ValueError("A single bag requires fixed camera mounts")
            pose = transform(stamp, "map", "base_link", ego)
            send("/tf", stamp - 110_000_000, msg["tf2_msgs/msg/TFMessage"]([pose]))
            for i, channel in sorted(enumerate(cameras), key=lambda item: views[item[1]]["timestamp_ns"]):
                view = views[channel]
                when = view["timestamp_ns"]
                image = cv2.imread(str(manifest.parent / view["image"]))
                if image is None or list(image.shape[1::-1]) != view["image_size"]:
                    raise ValueError("Camera image does not match calibration")
                raw_h, raw_w = image.shape[:2]
                width, height = 1440, 1080
                scale = np.diag([width / raw_w, height / raw_h, 1.])
                intrinsic = scale @ view["K"]
                pixels = cv2.cvtColor(cv2.resize(image, (width, height)), cv2.COLOR_BGR2RGB)
                info = msg["sensor_msgs/msg/CameraInfo"](header(when, channel), height, width, "plumb_bob",
                    np.zeros(5), intrinsic.ravel(), np.eye(3).ravel(), np.c_[intrinsic, np.zeros(3)].ravel(),
                    0, 0, msg["sensor_msgs/msg/RegionOfInterest"](0, 0, 0, 0, False))
                image_msg = msg["sensor_msgs/msg/Image"](info.header, height, width, "rgb8", 0, width * 3, pixels.ravel())
                topic = f"/sensing/camera/camera{i}"
                send(topic + "/camera_info", when, info)
                send(topic + "/image_rect_color", when, image_msg)
            # Keep the original header stamp even when the last camera arrived later.
            send(CLOUD, stamp + 100_000_000, cloud)


def to_submission(frame, message):
    if message.header.frame_id != "base_link":
        raise ValueError("Expected BEVFusion objects in the exported base_link frame")
    pose = rigid_transform(frame["world_from_ego"])
    boxes = []
    for obj in message.objects:
        label = max(obj.classification, key=lambda row: row.probability).label
        if label not in CLASSES:
            continue
        if obj.shape.type != 0:
            raise ValueError("Expected oriented cuboids from BEVFusion")
        center = obj.kinematics.pose_with_covariance.pose
        p, q = center.position, center.orientation
        dims = obj.shape.dimensions
        rotation = pose[:3, :3] @ rotation_xyzw([q.x, q.y, q.z, q.w])
        x, y, z, w = _rotation_quaternion(rotation)
        translation = pose[:3, :3] @ [p.x, p.y, p.z] + pose[:3, 3]
        if not 0 <= obj.existence_probability <= 1 or min(dims.x, dims.y, dims.z) <= 0:
            raise ValueError("Invalid BEVFusion cuboid")
        boxes.append(dict(sample_token=frame["sample_token"], translation=translation.tolist(),
                          rotation=[w, x, y, z], size=[dims.y, dims.x, dims.z],
                          detection_name=CLASSES[label], detection_score=obj.existence_probability,
                          velocity=[0., 0.], attribute_name=""))
    return boxes


def import_bag(frames, bag, topic, fusion):
    from rosbags.highlevel import AnyReader

    lookup = {f["timestamp_ns"]: f for f in frames}
    results = {}
    with AnyReader([bag]) as reader:
        connections = [c for c in reader.connections if c.topic == topic and
                       c.msgtype == "autoware_perception_msgs/msg/DetectedObjects"]
        if not connections:
            raise ValueError(f"Missing Autoware DetectedObjects on {topic}")
        for conn, _, raw in reader.messages(connections=connections):
            msg = reader.deserialize(raw, conn.msgtype)
            stamp = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
            if stamp not in lookup:
                continue
            sample = lookup[stamp]["sample_token"]
            if sample in results:
                raise ValueError("Repeated prediction at the same LiDAR timestamp")
            results[sample] = to_submission(lookup[stamp], msg)
    if len(results) != len(frames):
        raise ValueError("Record one output per original LiDAR stamp, including empty frames")
    return dict(meta=dict(use_lidar=True, use_camera=fusion, use_radar=False, use_map=False, use_external=True),
                results=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--mode", choices=("lidar", "fusion"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--results-bag", type=Path, help="Convert a recorded output topic instead of exporting inputs")
    parser.add_argument("--topic", default="/objects")
    parser.add_argument("--camera-order", nargs=6, default=CAMERAS)
    args = parser.parse_args()
    frames = [f for f in records(args.manifest) if f["scene"] == args.scene and f["dataset"] == "nuscenes"]
    if not frames or len({f["timestamp_ns"] for f in frames}) != len(frames) or set(args.camera_order) != set(CAMERAS):
        parser.error("Expected unique LiDAR timestamps in one nuScenes scene and six distinct camera channels")
    if args.output.exists():
        parser.error("Choose a new output path")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.results_bag:
        write_json(args.output, import_bag(frames, args.results_bag, args.topic, args.mode == "fusion"))
    else:
        with TemporaryDirectory(dir=args.output.parent) as temp:
            bag = Path(temp) / args.output.name
            export_bag(args.manifest, frames, bag, args.camera_order if args.mode == "fusion" else ())
            bag.rename(args.output)


if __name__ == "__main__":
    main()
