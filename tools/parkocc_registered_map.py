"""Accumulate a layer of ParkOcc LiDAR evidence using the published poses."""

import argparse
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import yaml

if __package__:
    from .parking_avm_alignment import open_source
    from .parking_parkocc import ParkOccSource, floor_from_lidar, lidar_points
else:
    from parking_avm_alignment import open_source
    from parking_parkocc import ParkOccSource, floor_from_lidar, lidar_points

from studio_surround import local_file

RESOLUTION = .20


def recorded_poses(contents, indices):
    records = yaml.load(contents, Loader=getattr(yaml, "CBaseLoader", yaml.BaseLoader))
    result = []
    for frame in indices:
        row = records[str(frame)]
        matrix = np.asarray(row["matrix"], dtype=np.float64).reshape(4,4)
        if (not np.isfinite(matrix).all() or not np.allclose(matrix[3], [0,0,0,1], atol=1e-5)
                or not np.allclose(matrix[:3,:3] @ matrix[:3,:3].T,np.eye(3),atol=1e-3)
                or not np.isclose(np.linalg.det(matrix[:3,:3]),1,atol=1e-3)):
            raise ValueError(f"Invalid rigid pose for ParkOcc frame {frame}")
        result.append((int(Decimal(row["headstamp"])*1_000_000_000), matrix))
    return result


def pose_records(contents, indices, times):
    result = []
    for frame, expected, (stamp, matrix) in zip(indices, times, recorded_poses(contents, indices), strict=True):
        if stamp != expected:
            raise ValueError(f"Pose time does not match ParkOcc frame {frame}")
        result.append(matrix)
    return result


def layer_samples(xyz, plane, pose, low, high, min_height, max_height):
    x,y,z = xyz.T
    ground = x*plane[0]+y*plane[1]+plane[2]
    relative = z-ground
    layer = x*pose[2,0]+y*pose[2,1]+ground*pose[2,2]+pose[2,3]
    near = (abs(x) < 10) & (abs(y) < 10) & ((abs(x)>1.1) | (y < -2.7) | (y > 2.3))
    ground_hit = abs(relative) <= .12
    obstacle = (relative >= min_height) & (relative <= max_height)
    keep = near & (layer >= low) & (layer <= high) & (ground_hit | obstacle)
    world = xyz[keep] @ pose[:3,:3].T + pose[:3,3]
    # The first LiDAR frame uses +x left, +y rear. Map x is forward, map y left.
    return np.c_[-world[:,1],world[:,0]],obstacle[keep]


def accumulate(scans, points_required, cell_m=RESOLUTION):
    if not scans or not any(len(xy) for xy,_ in scans):
        raise ValueError("No LiDAR returns in this elevation band")
    all_xy = np.concatenate([xy for xy,_ in scans],axis=0)
    lower = np.floor(all_xy.min(axis=0)/cell_m).astype(int)-1
    upper = np.floor(all_xy.max(axis=0)/cell_m).astype(int)+2
    width,height = upper-lower
    if max(width,height) > 2048:
        raise ValueError("Reduce the frame range to a smaller map area")
    votes = np.zeros((2,height*width),np.int32)
    for xy, obstacles in scans:
        cols,rows = (np.floor(xy/cell_m).astype(int)-lower).T
        ids = (height-1-rows)*width+cols
        blocked = np.unique(ids[obstacles])
        floor = np.setdiff1d(ids[~obstacles],blocked)
        votes[0,floor] += 1
        votes[1,blocked] += 1
    pixels = np.full(height*width,205,dtype=np.uint8)
    pixels[(votes[0] > 0) & (votes[1] == 0)] = 254
    pixels[(votes[1] >= points_required) & (votes[1] >= votes[0])] = 0
    return pixels.reshape(height,width),lower*cell_m,votes


def run(manifest, output, first, last, anchor, center, half_width, min_height, max_height, votes_required):
    contents = manifest.read_bytes()
    source = open_source(manifest,contents)
    if not isinstance(source,ParkOccSource):
        raise ValueError("Registered maps require a ParkOcc recording with published poses")
    if (not 0 <= first <= last < source.count or not 0 <= anchor < source.count or
            not np.isfinite([half_width,min_height,max_height]).all() or not 0 < half_width <= 20 or
            not 0 <= min_height <= max_height <= 5 or not 1 <= votes_required <= last-first+1 or
            (center is not None and not np.isfinite(center))):
        raise ValueError("Check the frame range, height band and required observations")
    pose_path = local_file(source.root,"poses.yaml")
    pose_bytes = pose_path.read_bytes()
    poses = pose_records(pose_bytes,source.indices,source.times)
    zero, _ = floor_from_lidar(lidar_points(source.lidars[0]))
    reference = float(poses[0][2,2]*zero[2]+poses[0][2,3])
    if center is None:
        anchor_plane, _ = floor_from_lidar(lidar_points(source.lidars[anchor]))
        center = float(poses[anchor][2,2]*anchor_plane[2]+poses[anchor][2,3]-reference)
    low,high = (reference+center-half_width,reference+center+half_width)
    scans, frames = [], []
    for i in range(first,last+1):
        print(f"Registered frames {i-first+1}/{last-first+1}",flush=True)
        pose = poses[i]
        try:
            xyz = lidar_points(source.lidars[i])
            plane, method = floor_from_lidar(xyz)
        except (ValueError,OSError) as error:
            frames.append(dict(frame=i,recorded_frame=source.indices[i],error=str(error)))
            continue
        xy, obstacles = layer_samples(xyz,plane,pose,low,high,min_height,max_height)
        scans.append((xy,obstacles))
        floor_z = float(pose[2,2]*plane[2]+pose[2,3])
        frames.append(dict(frame=i,recorded_frame=source.indices[i],time_s=source.time(i),
                           points=len(xy),floor_relative_m=floor_z-reference,ground_source=method,
                           trajectory_xy=[-float(pose[1,3]),float(pose[0,3])] if low <= floor_z <= high else None))
    image, origin, evidence = accumulate(scans,votes_required)
    height,width = image.shape
    for row in frames:
        xy = row.pop("trajectory_xy",None)
        if xy is not None:
            x,y = (np.asarray(xy)-origin)/RESOLUTION
            row["trajectory_px"] = [float(x),float(height-y)]
    if manifest.read_bytes() != contents or pose_path.read_bytes() != pose_bytes:
        raise ValueError("The ParkOcc recording changed during map generation")
    values,counts = np.unique(image,return_counts=True)
    totals = dict(zip(map(int,values),map(int,counts)))
    report = dict(type="ParkOccRegisteredMap",schema_version=1,source=str(manifest.resolve()),
                  input_digest=sha256(contents).hexdigest(),pose_sha256=sha256(pose_bytes).hexdigest(),
                  center_relative_m=center,half_width_m=half_width,
                  obstacle_height_m=[min_height,max_height],min_observations=votes_required,
                  resolution_m=RESOLUTION,origin_xy=origin.tolist(),size=[width,height],
                  cells=dict(floor=totals.get(254,0),obstacle=totals.get(0,0),unknown=totals.get(205,0),
                             conflicting=int(np.count_nonzero((evidence[0]>0)&(evidence[1]>0)))),
                  frames=frames)
    metadata = ("image: map.pgm\nmode: trinary\n"
                f"resolution: {RESOLUTION:.6f}\norigin: [{origin[0]:.6f}, {origin[1]:.6f}, 0.0]\n"
                "negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n")
    output.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as work:
        stage = Path(work)/"result"
        stage.mkdir()
        if not cv2.imwrite(str(stage/"map.png"),image):
            raise ValueError("Could not save the registered map preview")
        (stage/"map.pgm").write_bytes(f"P5\n{width} {height}\n255\n".encode()+image.tobytes())
        (stage/"map.yaml").write_text(metadata,encoding="utf-8")
        (stage/"report.json").write_text(json.dumps(report,allow_nan=False),encoding="utf-8")
        stage.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--range",type=int,nargs=3,required=True,metavar=("FIRST","LAST","ANCHOR"))
    parser.add_argument("--center",type=float)
    parser.add_argument("--half-width",type=float,default=.8)
    parser.add_argument("--height",type=float,nargs=2,default=(.2,1.65))
    parser.add_argument("--votes",type=int,default=2)
    args = parser.parse_args()
    run(args.manifest,args.output,*args.range,args.center,args.half_width,*args.height,args.votes)


if __name__ == "__main__":
    main()
