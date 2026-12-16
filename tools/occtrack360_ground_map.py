"""Flatten a registered OccTrack360 map using the local road elevation."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

if __package__:
    from .occtrack360_static_map import RESOLUTION_M
else:
    from occtrack360_static_map import RESOLUTION_M


ROAD = (40, 44, 60)
OBSTACLES = (50, 51, 52, 70, 71, 80, 81)
MAX_ROAD_SPREAD_M = .8
GROUND_SUPPORT_RADIUS_M = 2.4
UNKNOWN, FREE, OCCUPIED = 205, 254, 0


def build_grid(points, resolution, low, high):
    if not np.isfinite([low,high]).all() or not 0. <= low <= high <= 6.:
        raise ValueError("Choose obstacle heights between 0 and 6 m")
    if points.ndim != 2 or points.shape[1] != 4 or not len(points) or not np.isfinite(points).all():
        raise ValueError("The registered semantic map has no valid voxels")
    cells = np.floor(points[:,:2].astype(float)/resolution).astype(np.int64)
    lower, upper = cells.min(axis=0), cells.max(axis=0)
    width, height = (upper-lower+1).tolist()
    if width*height > 16_000_000:
        raise ValueError("The registered map covers too many grid cells")
    columns, rows = (cells-lower).T
    ids = (height-1-rows)*width+columns
    z, classes = points[:,2], points[:,3]
    road = np.isin(classes,ROAD)
    if not road.any():
        raise ValueError("This semantic map has no labelled road surface")
    road_ids, road_z = ids[road], z[road]
    order = np.lexsort((road_z,road_ids))
    ordered_z = road_z[order]
    sites, start, counts = np.unique(road_ids[order],return_index=True,return_counts=True)
    end = start+counts-1
    unambiguous = ordered_z[end]-ordered_z[start] <= MAX_ROAD_SPREAD_M+1e-5
    seeds = sites[unambiguous]
    if not seeds.size:
        raise ValueError("The mapped road elevation is ambiguous in every column")
    heights = .5*(ordered_z[(start+end)//2]+ordered_z[(start+end+1)//2])[unambiguous]
    origins = np.ones(height*width,dtype=np.uint8)
    origins[seeds] = 0
    distance, labels = cv2.distanceTransformWithLabels(origins.reshape(height,width),cv2.DIST_L2,cv2.DIST_MASK_5,
                                                       labelType=cv2.DIST_LABEL_PIXEL)
    labels = labels.ravel()
    height_by_site = np.zeros(int(labels.max())+1,dtype=np.float32)
    height_by_site[labels[seeds]] = heights
    obstacle = np.isin(classes,OBSTACLES)
    wall_ids = ids[obstacle]
    relative = z[obstacle]-height_by_site[labels[wall_ids]]
    supported = (distance.ravel()[wall_ids]*resolution <= GROUND_SUPPORT_RADIUS_M) & (labels[wall_ids] > 0)
    hit = wall_ids[supported & (relative >= low-1e-5) & (relative <= high+1e-5)]
    image = np.full(height*width,UNKNOWN,dtype=np.uint8)
    image[seeds] = FREE
    image[hit] = OCCUPIED
    image[sites[~unambiguous]] = UNKNOWN
    stats = dict(free=int(np.count_nonzero(image == FREE)),occupied=int(np.count_nonzero(image == OCCUPIED)),
                 unknown=int(np.count_nonzero(image == UNKNOWN)),ambiguous_ground_columns=int((~unambiguous).sum()),
                 road_height_span_m=[float(heights.min()),float(heights.max())])
    return image.reshape(height,width),lower*resolution,stats


def run(source, output, low, high):
    static = json.loads(source.read_bytes())
    if (static["type"] != "OccTrack360StaticMap" or static["schema_version"] != 1 or
            static["cloud"] != "static-map.npy" or static["resolution_m"] != RESOLUTION_M):
        raise ValueError("Build the OccTrack360 static map first")
    points = np.load(source.parent / "static-map.npy",allow_pickle=False)
    if len(points) != static["cells"]:
        raise ValueError("The prepared OccTrack360 static map is incomplete")
    image, origin, stats = build_grid(points,RESOLUTION_M,low,high)
    height,width = image.shape
    metadata = (f"image: map.pgm\nmode: trinary\nresolution: {RESOLUTION_M:.6f}\n"
                f"origin: [{origin[0]:.6f}, {origin[1]:.6f}, 0.0]\n"
                "negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n")
    report = dict(type="OccTrack360GroundMap",schema_version=1,source_static_map=str(source.resolve()),scene=static["scene"],
                  resolution_m=RESOLUTION_M,size=[width,height],origin_xy=origin.tolist(),
                  obstacle_height_m=[low,high],road_support_radius_m=GROUND_SUPPORT_RADIUS_M,cells=stats)
    output.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(prefix=".occtrack360-2d-",dir=output.parent) as temporary:
        stage = Path(temporary)
        if not cv2.imwrite(str(stage / "map.png"),image):
            raise OSError("Cannot save the OccTrack360 2D map preview")
        (stage / "map.pgm").write_bytes(f"P5\n{width} {height}\n255\n".encode()+image.tobytes())
        (stage / "map.yaml").write_text(metadata,encoding="utf-8")
        (stage / "report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
        if output.exists():
            raise ValueError(f"Output already exists: {output}")
        stage.rename(output)
    return output / "report.json"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--height",type=float,nargs=2,default=(.2,1.65))
    arguments = parser.parse_args()
    try:
        print(run(arguments.source,arguments.output,*arguments.height))
    except (OSError,ValueError,KeyError) as problem:
        parser.exit(1,f"OccTrack360 2D map: {problem}\n")
