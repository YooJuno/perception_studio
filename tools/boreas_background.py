"""Recover occluded surfaces from one Boreas drive and check against a separate drive."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

if __package__:
    from .boreas_rays import Route, b
else:
    from boreas_rays import Route, b


def validation_indices(route, pose):
    distances = np.linalg.norm(route.origins - pose[:3, 3], axis=1)
    nearest = int(distances.argmin())
    if distances[nearest] > 1.5 or np.dot(route.poses[nearest, :3, 0], pose[:3, 0]) < 0.95:
        return None
    indices = np.searchsorted(route.distance, route.distance[nearest] + np.arange(2.0, 11.0, 2.0))
    if indices[-1] >= len(route.origins) - 1 or np.any(np.diff(indices) <= 0):
        return None
    return indices, float(distances[nearest])


def shadow_points(anchor, grid):
    points = grid.world
    local = points - anchor.center[:3, 3]
    return anchor.hidden(points[np.einsum("ij,ij->i", local, local) <= (b.RANGE_M + 2) ** 2])


def candidates(anchor, past):
    # Never pass the validation drive to the recovery methods.
    raw, support = b.distinct_voxels([shadow_points(anchor, scan)[0] for scan in past])
    repeat = raw[support >= 2]
    conflicts = np.zeros(len(repeat), dtype=np.uint8)
    for scan in past:
        conflicts += scan.free(repeat)
    return dict(anchor=np.empty((0, 3)), history=raw, repeat=repeat, ray_checked=repeat[conflicts < 2])


def check(folder, anchor, past, maps, other):
    observations = [shadow_points(anchor, grid) for grid in other]
    reference, support = b.distinct_voxels([points for points, _ in observations])
    repeated = reference[support >= 2]
    # The other date contributes evidence only, including the highlighted occluding returns.
    occluders = np.unique(np.concatenate([indices for _, indices in observations]))
    origin = anchor.center[:3, 3]
    visible = anchor.world[np.linalg.norm(anchor.world - origin, axis=1) <= b.RANGE_M + 2]
    return b.write_case(
        folder,
        anchor.identity,
        [g.identity for g in past],
        [g.identity for g in other],
        origin,
        visible,
        anchor.world[occluders],
        maps,
        repeated,
        other,
    )


def run(root, output, source):
    train = Route(root, source)
    validation = Route(root, "revisit" if source == "reference" else "reference")
    if train.scene == validation.scene:
        raise ValueError("Background validation requires independent sessions")
    if output.exists():
        raise FileExistsError("Choose a new report folder")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".revisit-", dir=output.parent) as temp:
        folder = Path(temp) / "result"
        folder.mkdir()
        cases, skipped = [], []
        for i in range(12, len(train.origins) - 1, 20):
            print(f"{train.scene} · scan {i+1}/{len(train.origins)}", flush=True)
            selection = validation_indices(validation, train.poses[i])
            if selection is None:
                skipped.append(dict(scan=train.paths[i].stem, reason="insufficient overlap"))
                continue
            indices, gap = selection
            anchor = train.scan(i)
            past = [train.scan(j) for j in range(i - 10, i)]
            maps = candidates(anchor, past)
            result = check(folder, anchor, past, maps, [validation.scan(j) for j in indices])
            if result is None:
                skipped.append(dict(scan=train.paths[i].stem, reason="no repeated hidden target"))
            else:
                cases.append(dict(result, nearest_pose_m=gap))
            del anchor, past, maps
        if not cases:
            raise ValueError("No overlapping route with repeated shadow observations")
        totals = {
            m: {
                k: sum(c["methods"][m][k] for c in cases)
                for k in ("candidates", "confirmed", "contradicted", "unverified", "recovered")
            }
            for m in cases[0]["methods"]
        }
        report = dict(
            schema_version=1,
            type="BoreasBackgroundRecovery",
            dataset=f"Boreas {train.scene[7:17]} vs {validation.scene[7:17]}",
            source_scene=train.scene,
            validation_scene=validation.scene,
            source_manifest=train.digest,
            validation_manifest=validation.digest,
            angular_resolution_deg=b.ANGULAR_STEP_DEG,
            matching_distance_m=b.MATCH_M,
            voxel_m=b.GRID_M,
            exclusive_shadow_margin_m=b.GATE_MARGIN_M,
            free_margin_m=b.FREE_MARGIN_M,
            range_m=b.RANGE_M,
            minimum_blocker_m=2.5,
            validation_minimum_scans=2,
            minimum_free_rays=2,
            validation_offsets_m=[2, 4, 6, 8, 10],
            target_voxels=sum(c["target_voxels"] for c in cases),
            totals=totals,
            skipped=skipped,
            cases=cases,
        )
        b.write_json(folder / "background.json", report)
        folder.rename(output)
        print(f"Checked {len(cases)} scans against {validation.scene}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequence", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source", choices=("reference", "revisit"), required=True)
    args = parser.parse_args()
    try:
        run(args.sequence.resolve(), args.output.resolve(), args.source)
    except (KeyError, ValueError, OSError) as error:
        parser.exit(1, f"Boreas recovery: {error}\n")
