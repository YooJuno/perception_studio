"""Causal, gap-bounded scan windows for the original InLiER deployment API."""

import argparse
from functools import lru_cache
from pathlib import Path
from statistics import median


PROFILES = {
    "default": (),
    "sparse": ("stage1.min_shared_rows=1",),
    "neighbor": ("stage1.min_shared_rows=1", "verify.spatial_tol=1"),
}


def windows(stamps, count, exclusion_s):
    """Use the current scan as keyframe. Neither look ahead nor reuse a possible database scan."""
    if not 1 <= count <= 5 or len(stamps) < 2 or not 0 < exclusion_s < float("inf"):
        raise ValueError("Choose 1–5 scans and a positive exclusion interval.")
    intervals = [b - a for a, b in zip(stamps, stamps[1:])]
    if min(intervals) <= 0:
        raise ValueError("Submaps need strictly increasing timestamps.")
    gap = 5 * median(intervals)
    start = 0
    result = []
    for i, stamp in enumerate(stamps):
        if i and intervals[i - 1] > gap:
            start = i
        start = max(start, i - count + 1)
        while start < i and stamp - stamps[start] >= exclusion_s * 1e9:
            start += 1
        result.append(range(i, start - 1, -1))
    return result


class Clouds:
    """Provide indexed clouds on demand for both feature extraction and GICP refinement."""

    def __init__(self, handler, files, poses, ranges):
        self.files, self.poses, self.ranges = files, poses, ranges
        if len(files) != len(poses) or len(poses) != len(ranges):
            raise ValueError("Expected one file and one GICP pose for each registered scan.")
        # Newest-first traversal touches the oldest scan last. Keep one spare slot
        # so reading the next keyframe doesn't evict the overlap we need next.
        self.read = lru_cache(maxsize=1 + max(map(len, ranges)))(handler.load_scan_file)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        from inlier.eval.submaps import build_submap
        points = build_submap(self.read, self.files, self.poses, self.ranges[index])
        if points is None:
            raise ValueError(f"No valid returns in submap {index + 1}.")
        return points


class StudioSource:
    name = "generic"
    stride = 1

    def __init__(self, root, count, exclusion_s):
        self.path, self.n_scans, self.exclusion_s = root, count, exclusion_s
        self.tag = f"studio_past_{count}_s1"

    def describe(self):
        return {"dataset_type": self.name, "path": str(self.path), "n_scans": self.n_scans,
                "stride": 1, "window": "causal", "gap_factor": 5, "exclusion_s": self.exclusion_s}

    def load(self):
        from inlier.eval.datasets.base import Sequence
        from inlier.eval.datasets.generic import Generic_Handler
        handler = Generic_Handler(verbose=False, bin_cols=4)
        files = handler.list_scan_files(self.path)
        poses, stamps = handler.load_poses(self.path)
        ranges = windows([round(t * 1e9) for t in stamps], self.n_scans, self.exclusion_s)
        return Sequence(poses, Clouds(handler, files, poses, ranges), stamps, list(stamps), self.describe())


def main():
    from inlier.cli._sources import parse_exclusion
    from inlier.config import load, resolve
    from inlier.eval.deploy import DeploySpec, run
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--threshold", required=True, type=float)
    parser.add_argument("--exclusion-seconds", required=True, type=float)
    parser.add_argument("--scans", required=True, type=int)
    parser.add_argument("--profile", choices=PROFILES, default="default")
    args = parser.parse_args()
    source = StudioSource(args.folder / "query", args.scans, args.exclusion_seconds)
    spec = DeploySpec(resolved=resolve(load(overrides=list(PROFILES[args.profile])), mode="deploy"), source=source,
                      exclusion=parse_exclusion(f"seconds={args.exclusion_seconds}"),
                      threshold=args.threshold, output_dir=args.folder / "inlier",
                      cache_dir=args.folder / "cache", score_matrices=False, tag=source.tag)
    print(run(spec).summary())


if __name__ == "__main__":
    main()
