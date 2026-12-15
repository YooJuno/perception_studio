import csv
from collections import defaultdict
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from tools.nuscenes_track_review import TRACK_COLUMNS, coverage, edited_frames, metrics, nusc, revised_candidates, tracks_for_review


class NuScenesTrackReviewTests(unittest.TestCase):
    def test_coverage_separates_measured_predictions_gaps_and_zero_returns(self):
        annotations = tuple(nusc.Annotation((x, 0., 0.), (2., 4., 1.), (1., 0., 0., 0.), "vehicle.car",
                                            str(x), points, 0, "1", "v0-40")
                            for x, points in ((5, 3), (10, 7), (15, 32), (20, 0)))
        frame = nusc.Frame("scene-0001", "scan", "sample", 100, True, Path("scan.bin"), None, 200,
                           (1., 0., 0., 0.), (0., 0., 0.), (1., 0., 0., 0.), (0., 0., 0.), annotations)
        dataset = SimpleNamespace(keyframes=[frame])
        raw = defaultdict(list, {(frame.frame, "studio", "car"): [
            metrics.Candidate((5., 0.), .9, "5"),
            metrics.Candidate((10., 0.), .8, "10", True),
            metrics.Candidate((20., 0.), .85, "20"),
        ]})
        result = coverage(dataset, raw, metrics._ground_truth(dataset), .35, {"tp": 2, "fn": 1})
        self.assertEqual(result["totals"], {"observed": 1, "predicted_only": 1, "missed": 1})
        self.assertEqual(result["zero_return_unscored"], 1)
        self.assertEqual(result["lidar"][2]["missed"], 1)
        self.assertEqual(result["images"][0]["predicted_only"], 1)
        self.assertEqual([row["lidar_points"] for row in result["cases"]], [32, 7])

    def test_native_alignment_and_revision_metrics_use_the_same_position(self):
        with TemporaryDirectory() as temporary:
            run = Path(temporary)
            (run / "native").mkdir()
            calibrated = (2**-.5, 0., 0., 2**-.5)
            sensor = (1.2, .4, 2.)
            tilt = (math.cos(.1), 0., math.sin(.1), 0.)
            frame = nusc.Frame("scene-0001", "token", "sample", 100, True, run / "scan.bin", None, 1,
                               tilt, (0., 0., 0.), calibrated, sensor, ())
            row = {"frame": frame.frame, "timestamp_ns": frame.timestamp_ns, "timestamp_domain": "nuscenes_unix"}
            with (run / "scans.tsv").open("w", newline="") as file:
                writer = csv.writer(file, delimiter="\t")
                writer.writerow(nusc.MANIFEST_COLUMNS)
                writer.writerow((frame.scene, frame.frame, frame.timestamp_ns, 1, frame.cloud,
                                 *nusc._rotation_matrix(calibrated), *sensor))
            with (run / "native/tracks.tsv").open("w", newline="") as file:
                writer = csv.writer(file, delimiter="\t")
                writer.writerow(TRACK_COLUMNS)
                writer.writerow((frame.scene, frame.frame, "studio", "7", 0, .9, 1., 7., 3., 4., 2., 2., 0., 1, 0))
            tracks = tracks_for_review(run, [row], {"scene": frame.scene, "score": .35})
            observation = tracks[0]["observations"][0]
            np.testing.assert_allclose(observation["box_lidar"]["center_m"], [7., -1., 1.])
            observation.update(state="unreviewed", source_track_id="7")
            dataset = SimpleNamespace(keyframes=[frame])
            position = metrics._ego_box_center(frame, 1., 7., 3.)
            before = {(frame.frame, "studio", "car"): [metrics.Candidate(position, .9, "7")]}
            after, decided = revised_candidates(dataset, tracks, before, .35)
            self.assertFalse(edited_frames(before, after, .35))
            self.assertFalse(decided)

            observation["evidence"] = "interpolated"
            pending, _ = revised_candidates(dataset, tracks, before, .35)
            self.assertFalse(pending)
            observation["state"] = "accepted"
            approved, decided = revised_candidates(dataset, tracks, before, .35)
            self.assertFalse(edited_frames(before, approved, .35))
            self.assertEqual(decided, {frame.frame})
