from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest

import numpy as np

from tools.driving_perception import atomic_json
from tools.driving_road_tracks import observations, describe, track_history, write_links


def capture(i, objects, *, lateral=0., measured=False, state="unknown", stationary=False):
    pose = np.eye(4)
    pose[:3, 3] = [0. if stationary else 2.*i, lateral, 0.]
    frame = dict(index=20+i, world_from_lidar=pose, world_from_ego=pose)
    camera = dict(K=np.array([[800., 0., 640.], [0., 800., 360.], [0., 0., 1.]]),
                  T_camera_source=np.array([[0., -1., 0., .1], [0., 0., -1., 1.5],
                                            [1., 0., 0., 0.], [0., 0., 0., 1.]]),
                  timestamp_ns=1_000_000_000 + 500_000_000*i)
    hits = []
    for obj in objects:
        x, y, z = np.array(obj) - pose[:3, 3]
        u, v = 640. + (.1-y)*800./x, 360. + (1.5-z)*800./x
        w, h = 150./x, 330./x
        hit = dict(kind="signal", bounds=[u-w, v-h, u+w, v+h], state=state)
        if measured:
            hit["ego_xyz"] = [x, y, z]
        hits.append(hit)
    return observations(frame, camera, hits)


LEFT = (25., 2., 5.)
RIGHT = (25., -2., 5.)


class RoadTracksTest(unittest.TestCase):
    def test_different_queries_same_infrastructure_and_exposure_pose(self):
        sights = []
        for i in (4, 5, 0, 1, 2, 3):
            # Reverse detector confidence order, include a gap and a color change.
            objects = [LEFT, RIGHT] if i % 2 == 0 else [RIGHT, LEFT]
            if i == 2:
                objects = [LEFT]
            sights.extend(capture(i, objects, lateral=i*.25, state="red" if i < 2 else "green"))
        result = describe(sights)
        self.assertEqual(len(result), 2)
        first, second = result
        self.assertEqual(first["source"], "triangulated")
        self.assertEqual([v["ordinal"] for v in first["views"]], [0, 1, 0, 1, 0, 1])
        self.assertEqual([v["index"] for v in second["views"]], [20, 21, 23, 24, 25])
        self.assertEqual([v["state"] for v in second["views"]], ["red"]*2 + ["green"]*3)
        for track, target in zip(result, (LEFT, RIGHT)):
            for view in track["views"]:
                i = view["index"] - 20
                np.testing.assert_allclose(view["ego_xyz"], np.array(target) - [i*2, i*.25, 0.], atol=1e-6)
        self.assertEqual(describe(sights[::-1]), result)

    def test_stopped_camera_keeps_ids_without_fake_parallax_or_color(self):
        result = describe(sum([capture(i, [LEFT, RIGHT], stationary=True, state="red" if i == 0 else "unknown")
                               for i in range(4)], []))
        self.assertEqual(len(result), 2)
        for track in result:
            self.assertEqual(track["source"], "bearing")
            self.assertNotIn("range_m", track["views"][0])
            self.assertEqual(track["views"][1]["state"], "unknown")

    def test_repeated_lidar_support_can_locate_stationary_signals(self):
        sights = sum([capture(i, [LEFT], stationary=True, measured=i != 1) for i in range(3)], [])
        result, = describe(sights)
        self.assertEqual((result["source"], result["measured"]), ("lidar", 2))
        self.assertAlmostEqual(result["views"][1]["range_m"], np.hypot(25., 2.))

    def test_no_silent_jump_to_a_duplicate_another_class_or_late_target(self):
        a = capture(0, [LEFT], stationary=True)
        b = capture(1, [LEFT, LEFT], stationary=True)
        c = capture(2, [LEFT], stationary=True)
        self.assertEqual(describe(a+b+c), [])
        b[0].kind = "sign"
        self.assertEqual(describe(a + b[:1] + c), [])
        self.assertEqual(describe(a+c+capture(5, [LEFT], stationary=True)), [])

    def test_timeline_keeps_missing_frames_and_ambiguous_colors_distinct(self):
        views = sum([capture(i, [LEFT], state=state, stationary=True)
                     for i, state in [(4, "green"), (1, "unknown"), (0, "red"), (3, "green")]], [])
        track, = describe(views)
        summary = track_history(track)
        self.assertEqual(summary["kind"], "signal")
        self.assertEqual([v["index"] for v in summary["views"]], [20, 21, 23, 24])
        self.assertEqual([v["state"] for v in summary["views"]], ["red", "unknown", "green", "green"])

    def test_history_distinguishes_conflicting_and_missing_text(self):
        views = []
        for i, reading in enumerate(("GIVE WAY", "", "GIVE WAX", "GIVE WAY", "GIVE WAY")):
            v, = capture(i, [LEFT], stationary=True)
            v.kind, v.reading = "sign", reading
            views.append(v)
        track, = describe(views)
        summary = track_history(track)
        self.assertEqual(summary["text"], "GIVE WAY")
        self.assertEqual([v["state"] for v in summary["views"]],
                         ["matched", "unknown", "conflict", "matched", "matched"])
        self.assertNotIn("GIVE WAX", json.dumps(summary))
        track["label"] = None
        self.assertEqual({v["state"] for v in track_history(track)["views"]}, {"unknown"})

    def test_neighbors_skip_unobserved_frames_and_keep_the_original_measurements(self):
        with TemporaryDirectory() as work:
            path = Path(work)
            (path / "frames").mkdir()
            sights = []
            for i in (3, 0, 2):
                samples = capture(i, [LEFT], lateral=i*.5, measured=True)
                sights.extend(samples)
                atomic_json(path / "frames" / f"{i+20}.json", dict(objects=[dict(kind="signal", range_m=77.)]))
            histories = []
            counts = write_links(path, sights, atomic_json, histories=histories)
            self.assertEqual([v['index'] for v in histories[0]['views']], [20, 22, 23])
            self.assertEqual(counts, dict(road_tracks=1, linked_boxes=3, lidar_tracks=1, triangulated_tracks=0, text_tracks=0))
            row = json.loads((path / "frames/22.json").read_text())["objects"][0]
            self.assertEqual(row["range_m"], 77.)
            self.assertEqual(row["link"]["position"], 2)
            self.assertEqual(row["link"]["previous"], 20)
            self.assertEqual(row["link"]["next"], 23)
            self.assertFalse((path / "frames/21.json").exists())
