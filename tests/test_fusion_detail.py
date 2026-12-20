from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

import cv2
import numpy as np

from tools import fusion_detail as detail, fusion_replay
from tools.driving_adaptive import AdaptiveSceneTracker
from tools.fusion_scores import load_weights
from tools.fusion_tracker import mini_policy
from tools.fusion_routing import WEIGHTS
from tools.processing_queue import read_json
from test_fusion_replay import camera, car
from test_fusion_sweeps import person


def view(name="CAM_FRONT"):
    return dict(camera(0, name), detections=[], image_size=[1600, 900],
                K=[[1000., 0., 800.], [0., 1000., 450.], [0., 0., 1.]])


def pixel(bounds=(304, 246, 336, 333), score=.8):
    return dict(class_name="person", confidence=score, bbox_xyxy=list(bounds), image_size=[640, 640])


def candidate(y=0., score=.2):
    return dict(person(20., score), center=[20., y, .70])


class DetailTests(unittest.TestCase):
    def test_full_view_endpoint_requires_current_returns_and_uses_world_coordinates(self):
        world = np.eye(4)
        world[1, 3] = 14.
        frame = dict(world_from_lidar=world)
        model = Mock(position=[20., 14., .7])
        raw = dict(candidate(score=.5), camera_evidence=[dict(score=.8, iou=.7)])
        original = deepcopy(raw)
        points = np.array([[19.8, .03, .7], [19.8, -.04, .7]])

        def observations(box, scan, taken=()):
            return list(detail.endpoint_observations(frame, [model], [box], [0., 0.], taken, lambda _: scan))

        observed, = observations(raw, points)
        np.testing.assert_allclose(observed["center"], [20., 14., .7])
        self.assertEqual(observed["detail_returns"], 2)
        self.assertEqual(observations(raw, points[:1]), [])
        self.assertEqual(observations(raw, points * 1.5), [])
        self.assertEqual(observations(raw, points, [observed]), [])
        self.assertEqual(observations(dict(raw, camera_evidence=[]), points), [])
        self.assertEqual(raw, original)

    def test_pending_excludes_strong_and_merges_scans_without_adding_confidence(self):
        raw = [candidate(), candidate(6.), dict(candidate(), center=[31., 0., .7]), car(20.)]
        paired = [candidate(.12, .30)]
        original = deepcopy((raw, paired))
        row, = detail.pending(raw, paired, [candidate(6.1, .6)], [0., 0.])
        self.assertEqual(row["confidence"], .30)
        self.assertTrue(row["previous_sweep"])
        self.assertEqual((raw, paired), original)
        self.assertEqual(detail.pending(raw, [], [candidate(6.1, .6), candidate(.2, .35)], [0., 0.]), [])

    def test_budget_covers_each_location_once_across_cameras(self):
        views = [view("B"), view("A")]
        tiles = detail.plan([candidate(0, .31), candidate(-11, .22), candidate(11, .19)], views)
        self.assertEqual(tiles, [detail.Tile("A", 480, 200), detail.Tile("A", 960, 200)])
        self.assertEqual(detail.plan([candidate()], [camera(0)]), [])
        self.assertEqual(detail.plan([candidate()], []), [])
        visible = dict(view(), detections=[pixel((784, 446, 816, 533))])
        self.assertEqual(detail.plan([candidate()], [visible]), [])

    def test_restore_edges_and_duplicate_suppression_preserve_full_frame(self):
        tile = detail.Tile("CAM_FRONT", 480, 200)
        cam = view()
        rows = [pixel(), pixel(score=.55), pixel((0, 240, 22, 339)), pixel((200, 250, 221, 639)),
                pixel(score=.29), dict(pixel(), class_name="truck"), pixel((300, 250, 330, 450))]
        original = deepcopy(rows)
        restored = list(detail.restore(tile, rows, cam["image_size"]))
        self.assertEqual(len(restored), 2)
        result, = detail.additional(cam, restored)
        self.assertEqual(result["bbox_xyxy"], [784, 446, 816, 533])
        self.assertEqual(result["image_size"], cam["image_size"])
        self.assertEqual(result["confidence"], .8)
        self.assertEqual(result["tile"], [480, 200, 1120, 840])
        self.assertEqual(detail.additional(dict(cam, detections=[result]), restored), [])
        self.assertEqual(rows, original)

    def test_cache_only_reuses_pixels_and_detects_image_revision(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "frame.png"
            image = np.zeros((900, 1600, 3), np.uint8)
            image[200:840, 480:1120] = (10, 20, 30)
            self.assertTrue(cv2.imwrite(str(path), image))
            cam = dict(view(), image=path)
            tile = detail.Tile(cam["camera_id"], 480, 200)
            cache = detail.CropPredictor(Path(root), read_json(WEIGHTS)["yolox_sha256"])
            cache.model = Mock()
            cache.model.predict.return_value = [pixel()], {}
            self.assertEqual(cache(cam, tile), [pixel()])
            crop = cache.model.predict.call_args.args[0]
            self.assertEqual(crop.shape, (640, 640, 3))
            self.assertTrue(np.all(crop == [10, 20, 30]))
            self.assertEqual(cache(dict(cam, K=np.eye(3)), tile), [pixel()])
            self.assertEqual(cache.stats()["cache_hits"], 1)
            cache(cam, detail.Tile(cam["camera_id"], 0, 200))
            self.assertTrue(cv2.imwrite(str(path), image // 2))
            cache(cam, tile)
            self.assertEqual(cache.model.predict.call_count, 3)
            with self.assertRaisesRegex(ValueError, "does not belong"):
                cache(cam, detail.Tile("CAM_BACK", 480, 200))
            with self.assertRaisesRegex(ValueError, "size differs"):
                cache(dict(cam, image_size=[1280, 900]), tile)

    def test_observations_require_current_returns_and_accepted_view(self):
        predict = Mock(return_value=[pixel()])
        samples = detail.DetailReview(predict)
        points = np.array([[19.8, 0., .7]])
        for cams, rays in (([], points), ([view()], points * .5), ([view()], points * 1.5), ([view()], points)):
            samples.observe([], [], [candidate()], cams, [0., 0.], rays)
        track = dict(candidate(), id="track-10", velocity=[.1, .2], coasting=True,
                     interpolated=True, gap_support="occluded")
        groups = [[], [], [], [track]]
        extra, counts = samples.finish([dict(world_from_lidar=np.eye(4))] * 4, groups, [[], [], [], []])
        self.assertEqual([len(group) for group in extra], [0, 0, 0, 1])
        self.assertEqual(predict.call_count, 1)
        self.assertEqual(counts["measured"], 1)
        self.assertEqual(track["id"], "track-10")
        self.assertFalse(track["coasting"])
        self.assertNotIn("gap_support", track)
        self.assertNotIn("interpolated", track)
        self.assertEqual(track["detail_returns"], 1)
        self.assertEqual(extra[3][0]["velocity"], [.1, .2])
        self.assertTrue(extra[3][0]["previous_sweep"])

    def test_replay_and_driving_use_the_same_accepted_views(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "cloud.bin"
            points = np.array([[19.8, 0., .7]], dtype="<f4")
            np.pad(points, ((0, 0), (0, 2))).tofile(path)
            predict = Mock(return_value=[pixel()])
            stamp = 1_000_000_000
            cam = dict(view(), timestamp_ns=stamp)
            frame = dict(scene="city", frame="1", timestamp_ns=stamp, world_from_ego=np.eye(4),
                         world_from_lidar=np.eye(4), lidar=path, cameras=[cam])
            streams = dict(lidar=[[]], sweeps=[[candidate()]])
            policy = mini_policy(pedestrian_motion=True)
            for mode in ("normal", "dropout", "delay", "yaw", "lidar", "confirmed"):
                predict.reset_mock()
                rows, stats = fusion_replay.replay([frame], [[]], streams, load_weights(),
                                                   ("all", 1, 1, 2., 180), mode, policy,
                                                   recovery=True, offline=True, detail=predict)
                self.assertEqual(predict.call_count, int(mode == "normal"))
                self.assertEqual(len(rows[0]["detected"]), int(mode == "normal"))
                self.assertFalse(rows[0]["tracks"])
                if mode == "normal":
                    baseline = stats["detail"]
            tracker = AdaptiveSceneTracker(read_json(WEIGHTS)["yolox_sha256"], offline=True,
                                           two_sweeps=True, detail=predict)
            tracker.update(frame, [], [cam], [[]], points, paired=[candidate()])
            tracks, stats = tracker.refine([frame], lambda _: points)
            self.assertEqual(stats["detail"], baseline)
            self.assertEqual(tracks, [[]])
            untracked, = tracker.untracked(0, frame)
            self.assertEqual(untracked["ego_xy"], [20., 0.])
            self.assertNotIn("id", untracked)

    def test_no_temporal_duplicate_or_choice_between_nearby_identities(self):
        cam = view()
        predict = Mock(return_value=[pixel()])
        review = detail.DetailReview(predict)
        for _ in range(2):
            review.observe([], [candidate()], [], [cam], [0., 0.], np.array([[20., 0., .7]]))
        nearby = [dict(candidate(y), id=str(y), coasting=False) for y in [-.45, .45]]
        saved = deepcopy(nearby)
        rows, counts = review.finish([dict(world_from_lidar=np.eye(4))] * 2,
                                     [[], nearby], [[candidate()], []])
        self.assertEqual(rows[0], [])
        self.assertEqual(len(rows[1]), 1)
        self.assertEqual(predict.call_count, 1)
        self.assertEqual(counts["matched"], 0)
        self.assertEqual(nearby, saved)


if __name__ == "__main__":
    unittest.main()
