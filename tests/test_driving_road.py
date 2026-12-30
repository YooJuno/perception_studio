from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from tools import driving_road as road
from tools.driving_live_road import LiveRoad, SignReader, access_mask, forward_camera, road_strips
from tools.driving_road_markings import crossing_bars, lane_curves, painted_segments
from tools import driving_road_models as networks
from tools.driving_road_geometry import ProjectedScan, fuse, lane_traces, project, region_support, road_surface


def setup_camera():
    # Vehicle forward, left, up -> camera right, down, forward.
    transform = np.array([[0., -1., 0., 0.], [0., 0., -1., 1.5], [1., 0., 0., 0.], [0., 0., 0., 1.]])
    camera = dict(T_camera_source=transform, camera_id="front", image_size=[160, 90],
                  K=np.array([[100., 0., 80.], [0., 100., 45.], [0., 0., 1.]]), timestamp_ns=99)
    return dict(scene="road", frame="token", index=17, timestamp_ns=100, ego_from_lidar=np.eye(4),
                cameras=[camera]), camera


def boxes():
    return [dict(kind="sign", score=.82, bounds=[65., 30., 95., 60.])]


class PlaybackRoadTest(unittest.TestCase):
    def test_ocr_loads_once_on_the_first_readable_sign(self):
        frame, camera = setup_camera()
        image = np.zeros((90, 160, 3), np.uint8)
        empty = np.zeros(image.shape[:2], np.uint8)
        runner = LiveRoad.__new__(LiveRoad)
        runner.access_lane, runner.lane = False, None
        runner.model, runner._make_reader = Mock(), Mock()
        runner._make_reader.return_value.read.return_value = "50"

        def infer(hits):
            runner.model.infer.return_value = hits, (empty, empty)
            return runner.infer(frame, camera, image, np.empty((0, 3)))

        self.assertFalse(infer([])["ocr_unavailable"])
        small = infer([dict(kind="sign", score=.82, bounds=[65., 30., 75., 38.])])
        self.assertEqual(small["objects"][0]["kind"], "sign")
        self.assertNotIn("live_reading", small["objects"][0])
        runner._make_reader.assert_not_called()
        for _ in range(2):
            self.assertEqual(infer(boxes())["objects"][0]["live_reading"], "50")
        runner._make_reader.assert_called_once()
        self.assertEqual(runner.reader.read.call_count, 2)

    def test_access_lane_uses_rgb_logits_and_preserves_camera_mapping(self):
        logits = np.full((1, 1, 384, 640), -1., np.float32)
        logits[:, :, :, 320:] = -.8
        model = Mock()
        model.run.return_value = (logits,)
        mask = access_mask(model, np.full((90, 160, 3), [255, 0, 0], np.uint8), (90, 160))
        tensor = model.run.call_args.args[1]["modelInput"]
        np.testing.assert_array_equal(tensor[0, :, 0, 0], [1., 0., 0.])
        self.assertEqual(mask.shape, (90, 160))
        self.assertTrue(mask[:, 80:].all() and not mask[:, :80].any())
        logits[0, 0, 1, 1] = np.nan
        with self.assertRaises(ValueError):
            access_mask(model, np.zeros((20, 20, 3), np.uint8), (20, 20))

    def test_live_text_needs_agreement_in_the_same_image(self):
        reader = SignReader.__new__(SignReader)
        reader.korean = False
        reader.detector = reader.reader = reader.alphabet = None
        image = np.zeros((120, 180, 3), np.uint8)
        bounds = [30., 20., 100., 90.]
        with patch.object(networks.sign_text, "read", side_effect=["GIVE WAY", "GIVE WAY", "GIVE", "GIVE WAY", None]):
            self.assertEqual(reader.read(image, bounds), "GIVE WAY")
            self.assertIsNone(reader.read(image, bounds))
            self.assertIsNone(reader.read(image, bounds))
        reader.korean = True
        with patch.object(networks.sign_text, "korean_words", side_effect=[["회덕분기점"], ["회덕분기점"]]):
            self.assertEqual(reader.read(image, bounds), "회덕분기점")

    def test_optional_models_cannot_erase_base_detections(self):
        frame, camera = setup_camera()
        runner = LiveRoad.__new__(LiveRoad)
        runner.model, runner.lane, runner.reader = Mock(), Mock(), Mock()
        runner.access_lane = True
        runner.lane.run.side_effect = ValueError("unexpected lane output")
        runner.reader.read.side_effect = ValueError("unexpected OCR output")
        empty = np.zeros((90, 160), np.uint8)
        runner.model.infer.return_value = boxes(), (empty, empty)
        with patch("builtins.print"):
            out = runner.infer(frame, camera, np.zeros((90, 160, 3), np.uint8), np.empty((0, 3)))
        self.assertTrue(out["lane_unavailable"] and out["ocr_unavailable"])
        self.assertEqual(out["lane_model"], "yolop")
        self.assertEqual(out["objects"][0]["kind"], "sign")
        self.assertNotIn("live_reading", out["objects"][0])

    def test_only_an_available_forward_camera_is_used(self):
        frame, camera = setup_camera()
        other = dict(camera, camera_id="unnamed")
        other["T_camera_source"] = np.eye(4)
        self.assertIsNone(forward_camera(frame, [other, dict(camera, timestamp_ns=101),
                                                 dict(camera, source_timestamp_ns=101)]))
        self.assertIs(forward_camera(frame, [other, camera]), camera)
        self.assertIsNone(forward_camera(frame, []))

    def test_road_extent_needs_both_ground_support_and_image_mask(self):
        frame, camera = setup_camera()
        cloud = np.array([[x, y, 0.] for x in (8., 8.2, 8.4) for y in (-.15, 0., .15)])
        scan = project(cloud, frame, camera)
        empty = np.zeros((90, 160), np.uint8)
        self.assertEqual(road_strips(scan, (empty, empty)), ([], []))
        painted = empty.copy()
        painted[:, 79:81] = 1
        surface, paint = road_strips(scan, (1 - empty, painted))
        self.assertTrue(paint and surface)
        self.assertTrue(all(6.5 < x < 10. and -.9 < right < left < .9 for x, right, left in surface))
        self.assertTrue(all(-.2 < right < left < .2 for x, right, left in paint))
        sparse = project(cloud[:2], frame, camera)
        self.assertEqual(road_strips(sparse, (1 - empty, painted)), ([], []))

    def test_curves_follow_observations_without_extending_across_gaps(self):
        paint = []
        for x in np.arange(5., 20., .25):
            if 11. <= x < 14.:
                continue
            y = round(1.6 + .009*(x - 12.)**2, 1)
            paint.append([x, y - .1, y + .1])
        curves = lane_curves(paint, [])
        self.assertEqual([(c[0][0], c[-1][0]) for c in curves], [(5.125, 10.875), (14.125, 19.875)])
        for curve in curves:
            x, y = np.array(curve).T
            np.testing.assert_allclose(y, 1.6 + .009*(x - 12.125)**2, atol=.06)
            self.assertLess(np.max(abs(np.diff(y, n=2))), .005)

    def test_rejects_short_wide_and_transverse_marks(self):
        paint = [[x, -2., 2.] for x in np.arange(4., 11., .25)]
        paint.extend([[x, .2, .5] for x in np.arange(13., 16., .25)])
        paint.extend([[x, x-20., x-19.8] for x in np.arange(17., 22., .25)])
        self.assertEqual(lane_curves(paint, []), [])

    def test_visible_paint_rejects_a_curb_and_keeps_the_gap_between_dashes(self):
        frame, camera = setup_camera()
        camera["K"][:2] *= 8.
        camera["image_size"] = [1280, 720]
        scan = project(np.empty((0, 3)), frame, camera)
        levels = np.zeros((168, 180))
        curves = lane_curves([[x, -.1, .1] for x in np.arange(6., 16., .25)], [])
        image = np.full((720, 1280, 3), 60, np.uint8)
        image[:, 640:] = 180
        self.assertFalse(painted_segments(curves, scan, levels, image))
        image.fill(60)
        for start, color in [(7., (220, 220, 220)), (12., (20, 130, 180))]:
            corners = np.array([[x, y, 0.] for x, y in [(start, -.08), (start+2., -.08),
                                                       (start+2., .08), (start, .08)]])
            poly = project(corners, frame, camera).pixels
            cv2.fillConvexPoly(image, np.rint(poly).astype(np.int32), color)
        first, second = painted_segments(curves, scan, levels, image)
        self.assertLess(first[-1][0], 9.25)
        self.assertGreater(second[0][0], 11.75)
        self.assertFalse(painted_segments(curves, scan, levels + np.nan, image))
        shadow = np.minimum(image, 90).astype(np.uint8)
        shadow[image == 60] = 40
        self.assertTrue(painted_segments(curves, scan, levels, shadow))
        self.assertFalse(painted_segments(curves, scan, levels, shadow // 2))

    def test_crossing_needs_individual_stripes_regular_spacing_and_observed_ground(self):
        frame, camera = setup_camera()
        camera["image_size"] = [1280, 720]
        camera["K"][:2] *= 8.
        cloud = np.array([[x, y, 0.] for x in np.arange(5., 18., .5) for y in np.arange(-3., 3., .2)])
        scan = project(cloud, frame, camera)
        support = np.ones(len(scan.xyz), bool)
        surface = [[x, -3., 3.] for x in np.arange(5., 18., .25)]

        def detect(offsets, ground=support, spans=surface):
            bgr = np.zeros((720, 1280, 3), np.uint8)
            for y in offsets:
                corners = np.array([[8., y-.25, 0.], [12.5, y-.25, 0.], [12.5, y+.25, 0.], [8., y+.25, 0.]])
                poly = project(corners, frame, camera).pixels
                cv2.fillConvexPoly(bgr, np.rint(poly).astype(np.int32), (210, 210, 210))
            return crossing_bars(bgr, scan, scan.xyz[ground], spans)

        self.assertFalse(detect([0., 1.]))
        self.assertFalse(detect([-1., 0., 1.7]))
        self.assertFalse(detect([-1., 0., 1.], ground=~support))
        self.assertFalse(detect([-1., 0., 1.], spans=[]))
        bars = detect([-1., 0., 1.])
        self.assertEqual(len(bars), 3)
        np.testing.assert_allclose(sorted(np.mean(bars, axis=1)[:, 1]), [-1., 0., 1.], atol=.05)
        paint = [[x, y-.2, y+.2] for x in np.arange(8., 12.5, .25) for y in (-1., 0., 1., 2.5)]
        self.assertEqual(len(lane_curves(paint, [])), 4)
        curves = lane_curves(paint, bars)
        self.assertEqual(len(curves), 1)
        self.assertTrue(all(y == 2.5 for _, y in curves[0]))


class RoadNetworkTest(unittest.TestCase):
    def test_verify_before_installing_or_replacing_model(self):
        with TemporaryDirectory() as folder:
            payload = b"fixed"
            spec = networks.Model("https://example.org/file", len(payload), sha256(payload).hexdigest())
            with patch.dict(networks.MODELS, lane=spec), patch.object(networks, "urlopen") as fetch:
                with self.assertRaises(ValueError):
                    networks.model_path(folder, "lane")
                fetch.assert_not_called()
                path = Path(folder) / "lane.onnx"
                path.write_bytes(b"older")
                fetch.return_value = BytesIO(b"wrong")
                with self.assertRaises(ValueError):
                    networks.model_path(folder, "lane", download=True)
                self.assertEqual(path.read_bytes(), b"older")
                fetch.return_value = BytesIO(payload)
                self.assertEqual(networks.model_path(folder, "lane", download=True).read_bytes(), payload)
                self.assertEqual(networks.model_path(folder, "lane"), path)
                self.assertEqual(fetch.call_count, 2)

    def test_letterbox(self):
        image = np.zeros((90, 160, 3), np.uint8)
        image[..., 0] = 255
        tensor, crop = networks.lane_tensor(image)
        self.assertEqual(tensor.shape, (1, 3, 640, 640))
        self.assertEqual(tensor.dtype, np.float32)
        self.assertEqual(crop, (0, 140, 640, 360))
        self.assertGreater(tensor[0, 0, 140, 0], 2.)
        self.assertLess(tensor[0, 0, 139, 0], 0.)

    def test_detector_queries_are_clipped_deduplicated_and_rejected_if_invalid(self):
        scores = np.zeros((1, 300, 2))
        queries = np.zeros((1, 300, 4))
        scores[0, :5] = [[.45, .05], [.08, .74], [.95, .08], [.2, .3], [.6, .5]]
        queries[0, :5] = [[0., .25, .2, .2], [.01, .25, .2, .2], [.8, .6, .1, .2],
                          [.45, .5, .1, .2], [.3, .6, .001, .001]]
        hits = networks.decode_objects(scores, queries, (1600, 900))
        self.assertEqual([h["kind"] for h in hits], ["sign", "signal"])
        np.testing.assert_allclose(hits[1]["bounds"], [0, 135, 176, 315])
        scores[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            networks.decode_objects(scores, queries, (1600, 900))

    def test_cone_box_unletterboxes_and_deduplicates(self):
        image = np.zeros((208, 416, 3), np.uint8)
        image[100:133, 191:225] = [230, 110, 33]
        raw = np.zeros((1, 10647, 6), np.float32)
        raw[0, :3] = [[208, 210, 40, 60, .9, .9], [209, 210, 40, 60, .8, .9],
                      [300, 210, 20, 40, .5, .5]]
        net = unittest.mock.Mock()
        net.run.return_value = [raw]
        hits = networks.cone_boxes(image, net)
        self.assertEqual([hit["kind"] for hit in hits], ["cone"])
        self.assertEqual(hits[0]["bounds"], [188., 76., 228., 136.])
        image[100:133, 191:225] = [246, 18, 13]
        self.assertEqual(networks.cone_boxes(image, net), [])

    def test_simple_lamps_require_agreement_with_visible_color(self):
        for label, rgb in (("red", [255, 5, 0]), ("yellow", [255, 190, 0]), ("green", [0, 220, 110])):
            color = np.full((28, 12, 3), rgb, dtype=np.uint8)
            probs = np.zeros((1, len(networks.LAMP_CLASSES)))
            probs[0, networks.LAMP_CLASSES.index(label)] = .94
            probs[0, 6] = .06
            self.assertEqual(networks.lamp_decision(probs, color), (label, .94, "direct"))
            for wrong in (color // 5, 255 - color, color[:7]):
                self.assertEqual(networks.lamp_decision(probs, wrong)[0], "unknown")
            probs = np.roll(probs, 1, axis=1)
            self.assertEqual(networks.lamp_decision(probs, color)[0], "unknown")
            with self.assertRaises(ValueError):
                networks.lamp_decision(probs * 1.2, color)

    def test_vertical_lamp_rejects_walk_icons_and_opposing_locations(self):
        def scores(name):
            raw = np.zeros((1, len(networks.LAMP_CLASSES)))
            raw[0, networks.LAMP_CLASSES.index(name)] = 1.
            return raw

        amber = np.full((26, 25, 3), [250, 154, 52], np.uint8)
        self.assertEqual(networks.lamp_decision(scores("yellow"), amber), ("unknown", 1., "shape"))
        rgb = np.zeros((60, 25, 3), np.uint8)
        rgb[44:54, 7:18] = [250, 35, 20]
        self.assertEqual(networks.lamp_decision(scores("red"), rgb), ("unknown", 1., "pixels"))
        rgb[24:36, 7:18] = [247, 240, 222]
        self.assertEqual(networks.lamp_decision(scores("yellow"), rgb), ("yellow", 1., "direct"))
        self.assertEqual(networks.lamp_decision(scores("red,right"), rgb), ("unknown", 1., "arrows"))

    def test_two_inner_crops_and_upper_red_pixels_required_for_a_recheck(self):
        red = np.zeros((1, len(networks.LAMP_CLASSES)))
        red[0, 3] = 1.
        yellow = np.zeros_like(red)
        yellow[0, 7] = 1.
        rgb = np.zeros((60, 25, 3), np.uint8)
        rgb[10:20, 9:17] = [212, 51, 22]
        self.assertEqual(networks.lamp_decision(yellow, rgb, lambda _: red), ("red", 1., "inset"))
        conflict = iter([red, yellow])
        self.assertEqual(networks.lamp_decision(yellow, rgb, lambda _: next(conflict))[0], "unknown")
        self.assertEqual(networks.lamp_decision(yellow, rgb*0, lambda _: red)[0], "unknown")

    def test_cyan_green_requires_one_round_light_in_the_bottom_position(self):
        scores = np.zeros((1, len(networks.LAMP_CLASSES)))
        scores[0, networks.LAMP_CLASSES.index("unknown")] = 1.
        rgb = np.full((120, 40, 3), 35, np.uint8)
        cv2.circle(rgb, (20, 101), 13, (5, 239, 245), -1)
        self.assertEqual(networks.lamp_decision(scores, rgb), ("green", 0., "cyan_pixels"))
        two_lamps = rgb.copy()
        cv2.circle(two_lamps, (20, 24), 10, (245, 32, 10), -1)
        self.assertEqual(networks.lamp_decision(scores, two_lamps)[0], "unknown")
        self.assertEqual(networks.lamp_decision(scores, np.flipud(rgb))[0], "unknown")
        rgb[:, 20:] = (5, 239, 245)
        self.assertEqual(networks.lamp_decision(scores, rgb)[0], "unknown")


class RoadGeometryTest(unittest.TestCase):
    def test_cone_distinguishes_returns_ground_and_camera_only(self):
        frame, camera = setup_camera()
        ground = np.array([[x, y, 0.] for x in (9.8, 10., 10.2) for y in (-.10, 0., .10)])
        points = np.vstack((ground, [[9.96, 0., .25], [10.05, -.02, .49]]))
        hit = dict(kind="cone", bounds=[74., 53., 86., 60.], score=.82)
        direct = fuse(project(points, frame, camera), [hit], None)["cones"][0]
        self.assertEqual(direct["position_source"], "returns")
        self.assertEqual(direct["cluster"], 2)
        measured = fuse(project(ground, frame, camera), [hit], None)["cones"][0]
        self.assertEqual(measured["position_source"], "ground")
        self.assertGreaterEqual(measured["ground"], 3)
        self.assertAlmostEqual(measured["range_m"], 10.)
        camera_only = fuse(project(points[-1:], frame, camera), [hit], None)["cones"][0]
        self.assertNotIn("range_m", camera_only)

    def test_projection_and_axis(self):
        frame, camera = setup_camera()
        camera["T_camera_source"][0, 3] = .1
        points = np.array([[10., 2., .5], [-2., 0., 2.], [1., 20., .1]])
        scan = project(points, frame, camera)
        np.testing.assert_allclose(scan.pixels, [[61., 55.]])
        np.testing.assert_allclose(scan.xyz, points[:1])
        self.assertTrue(road.forward(frame, camera))
        camera["T_camera_source"][2, 0] = -1.
        self.assertFalse(road.forward(frame, camera))

    def test_compact_cluster_only(self):
        def support(x, z):
            pts = np.column_stack([x, np.zeros(len(x)), z])
            return region_support(boxes()[0], ProjectedScan(np.tile([80, 45], (len(x), 1)), pts, (160, 90)))

        hit = support([12., 12.1, 11.9, 28.], [1., 1.1, 1.2, 2.])
        self.assertEqual((hit["cluster"], hit["returns"], hit["range_m"]), (3, 4, 12.))
        for x, z in (([12., 12.2], [1., 1.2]), ([11., 11., 22., 22.], [1., 1.2, 1., 1.2]),
                     ([10.]*3, [.2, .3, .4]), ([10.]*3, [1., 1., 1.])):
            self.assertNotIn("range_m", support(x, z))

    def test_ground_and_mask_alignment(self):
        xyz = np.array([[10., y, .04] for y in np.arange(10)/4] + [[10., 0., 1.3], [30., 1., .1]])
        surface = road_surface(xyz, np.ones(len(xyz), dtype=bool))
        self.assertEqual(surface.tolist(), [True]*10+[False]*2)
        pixels = np.array([[80., 60.]]*5 + [[40., 60.]]*5 + [[80., 55.], [80., 52.]])
        scan = ProjectedScan(pixels, xyz, (160, 90))
        lane = np.zeros((45, 80), np.uint8)
        lane[23:40, 39:42] = 1
        layer = fuse(scan, [], (np.ones_like(lane), lane))
        self.assertEqual(len(layer["markings"]), 1)
        mark = layer["markings"][0]
        self.assertEqual(mark["returns"], 5)
        self.assertEqual(mark["matches"][0], [80., 60., 10., 0.])
        self.assertEqual(fuse(scan, [], None)["markings"], [])

    def test_offsets_for_two_lines_with_crosswalk_and_distant_clutter(self):
        marks = []
        for offset in (1.62, -1.8, 4.5):
            matches = [[80, 60, x, offset + .08*(x-10.) + dy]
                       for x in (5, 7, 9, 11, 13, 15) for dy in (-.03, .03)]
            marks.append(dict(matches=matches))
        marks.append(dict(matches=[[80, 60, 17., y] for y in np.arange(-5., 5., .10)]))
        result = lane_traces(marks)
        self.assertEqual([m["side"] for m in result], ["left", "right"])
        self.assertEqual([m["offset_m"] for m in result], [1.62, -1.8])
        for m in result:
            self.assertEqual(len(m["samples"]), 6)
            self.assertEqual(m["returns"], 12)
            self.assertLess(m["max_error_m"], .001)
        self.assertEqual(lane_traces(marks[:1]), result[:1])

    def test_no_trace_for_gaps_one_ring_or_extrapolated_paint(self):
        for xs in ([4, 6, 8, 18], [4, 5, 6, 7], [12, 14, 16, 18], [2, 4, 6, 8], [9]*50):
            matches = [[80., 60., x, 1.7] for x in xs for _ in range(3)]
            self.assertEqual(lane_traces([dict(matches=matches)]), [])

    def test_round_trip_packed_masks_with_padding(self):
        layers = np.arange(30, dtype=np.uint8).reshape(2, 3, 5) % 2
        packed = road.encode(boxes(), layers)
        hits, masks = road.decode(packed)
        self.assertEqual(hits, boxes())
        np.testing.assert_array_equal(masks, layers)
        self.assertEqual(road.decode(road.encode([], None)), ([], None))
        for shape in ([1, 1], [640, 640], [641, 1], [-1, 2]):
            with self.assertRaises(ValueError):
                road.decode(dict(packed, shape=shape))

    def test_ground_sign_filter_requires_calibrated_depth_and_road_mask(self):
        xy = np.column_stack((np.full(12, 45.), np.linspace(45., 76., 12)))
        cloud = np.column_stack((np.linspace(8.1, 9.8, 12), np.full(12, .5), np.zeros(12)))
        scan = ProjectedScan(xy, cloud, (100, 100))
        road = np.ones((100, 100), np.uint8)
        blank = np.zeros_like(road)
        hit = dict(kind="sign", bounds=[30., 40., 60., 80.], score=.85)
        layer = fuse(scan, [hit], (road, blank))
        self.assertEqual(layer["objects"], [])
        evidence, = layer["ground_signs"]
        self.assertEqual(evidence["ground"], 12)
        self.assertAlmostEqual(evidence["spread_m"], 1.7)
        self.assertEqual(hit.keys(), {"kind", "bounds", "score"})
        for masks in (None, (blank, blank)):
            self.assertEqual(len(fuse(scan, [hit], masks)["objects"]), 1)
        for safe in (dict(hit, kind="signal"), dict(hit, reading="SCHOOL ZONE")):
            self.assertEqual(len(fuse(scan, [safe], (road, blank))["objects"]), 1)

    def test_preserve_upright_single_ring_and_sparse_candidates(self):
        hit = dict(kind="sign", bounds=[15., 20., 80., 80.], score=.9)
        masks = (np.ones((100, 100), np.uint8), np.zeros((100, 100), np.uint8))
        for case in ("upright", "narrow", "shallow", "sparse"):
            with self.subTest(case=case):
                n = 7 if case == "sparse" else 12
                xy = np.column_stack((np.full(n, 45.), np.linspace(25., 73., n)))
                cloud = np.column_stack((np.linspace(8.1, 9.8, n), np.zeros((n, 2))))
                if case == "upright":
                    cloud[-1, 2] = 1.7
                if case == "narrow":
                    xy[:, 1] = 44.
                if case == "shallow":
                    cloud[:, 0] = 8.3
                layer = fuse(ProjectedScan(xy, cloud, (100, 100)), [hit], masks)
                self.assertEqual(len(layer["objects"]), 1)
                self.assertEqual(layer["ground_signs"], [])

    def test_image_cache_does_not_reuse_lidar_or_calibration(self):
        frame, camera = setup_camera()
        with TemporaryDirectory() as folder, patch.object(road, "read_points") as read:
            cache = road.InferenceCache(Path(folder))
            camera["image"] = Path(folder) / "frame.png"
            self.assertTrue(cv2.imwrite(str(camera["image"]), np.zeros((90, 160, 3), np.uint8)))
            read.return_value = np.array([[10., 0., z] for z in (1.4, 1.5, 1.6)])
            calls = []

            def infer(image, *, lanes):
                calls.append(lanes)
                return boxes(), None

            def run():
                return road.analyze(frame, "front", cache, infer, {"model": "test"})

            first = run()
            self.assertFalse(first["cached"])
            self.assertEqual(first["objects"][0]["range_m"], 10.)
            camera["T_camera_source"][0, 3] = 5.
            repeat = run()
            self.assertTrue(repeat["cached"])
            self.assertNotIn("range_m", repeat["objects"][0])
            self.assertEqual(read.call_count, 2)
            frame["cameras"].clear()
            missing = run()
            self.assertFalse(missing["available"])
            self.assertEqual(missing["objects"], [])
            self.assertEqual(calls, [True])
