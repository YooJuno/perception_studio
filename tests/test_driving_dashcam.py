import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

from tools.driving_dashcam import analyze, link, outlines, samples, source_key
from tools.driving_road_korean import horizontal_lamp, sign_symbol
from tools.driving_road_text import korean_words, hangul_runs


def housing(*lamps):
    image = np.full((36, 120, 3), 32, np.uint8)
    for position, rgb in lamps:
        cv2.circle(image, (position, 18), 10, rgb, -1)
    return image


def sign(x, *words):
    return dict(kind="sign", bounds=[x, .23, x+.09, .28], words=list(words))


def frame(time, *hits):
    return dict(time=time, objects=list(hits))


class KoreanRoadTest(unittest.TestCase):
    def test_signal_requires_a_localized_bright_lamp_in_its_own_position(self):
        green = (0, 251, 189)
        red = (237, 20, 10)
        for position, rgb, color in ((15, red, "red"), (45, (240, 180, 0), "yellow"), (105, green, "green")):
            self.assertEqual(horizontal_lamp(housing((position, rgb))), (color, "horizontal"))
        self.assertEqual(horizontal_lamp(housing((75, green))), ("unknown", "third_green"))
        self.assertEqual(horizontal_lamp(housing((15, red), (75, green))), ("unknown", "compound"))
        self.assertEqual(horizontal_lamp(housing((15, red), (105, green))), ("unknown", "compound"))
        for image in (housing(), housing((105, red)), housing((15, green)), housing((105, green))[:8],
                      np.full((36, 120, 3), green, np.uint8), housing((105, (0, 58, 37)))):
            self.assertEqual(horizontal_lamp(image)[0], "unknown")

    def test_mixed_alphabet_scores_are_local_to_the_hangul(self):
        alphabet = ["", "하", "이", "패", "스", "H", "i"]
        scores = np.eye(len(alphabet))[[1, 2, 3, 4, 5, 6]]
        scores[4:] *= .45
        self.assertEqual(list(hangul_runs(scores, alphabet)), [("하이패스", 1.)])
        scores[:4] *= .5
        scores[4:] = np.eye(len(alphabet))[[5, 6]]
        self.assertEqual(list(hangul_runs(scores, alphabet)), [("하이패스", .5)])

    def test_recognition_keeps_separate_hangul_runs_and_excludes_uncertain_text(self):
        image = np.zeros((80, 260, 3), np.uint8)
        lines = [("21연신내역 Yeonsinnae", .98), ("은평터널", .92), ("대립시장", .78),
                 ("은평터널", .96), ("1", .99), ("아", .95)]
        with patch("tools.driving_road_text.recognize", return_value=lines):
            self.assertEqual(korean_words(image, (0, 0, 240, 80), None, None, None), ["연신내역", "은평터널"])
            self.assertEqual(korean_words(image, (0, 0, 24, 10), None, None, None), [])

    def test_matching_requires_distinct_frames_in_one_track_and_preserves_evidence(self):
        a = sign(.1, "시장", "시장", "터널")
        b = sign(.62, "시장")
        c = sign(.11, "터널", "사거리")
        d = sign(.12, "사거리", "터널")
        late = sign(.12, "시장")
        link([frame(0, a, b), frame(.34, c), frame(.67, d), frame(2, late)])
        self.assertEqual(a["id"], d["id"])
        self.assertNotEqual(a["id"], b["id"])
        self.assertNotEqual(a["id"], late["id"])
        self.assertEqual(a["text"], [{"word": "터널", "views": 3}])
        self.assertFalse(b["text"] or late["text"])
        self.assertIn({"word": "사거리", "views": 2}, d["text"])

    def test_two_signals_are_one_to_one_and_states_are_not_carried_over(self):
        def light(x, color):
            return dict(kind="signal", bounds=[x, .13, x+.08, .16], state=color)
        a, b = light(.2, "red"), light(.32, "green")
        c, d = light(.315, "unknown"), light(.21, "green")
        link([frame(.1, a, b), frame(.43, c, d)])
        self.assertEqual((a["id"], b["id"]), (d["id"], c["id"]))
        self.assertNotEqual(a["id"], b["id"])
        self.assertEqual(c["state"], "unknown")
        self.assertEqual(d["state"], "green")

    def test_sampling_noninteger_fps_and_local_preview(self):
        source = Mock()
        source.grab.return_value = True
        source.retrieve.return_value = (True, np.zeros((100, 240, 3), np.uint8))
        self.assertEqual([i for i, _ in samples(source, 29.97, 2, 1, 3)], [60, 70, 80])
        source.set.assert_called_once_with(cv2.CAP_PROP_POS_FRAMES, 60)
        net = Mock()
        lane = np.zeros((100, 240), np.uint8)
        lane[50:90, 70:76] = 1
        self.assertFalse(outlines((np.zeros_like(lane), lane)))
        net.infer.side_effect = lambda _: ([dict(kind="sign", bounds=[24, 10, 72, 20], words=["서울"])],
                                          (np.ones_like(lane), lane))
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            output = analyze(source, path, net, 30., 0, 1, 2)
            self.assertEqual(output["preview"], [240, 100])
            self.assertTrue(output["frames"][0]["paint"])
            self.assertEqual(output["frames"][0]["objects"][0]["bounds"], [.1, .1, .3, .2])
            self.assertEqual(output["frames"][1]["objects"][0]["text"][0]["word"], "서울")
            self.assertTrue((path/"15.jpg").is_file())
            key = source_key(path/"15.jpg", 0, 1, 2, {})
            self.assertNotEqual(key, source_key(path/"15.jpg", 1, 1, 2, {}))
            self.assertNotEqual(key, source_key(path/"15.jpg", 0, 1, 2, {"ko": "other"}))
            (path/"15.jpg").write_bytes(b"changed")
            self.assertNotEqual(key, source_key(path/"15.jpg", 0, 1, 2, {}))

    def test_symbol_must_repeat_and_conflicting_numbers_are_not_conflated(self):
        hits = [dict(sign(.04), symbol=s) for s in ("speed:60", "speed:70", "speed:60", "speed:70")]
        link([frame(.3*i, hit) for i, hit in enumerate(hits)])
        self.assertTrue(all("symbol" not in hit or hit["views"] >= 2 for hit in hits))
        self.assertNotEqual(hits[0]["id"], hits[1]["id"])
        hits = [dict(sign(.04), symbol=s) for s in ("uturn", "uturn", "number:60")]
        link([frame(.3*i, hit) for i, hit in enumerate(hits)])
        self.assertEqual(hits[0]["symbol"], "uturn")
        self.assertEqual(hits[1]["agreed"], 2)
        self.assertNotIn("symbol", hits[2])

    def test_fast_overhead_sign_requires_agreement_and_outward_motion(self):
        def plaque(box, tag="speed:60"):
            return dict(kind="sign", bounds=box, symbol=tag)
        a = plaque([.57, .36, .595, .40], "number:60")
        b = plaque([.60, .30, .63, .35])
        c = plaque([.63, .21, .68, .27])
        cross = plaque([.49, .21, .54, .27])
        link([frame(0, a), frame(.333, b), frame(.666, cross, c)])
        self.assertEqual((a["id"], b["id"]), (c["id"], c["id"]))
        self.assertNotEqual(cross["id"], c["id"])
        self.assertEqual(a["symbol"], "number:60")
        self.assertEqual(c["symbol"], "speed:60")
        self.assertEqual(c["agreed"], 2)

    @patch("tools.driving_road_korean.recognize_row")
    def test_numeric_sign_requires_an_annulus_and_two_matching_reads(self, read):
        def numeric(color, line=False):
            rgb = np.full((72, 72, 3), 220, np.uint8)
            cv2.circle(rgb, (36, 36), 31, color, 7)
            cv2.putText(rgb, "50", (16, 45), 0, 1, (8, 8, 8), 3)
            if line:
                cv2.line(rgb, (17, 51), (55, 51), (0, 0, 0), 3)
            return sign_symbol(rgb, (0, 0, 72, 72), None, None)
        read.return_value = ("50", .99)
        red = (150, 9, 10)
        self.assertIsNone(numeric((220, 220, 220)))
        self.assertEqual(numeric(red), "speed:50")
        self.assertEqual(numeric(red, True), "number:50")
        self.assertEqual(numeric((26, 35, 80)), "number:50")
        read.side_effect = [("50", .99), ("60", .99)]
        self.assertIsNone(numeric(red))
        read.side_effect = [("50", .71)]
        self.assertIsNone(numeric(red))

    def test_downward_hook_is_distinct_from_a_straight_arrow(self):
        rgb = np.full((72, 72, 3), 180, np.uint8)
        cv2.circle(rgb, (36, 36), 35, (10, 50, 140), -1)
        straight = rgb.copy()
        white = (230, 245, 255)
        cv2.arrowedLine(straight, (36, 58), (36, 14), white, 7)
        self.assertIsNone(sign_symbol(straight, (0, 0, 72, 72), None, None))
        cv2.ellipse(rgb, (35, 28), (15, 17), 0, 180, 360, white, 7)
        cv2.line(rgb, (50, 28), (50, 60), white, 7)
        cv2.line(rgb, (20, 28), (20, 43), white, 7)
        cv2.fillConvexPoly(rgb, np.array([[9, 39], [33, 39], [21, 59]]), white)
        self.assertEqual(sign_symbol(rgb, (0, 0, 72, 72), None, None), "uturn")
        self.assertIsNone(sign_symbol(rgb[:, ::-1], (0, 0, 72, 72), None, None))

    def test_motion_matches_a_rapidly_expanding_number_but_rejects_unrelated_motion(self):
        def candidate(box):
            return dict(kind="sign", bounds=box, symbol="number:70")
        a = candidate([.619, .266, .645, .308])
        b = candidate([.678, .111, .712, .169])
        link([frame(0, a), frame(1/3, b)])
        self.assertEqual(a["id"], b["id"])
        self.assertEqual(a["symbol"], "number:70")
        self.assertEqual(b["agreed"], 2)
        small = candidate([.619, .266, .645, .308])
        wrong = candidate([.681, .117, .709, .163])
        link([frame(0, small), frame(1/3, wrong)])
        self.assertNotEqual(small["id"], wrong["id"])
        self.assertNotIn("symbol", wrong)
