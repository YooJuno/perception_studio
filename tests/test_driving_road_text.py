import unittest
from unittest.mock import Mock
import numpy as np

from tools.driving_road_text import consensus, decode_ctc, read, regions


class RoadTextTest(unittest.TestCase):
    def test_ctc_repetitions_and_blank(self):
        scores = np.eye(4)[[1, 1, 0, 1, 2, 2, 3, 3, 0]]
        self.assertEqual(decode_ctc(scores, ["", "E", "L", "S"]), ("EELS", 1.))
        self.assertEqual(decode_ctc(np.eye(4)[[0]*3], ["", "E", "L", "S"]), ("", 0.))
        with self.assertRaises(ValueError):
            decode_ctc(scores, ["", "A"])
        scores[1, 0] = np.nan
        with self.assertRaises(ValueError):
            decode_ctc(scores, ["", "E", "L", "S"])

    def test_consensus_requires_repetition_and_vetoes_conflicts(self):
        self.assertIsNone(consensus(["GIVE WAY", "GIVE WAY", "", ""]))
        self.assertIsNone(consensus(["STOP"]*3 + ["SLOW"]*2))
        self.assertEqual(consensus(["NO TURN ON RED"]*3 + ["NO TUAN ON RED", ""]),
                         {"text": "NO TURN ON RED", "agreed": 3, "read": 4})

    def test_multiline_sign_preserves_reading_order_and_omits_uncertain_lines(self):
        pixels = np.zeros((100, 100, 3), np.uint8)
        mask = np.zeros((1, 1, 320, 320), np.float32)
        # The right word is centered slightly higher than the left word.
        mask[0, 0, 51:74, 19:100] = .93
        mask[0, 0, 155:175, 19:104] = .96
        mask[0, 0, 145:168, 138:302] = .98
        det = Mock()
        det.run.return_value = [mask]
        widths = [region.shape[1] for region in regions(pixels, det)]
        self.assertEqual(len(widths), 3)
        self.assertGreater(widths[-1], widths[-2])
        chars = ["", "N", "O", "R", "E", "D"]
        rec = Mock()
        one_hot = np.eye(len(chars))
        rec.run.side_effect = [[one_hot[[1, 2]][None]], [one_hot[[2, 1]][None]], [one_hot[[3, 4, 5]][None]]]
        self.assertEqual(read(pixels, (0, 0, 100, 100), det, rec, chars), "NO ON RED")
        rec.run.side_effect = [[one_hot[[1, 2]][None]], [one_hot[[2, 1]][None]*.65]]
        self.assertIsNone(read(pixels, (0, 0, 100, 100), det, rec, chars))
        det.reset_mock()
        self.assertIsNone(read(pixels, (0, 0, 12, 15), det, rec, chars))
        det.run.assert_not_called()
