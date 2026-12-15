import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from tools.surround_metrics import review_links
from tools.surround_relink import associate_scene, relink, signature


def sample(i, ident, kind="car", scene="a", x=0):
    track = dict(id=ident, kind=kind, xy=[x, 0], views=[dict(camera=0, box=[0, 0, 30, 40])])
    return dict(
        scene=scene,
        timestamp_ns=i * 500_000_000,
        cameras=[dict(image="patch.png")],
        depth_kf=[track],
        ego=[0, 0],
    )


def associate(rows, describe=lambda _: np.array([1.0, 0.0])):
    return associate_scene(rows, list(range(len(rows))), describe)


class LinkTests(unittest.TestCase):
    def test_chain_preserves_source_ids_and_never_crosses_scenes(self):
        rows = [sample(i, i // 4 + 1, x=i * 1.5) for i in range(12)]
        rows += [sample(i, 4, scene="b", x=i * 1.5) for i in (12, 13)]
        with tempfile.TemporaryDirectory() as tmp:
            cv2.imwrite(str(Path(tmp) / "patch.png"), np.full((40, 30, 3), 100, np.uint8))
            relink(rows, Path(tmp))
        linked = [r["depth_link"][0] for r in rows]
        self.assertEqual([t["id"] for t in linked], [1] * 12 + [4] * 2)
        self.assertEqual([t["source_id"] for t in linked], [1] * 4 + [2] * 4 + [3] * 4 + [4, 4])
        for track, row in zip(linked, rows):
            self.assertEqual(row["depth_kf"][0]["id"], track["source_id"])
            self.assertEqual(track["xy"], row["depth_kf"][0]["xy"])

    def test_gate_and_timestamp_checks(self):
        first = [sample(0, 1), sample(1, 1)]
        for start, kind, x in [(8, "car", 0), (2, "person", 0), (2, "car", 10)]:
            self.assertFalse(associate(first + [sample(i, 2, kind, x=x) for i in (start, start + 1)]))
        with self.assertRaises(ValueError):
            associate(first + [sample(1, 2)])
        self.assertFalse(associate(first + [sample(2, 2)]))

    def test_appearance_ambiguity_and_coasting(self):
        rows = [sample(i, i // 2 + 1) for i in range(4)]
        self.assertEqual(associate(rows), {2: 1})
        self.assertFalse(associate(rows, lambda s: np.eye(2)[s[0] // 2]))
        self.assertFalse(associate(rows, lambda _: None))
        self.assertIsNone(signature(np.zeros((30, 30, 3), np.uint8), [0, 0, 3, 3]))
        for i in (2, 3):
            rows[i]["depth_kf"].append(sample(i, 3)["depth_kf"][0])
        self.assertFalse(associate(rows))
        for i in (2, 3):
            rows[i]["depth_kf"].pop()
        rows[2]["depth_kf"].append(dict(id=1, views=[]))
        self.assertFalse(associate(rows))

    def test_review_unscored_and_conflicts_first(self):
        rows = [sample(i, i + 1) for i in range(5)]
        for i, row in enumerate(rows):
            row["depth_link"] = [dict(row["depth_kf"][0], id=1, source_id=i + 1)]
        rows[-1]["depth_link"][0]["xy"] = [16, 0]
        scores = review_links(rows, 15, {(0, 1): "a", (1, 2): "a", (2, 3): "b"})
        self.assertEqual([e["same"] for e in scores["events"]], [False, True, None])
        self.assertEqual([scores[k] for k in ("consistent", "conflict", "unscored")], [1, 1, 1])
