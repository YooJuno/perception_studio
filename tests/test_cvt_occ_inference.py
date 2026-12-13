from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tools.cvt_occ_inference import check_cursor, sha256


class OccupancyResumeTests(unittest.TestCase):
    def test_resume_requires_unchanged_predictions_in_complete_scene_order(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "predictions").mkdir()
            rows = []
            for token in ("first-frame", "second-frame"):
                path = root / "predictions" / (token + ".npy")
                path.write_bytes(token.encode())
                rows.append({"sample_token": token, "prediction_sha256": sha256(path)})
            expected = ["first-frame", "second-frame", "third-frame"]
            check_cursor(rows, expected, root)
            with self.assertRaisesRegex(ValueError, "same original complete scenes"):
                check_cursor(list(reversed(rows)), expected, root)
            with self.assertRaisesRegex(ValueError, "same original complete scenes"):
                check_cursor(rows[1:], expected, root)
            (root / "predictions/first-frame.npy").write_bytes(b"changed prediction")
            with self.assertRaisesRegex(ValueError, "prediction changed"):
                check_cursor(rows, expected, root)


if __name__ == "__main__":
    unittest.main()
