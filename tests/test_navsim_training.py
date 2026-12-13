import unittest
import io
import json
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import zipfile

import numpy as np

from tools.navsim_training import split_logs, trajectory_errors, verify
from tools.navsim_training_data import extract_tar, extract_zip
from tools.navsim_training_review import choose_cases


class NavsimTrainingTests(unittest.TestCase):
    def test_checkpoint_verification_rejects_changed_saved_artifacts_before_execution(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = {key: {} for key in ("train_logs", "val_logs", "log_sha256", "map_sha256")}
            source = {"revision": "pinned-original"}
            record = {"type": "NavsimOriginalTraining", "schema_version": 1, "source": source,
                      "dataset": dataset, "artifacts": {"trained.ckpt": "wrong-checksum"}}
            (root / "provenance.json").write_text(json.dumps(record))
            (root / "trained.ckpt").write_bytes(b"changed checkpoint")
            with patch("tools.navsim_training.source_inputs", return_value={"source": source, "dataset": dataset}):
                with self.assertRaisesRegex(ValueError, "artifact changed"):
                    verify(SimpleNamespace(verify_run=root), root / "output")

    def test_review_selection_includes_regressions_and_largest_remaining_errors(self):
        rows = []
        for token, baseline, model in (("regression", 2, 5), ("worst-model", 9, 8),
                                        ("largest-regression", 1, 7), ("good", 2, .5)):
            target = np.zeros((8, 3))
            old, new = target.copy(), target.copy()
            old[:, 0], new[:, 0] = baseline, model
            rows.append({"token": token, "recorded_xyh": target.tolist(),
                         "constant_velocity_xyh": old.tolist(), "predicted_xyh": new.tolist()})
        self.assertEqual([row["token"] for row in choose_cases(rows, 3)],
                         ["largest-regression", "worst-model", "regression"])

    def test_download_archives_extract_real_files_and_reject_paths_or_links(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "output"
            output.mkdir()
            archive = root / "metadata.tgz"
            for name, link in (("logs/log.pkl", False), ("../outside", False), ("logs/link", True)):
                with tarfile.open(archive, "w:gz") as target:
                    item = tarfile.TarInfo(name)
                    if link:
                        item.type, item.linkname = tarfile.SYMTYPE, "/outside"
                        target.addfile(item)
                    else:
                        item.size = 7
                        target.addfile(item, io.BytesIO(b"fixture"))
                if name == "logs/log.pkl":
                    extract_tar(archive, output)
                    self.assertEqual((output / name).read_bytes(), b"fixture")
                else:
                    with self.assertRaises(ValueError):
                        extract_tar(archive, output)
            archive = root / "maps.zip"
            with zipfile.ZipFile(archive, "w") as target:
                target.writestr("maps/map.gpkg", b"fixture")
            extract_zip(archive, output)
            self.assertEqual((output / "maps/map.gpkg").read_bytes(), b"fixture")
            with zipfile.ZipFile(archive, "w") as target:
                item = zipfile.ZipInfo("maps/link")
                item.external_attr = 0o120777 << 16
                target.writestr(item, b"/outside")
            with self.assertRaises(ValueError):
                extract_zip(archive, output)

    def test_log_subsets_keep_whole_recordings_out_of_training(self):
        official = {"train_logs": ["drive-one_veh-1_000_100", "drive-one_veh-1_200_300"],
                    "val_logs": ["drive-two_veh-2_000_100"]}
        result = split_logs(["drive-one_veh-1_000_100", "drive-two_veh-2_000_100", "held-out-test"], official)
        self.assertEqual(result, {"train_logs": ["drive-one_veh-1_000_100"],
                                  "val_logs": ["drive-two_veh-2_000_100"], "excluded_logs": ["held-out-test"]})
        with self.assertRaisesRegex(ValueError, "both original"):
            split_logs(["drive-one_veh-1_000_100"], official)
        official["val_logs"] = ["drive-one_veh-1_400_500"]
        with self.assertRaisesRegex(ValueError, "different complete"):
            split_logs(official["train_logs"] + official["val_logs"], official)

    def test_trajectory_metrics_use_positions_and_wrap_heading(self):
        target = np.zeros((2, 8, 3))
        prediction = np.zeros_like(target)
        prediction[:, :, :2] = [3, 4]
        prediction[:, :, 2] = 2 * np.pi + .1
        result = trajectory_errors(prediction, target)
        self.assertEqual((result["samples"], result["ade_m"], result["fde_m"]), (2, 5, 5))
        self.assertAlmostEqual(result["mean_heading_error_rad"], .1)
        for bad in (np.zeros((2, 7, 3)), np.full_like(target, np.nan), np.zeros((0, 8, 3))):
            with self.assertRaises(ValueError):
                trajectory_errors(bad, target)


if __name__ == "__main__":
    unittest.main()
