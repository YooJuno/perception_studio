from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tools.spatial_retrieval_inference import source_files


class OriginalForkTests(unittest.TestCase):
    def test_wheel_runtime_must_match_original_packages_without_uninstalled_cli_scripts(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            original = root / "original/mmdetection3d/mmdet3d"
            installed = root / "installed"
            for folder in (original, installed):
                (folder / "models").mkdir(parents=True)
                (folder / "__init__.py").write_text("")
                (folder / "models/__init__.py").write_text("")
                (folder / "models/encoder.py").write_text("original model\n")
            (original / "cli_only").mkdir()
            (original / "cli_only/unused_waymo.py").write_text("not packaged\n")
            checked = source_files(root / "original", installed)
            self.assertIn("models/encoder.py", checked)
            self.assertNotIn("cli_only/unused_waymo.py", checked)
            (installed / "models/encoder.py").write_text("different model\n")
            with self.assertRaisesRegex(ValueError, "unchanged author's"):
                source_files(root / "original", installed)


if __name__ == "__main__":
    unittest.main()
