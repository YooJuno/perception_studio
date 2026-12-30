import io
import json
import os
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
import unittest

from tools.nuscenes_download import extract, install


class MiniDownloadTests(unittest.TestCase):
    def archive(self, path, unsafe=False):
        with tarfile.open(path, "w:gz") as archive:
            for name, payload in [("v1.0-mini/scene.json", b'[{"name":"scene-0103"}]'),
                                  ("samples/LIDAR_TOP/scan.bin", b"sample")]:
                entry = tarfile.TarInfo(name)
                entry.size = len(payload)
                archive.addfile(entry, io.BytesIO(payload))
            if unsafe:
                link = tarfile.TarInfo("samples/escape")
                link.type = tarfile.SYMTYPE
                link.linkname = "/tmp"
                archive.addfile(link)

    def test_cached_archive_install_and_reuse(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self.archive(root / "v1.0-mini.tgz")
            result = install(root)
            self.assertEqual(result, install(root))
            receipt = json.loads((result / "download.json").read_text())
            self.assertEqual(receipt["files"], 2)
            self.assertEqual(len(receipt["sha256"]), 64)

    def test_archive_links_and_parent_paths_are_rejected(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self.archive(root / "v1.0-mini.tgz", unsafe=True)
            with self.assertRaisesRegex(ValueError, "Unsafe"):
                install(root)
            self.assertFalse((root / "raw").exists())

    def test_partial_download_resumes_with_server_validator(self):
        from unittest.mock import patch
        from tools.nuscenes_download import download

        class Response(io.BytesIO):
            status = 206
            headers = {"Content-Range": "bytes 3-5/6", "ETag": '"release-1"'}
        with TemporaryDirectory() as directory:
            partial = Path(directory) / "archive.part"
            partial.write_bytes(b"abc")
            partial.with_suffix(".part.json").write_text(json.dumps({
                "url": "https://dataset.example/mini", "validator": '"release-1"', "bytes": 6}))
            progress = Path(directory) / "progress.json"
            with patch.dict(os.environ, MOBIUS_RECORDING_PROGRESS=str(progress)), \
                    patch("tools.nuscenes_download.urlopen", return_value=Response(b"def")) as request:
                self.assertEqual(download(partial, "https://dataset.example/mini"), 6)
            snapshot = json.loads(progress.read_text(encoding="utf-8"))
            self.assertEqual((snapshot["done"], snapshot["total"]), (6, 6))
            self.assertEqual(request.call_args.args[0].get_header("Range"), "bytes=3-")
            self.assertEqual(request.call_args.args[0].get_header("If-range"), '"release-1"')
            self.assertEqual(partial.read_bytes(), b"abcdef")
