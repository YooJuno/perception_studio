from io import BytesIO
from pathlib import Path, PurePosixPath
import tarfile
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image

from tools.navsim_cameras import CameraArchiveStream, camera_archives, extract_cameras


class NavsimCameraTests(unittest.TestCase):
    def test_interrupted_range_retries_the_same_offset(self):
        ranges = []

        def response(request, **unused):
            span = request.get_header("Range")
            ranges.append(span)
            first, end = map(int, span.split("=")[1].split("-"))
            data = b"abcdefgh"[first:end + 1]
            result = BytesIO(data[:-1] if len(ranges) == 2 else data)
            result.status = 206
            result.headers = {"Content-Range": f"bytes {first}-{end}/8", "ETag": "fixture"}
            return result

        with patch("tools.navsim_cameras.sleep"), CameraArchiveStream("https://example.com/camera.tgz", response) as stream:
            self.assertEqual(stream.read(4), b"abcd")
            self.assertEqual(stream.read(4), b"efgh")
            self.assertEqual(stream.read(4), b"")
        self.assertEqual(ranges, ["bytes=0-3", "bytes=4-7", "bytes=4-7"])

    def test_camera_archive_plan_groups_only_the_requested_logs(self):
        first = PurePosixPath("log-a/CAM_F0/one.jpg")
        second = PurePosixPath("log-b/CAM_R0/two.jpg")
        index = {"openscene_sensor_test_2": ["log-a", "other"], "openscene_sensor_test_9": ["log-b"]}
        self.assertEqual(dict(camera_archives({first, second}, index)), {2: {first}, 9: {second}})
        with self.assertRaisesRegex(ValueError, "No camera archive"):
            camera_archives({PurePosixPath("missing/CAM_L0/three.jpg")}, index)

    def test_streaming_keeps_only_exact_requested_jpegs(self):
        image = BytesIO()
        Image.new("RGB", (4, 3), "navy").save(image, format="JPEG")
        archive = BytesIO()
        prefix = "openscene-v1.1/sensor_blobs/"
        requested = PurePosixPath("log-a/CAM_F0/required.jpg")
        unrelated = PurePosixPath("log-b/CAM_F0/required.jpg")
        with tarfile.open(fileobj=archive, mode="w:gz") as tar:
            for path, content in ((unrelated, b"skip"), (requested, image.getvalue())):
                member = tarfile.TarInfo(prefix + str(path))
                member.size = len(content)
                tar.addfile(member, BytesIO(content))
        archive.seek(0)
        with TemporaryDirectory() as temp:
            destination = Path(temp)
            self.assertEqual(extract_cameras(archive, destination, {requested}), set())
            self.assertEqual((destination / requested).read_bytes(), image.getvalue())
            self.assertFalse((destination / unrelated).exists())
