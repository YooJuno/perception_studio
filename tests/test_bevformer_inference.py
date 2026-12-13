import copy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tools.bevformer_inference import audit_infos
from tools.perception_data import CAMERAS


class BevformerInputTests(unittest.TestCase):
    def test_temporal_input_requires_complete_scenes_cameras_and_recorded_motion(self):
        with TemporaryDirectory() as directory:
            image = Path(directory) / "camera.jpg"
            image.write_bytes(b"camera fixture")
            infos = []
            for scene in ("first", "second"):
                for index in range(2):
                    infos.append({"token": scene + str(index), "scene_token": scene, "frame_idx": index,
                                  "timestamp": len(infos) + 1,
                                  "prev": scene + "0" if index else "",
                                  "next": "" if index else scene + "1",
                                  "can_bus": [0., 0., 0., 1.] + [0.] * 14,
                                  "cams": {camera: {"data_path": str(image)} for camera in CAMERAS}})
            expected = {info["token"] for info in infos}
            report = audit_infos(infos, expected)
            self.assertEqual((report["samples"], report["scenes"], report["camera_images"], report["can_bus_frames"]),
                             (4, 2, 24, 4))
            # The converter's table order can differ from temporal order.
            self.assertEqual(audit_infos(list(reversed(infos)), expected), report)
            with self.assertRaisesRegex(ValueError, "repeated"):
                audit_infos(infos + [infos[0]], expected)
            with self.assertRaisesRegex(ValueError, "missing"):
                audit_infos(infos[:-1], expected)
            with self.assertRaisesRegex(ValueError, "final frame"):
                audit_infos(infos[:-1], expected - {"second1"})
            bad = copy.deepcopy(infos)
            bad[2]["frame_idx"] = 2
            with self.assertRaisesRegex(ValueError, "restart"):
                audit_infos(bad, expected)
            bad = copy.deepcopy(infos)
            bad[1]["prev"] = "outside"
            with self.assertRaisesRegex(ValueError, "preceding"):
                audit_infos(bad, expected)
            bad = copy.deepcopy(infos)
            bad[1]["timestamp"] = bad[0]["timestamp"]
            with self.assertRaisesRegex(ValueError, "timestamps"):
                audit_infos(bad, expected)
            bad = copy.deepcopy(infos)
            del bad[0]["cams"][CAMERAS[0]]
            with self.assertRaisesRegex(ValueError, "six"):
                audit_infos(bad, expected)
            for motion in ([0.] * 18, [0.] * 17, [float("nan")] * 18):
                bad = copy.deepcopy(infos)
                bad[0]["can_bus"] = motion
                with self.assertRaisesRegex(ValueError, "CAN bus"):
                    audit_infos(bad, expected)
            image.unlink()
            with self.assertRaisesRegex(FileNotFoundError, "camera image"):
                audit_infos(infos, expected)


if __name__ == "__main__":
    unittest.main()
