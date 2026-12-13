import copy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tools.bevformer_inference import audit_infos, audit_training_split
from tools.perception_data import CAMERAS


class BevformerInputTests(unittest.TestCase):
    def test_training_and_validation_must_be_complete_disjoint_scenes(self):
        with TemporaryDirectory() as directory:
            image = Path(directory) / "camera.jpg"
            image.write_bytes(b"camera fixture")
            def scene(name):
                return [{"token": name + str(i), "scene_token": name, "frame_idx": i, "timestamp": i + 1,
                         "prev": name + "0" if i else "", "next": "" if i else name + "1",
                         "can_bus": [0., 0., 0., 1.] + [0.] * 14,
                         "cams": {camera: {"data_path": str(image)} for camera in CAMERAS}} for i in range(2)]
            train, validation = scene("training"), scene("validation")
            train_tokens = {row["token"] for row in train}
            validation_tokens = {row["token"] for row in validation}
            result = audit_training_split(train, validation, train_tokens, validation_tokens)
            self.assertEqual(result["training"]["split"], "mini_train")
            self.assertEqual(result["evaluation"]["split"], "mini_val")
            with self.assertRaisesRegex(ValueError, "complete mini_train"):
                audit_training_split(train[:1], validation, train_tokens, validation_tokens)
            with self.assertRaisesRegex(ValueError, "different nuScenes scenes"):
                audit_training_split(validation, validation, validation_tokens, validation_tokens)
            copied_scene = copy.deepcopy(train)
            for row in copied_scene:
                row["scene_token"] = "validation"
            with self.assertRaisesRegex(ValueError, "different nuScenes scenes"):
                audit_training_split(copied_scene, validation, train_tokens, validation_tokens)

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
