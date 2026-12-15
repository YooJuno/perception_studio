"""Studio's NAVSIM orchestration without network, GPU or external pickle execution."""
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools import navsim_workflow as flow


class NavsimWorkflowTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(TemporaryDirectory()))
        self.mini = self.root / "mini"
        self.log = self.mini / "navsim_logs/mini/drive.pkl"
        self.log.parent.mkdir(parents=True)
        self.log.write_bytes(b"example")
        self.record = {"type": "NavsimMiniTrainingInputs", "dataset_revision": flow.data.DATA_REVISION,
                       "artifacts": {"navsim_logs/mini/drive.pkl": flow.sha256(self.log)}}
        flow.publish(self.mini / "provenance.json", self.record)
        self.args = SimpleNamespace(cache=self.root, run_id=1, model="state", threads=2, steps=8, batch=4,
                                    epochs=1, environment=None, device="cpu")
        self.python = flow.runtime.interpreter(self.root / "runtime")
        self.python.parent.mkdir(parents=True)
        self.python.touch()
        self.maps = self.root / "maps"
        self.checkpoint = self.root / "initial.ckpt"
        self.calls = []
        stack.enter_context(patch.object(flow, "check_source"))
        stack.enter_context(patch.object(flow, "require_space"))
        stack.enter_context(patch.object(flow, "status"))

    def test_extra_and_changed_logs_rejected_before_loading(self):
        flow.check_logs(self.mini, self.record["type"])
        other = self.log.with_name("extra.pkl")
        other.touch()
        with self.assertRaisesRegex(ValueError, "logs? files"):
            flow.inputs(self.root, False, self.python)
        other.unlink()
        self.log.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "logs? files"):
            flow.inputs(self.root, False, self.python)

    def test_reject_incomplete_shared_map(self):
        flow.publish(self.mini / "provenance.json", dict(self.record, shared_maps=str(self.maps)))
        with self.assertRaisesRegex(ValueError, "shared nuPlan maps"):
            flow.inputs(self.root, False, self.python)

    def test_reuse_managed_environment_and_require_explicit_cuda_interpreter(self):
        args = self.args
        args.device = "cuda"
        with self.assertRaisesRegex(ValueError, "CUDA-enabled"):
            flow.prepare(args)
        args.device = "cpu"
        with patch.object(flow.runtime, "probe", return_value={}), patch.object(flow.runtime, "check_nuplan"), \
             patch.object(flow.runtime, "install", return_value=self.python) as install, \
             patch.object(flow, "inputs", return_value=(self.mini, self.maps, None)):
            flow.prepare(args)
            flow.prepare(args)
            install.assert_called_once_with(self.root)

    def simulate(self, *cmd):
        self.calls.append(cmd)
        out = cmd[cmd.index("--output") + 1]
        out.mkdir()
        train = out.parent / "training"
        if out == train:
            checkpoint = train / "trained.ckpt"
            checkpoint.write_bytes(b"weights")
            info = {"type": "NavsimOriginalTraining", "source": {"revision": flow.REVISION},
                    "dataset": {"logs": str(self.log.parent), "maps": str(self.maps)},
                    "agent": "LatentTransFuser" if self.args.model == "camera" else "EgoStatusMLPAgent",
                    "training": {"validation_samples": 3}, "artifacts": {"trained.ckpt": flow.sha256(checkpoint)}}
        elif out.name == "verification":
            self.assertIn("--verify-run", cmd)
            info = {"type": "NavsimCheckpointVerification", "validation_samples": 3,
                    "checkpoint_sha256": flow.sha256(train / "trained.ckpt"), "max_absolute_difference": 0,
                    "training_run_sha256": flow.sha256(train / "provenance.json"), "artifacts": {}}
        else:
            self.assertEqual(cmd[2].name, "navsim_training_review.py")
            target = out / "comparison.json"
            flow.publish(target, {})
            info = {"validation_run_sha256": flow.sha256(train / "provenance.json"),
                    "artifacts": {"comparison.json": flow.sha256(target)}}
        flow.publish(out / "provenance.json", info)

    def configure(self, model):
        self.args.model = model
        flow.publish(self.root / (model + ".json"), {"model": model, "managed": False, "revision": flow.REVISION,
                     "device": "cuda" if model == "camera" else "cpu", "python": str(self.python),
                     "input_sha256": flow.sha256(self.mini / "provenance.json")})
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.object(flow, "inputs", return_value=(self.mini, self.maps, self.checkpoint)))
        return self.root / "runs" / model / "run-1"

    def test_camera_uses_published_initial_weights_only_during_training(self):
        run = self.configure("camera")
        with patch.object(flow.runtime, "command", side_effect=self.simulate):
            flow.run(self.args)
        train, verify, _ = self.calls
        self.assertEqual(train[train.index("--checkpoint") + 1], self.checkpoint)
        self.assertEqual(train[train.index("--max-steps") + 1], 8)
        self.assertIn("latent-transfuser", train)
        self.assertIn("cuda", verify)
        self.assertNotIn("--checkpoint", verify)
        self.assertTrue((run / "completed.json").exists())

    def test_resume_verification_without_retraining_and_detect_checkpoint_changes(self):
        run = self.configure("state")

        def fail(*cmd):
            if "--verify-run" in cmd:
                raise RuntimeError("interrupted")
            self.simulate(*cmd)

        with patch.object(flow.runtime, "command", side_effect=fail), self.assertRaisesRegex(RuntimeError, "interrupted"):
            flow.run(self.args)
        self.assertFalse((run / "completed.json").exists())
        self.assertIn("ego-status-mlp", self.calls[0])
        self.assertNotIn("--checkpoint", self.calls[0])
        with patch.object(flow.runtime, "command", side_effect=self.simulate):
            flow.run(self.args)
            self.assertEqual(len(self.calls), 3)
            self.assertTrue((run / "completed.json").is_file())
            (run / "training/trained.ckpt").write_bytes(b"modified")
            with self.assertRaisesRegex(ValueError, "checkpoint verification"):
                flow.run(self.args)


if __name__ == "__main__":
    unittest.main()
