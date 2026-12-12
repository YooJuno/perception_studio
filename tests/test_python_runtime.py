"""Guard isolated pip targets on minimal Python distributions."""

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.industrial.python.runtime_environment import prepare_runtime


class IsolatedRuntimeTests(unittest.TestCase):
    def test_owner_pipe_closed_before_worker_start_still_cancels_cooperatively(self):
        helper = Path(__file__).resolve().parents[1] / "tools/industrial/python"
        code = '''import sys,time
from pathlib import Path
sys.path.insert(0,sys.argv[1])
from study_progress import configure,checkpoint,watch_owner
output=Path(sys.argv[2])
time.sleep(.15)
watch_owner(output);configure(output)
try:
 while True: checkpoint();time.sleep(.02)
except InterruptedError:
 (output/'cleanup-done').write_text('yes')
'''
        with tempfile.TemporaryDirectory() as temporary:
            with subprocess.Popen([sys.executable,"-I","-c",code,helper,temporary],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE) as worker:
                worker.stdin.close();worker.stdin=None
                _,error=worker.communicate(timeout=6)
                self.assertEqual(worker.returncode,0,error.decode())
            self.assertTrue((Path(temporary)/"cancel.request").is_file())
            self.assertTrue((Path(temporary)/"cleanup-done").is_file())

    def test_disconnected_noncooperative_worker_has_a_bounded_lifetime(self):
        helper = Path(__file__).resolve().parents[1] / "tools/industrial/python"
        code = "import sys,time;sys.path.insert(0,sys.argv[1]);from study_progress import watch_owner;watch_owner(sys.argv[2]);time.sleep(30)"
        with tempfile.TemporaryDirectory() as temporary:
            with subprocess.Popen([sys.executable,"-I","-c",code,helper,temporary],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE) as worker:
                worker.stdin.close();worker.stdin=None
                worker.communicate(timeout=6)
                self.assertEqual(worker.returncode,1)
            self.assertTrue((Path(temporary)/"cancel.request").is_file())

    def test_normal_environment_installs_with_its_own_interpreter(self):
        with tempfile.TemporaryDirectory() as directory:
            commands = []
            installer = prepare_runtime(Path(directory), lambda command: commands.append(command) or 0)
            self.assertEqual(len(commands), 1)
            self.assertTrue(Path(installer[0]).is_relative_to(directory))
            self.assertEqual(installer[-2:], ["-m", "pip"])

    def test_missing_ensurepip_keeps_installation_target_isolated(self):
        with tempfile.TemporaryDirectory() as directory:
            commands, codes = [], iter([1, 0, 0])
            def run(command):
                commands.append(command)
                return next(codes)
            installer = prepare_runtime(Path(directory), run)
            self.assertEqual(installer[0], sys.executable)
            self.assertEqual(installer[-2], "--python")
            self.assertTrue(Path(installer[-1]).is_relative_to(directory))
            self.assertIn("--without-pip", commands[-1])

    def test_missing_parent_pip_is_reported_before_installation(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(RuntimeError, "calling Python needs pip"):
                prepare_runtime(Path(directory), lambda _: 1)


if __name__ == "__main__":
    unittest.main()
