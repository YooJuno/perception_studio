"""Run isolated model environments with bounded time and cooperative cancellation."""

import subprocess
import time

from study_progress import checkpoint


def run_isolated(command, log_path, timeout):
    started = time.monotonic()
    with log_path.open("w") as log, subprocess.Popen([str(value) for value in command], stdout=log, stderr=log) as process:
        try:
            while process.poll() is None:
                checkpoint()
                if time.monotonic() - started > timeout:
                    raise TimeoutError("Model study reached its time limit; reduce the selected work")
                time.sleep(.1)
        finally:
            if process.poll() is None:
                process.kill(); process.wait()
    return process.returncode
