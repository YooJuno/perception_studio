"""Create isolated model interpreters even on Python builds without ensurepip."""

import os
from pathlib import Path
import sys


def watch_parent():
    """Stop a nested POSIX model worker if its owning process disappears."""
    if os.name != "posix": return
    import threading
    import time
    parent = os.getppid()
    def monitor():
        while os.getppid() == parent: time.sleep(.25)
        os._exit(1)
    threading.Thread(target=monitor, daemon=True).start()


def prepare_runtime(directory, run):
    """Return pip arguments for the isolated target; run returns a process exit code."""
    directory = Path(directory)
    executable = directory / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if run([sys.executable, "-m", "venv", directory]) == 0:
        return [executable, "-I", "-m", "pip"]
    if run([sys.executable, "-I", "-m", "pip", "--version"]) != 0:
        raise RuntimeError("The calling Python needs pip to prepare an isolated runtime without ensurepip")
    if run([sys.executable, "-m", "venv", "--without-pip", directory]) != 0:
        raise RuntimeError("Could not create the isolated Python interpreter")
    return [sys.executable, "-I", "-m", "pip", "--python", executable]
