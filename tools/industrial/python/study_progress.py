"""Atomic dataset-study progress and cooperative cancellation."""

import json
import os
from pathlib import Path
import struct
import sys
import threading
import time

_output = None
_checked = 0.


def watch_owner(output):
    """Cancel an owned file-job when its otherwise unused stdin pipe closes."""
    output = Path(output)

    def monitor():
        try:
            # A raw read does not hold a Python stream lock at interpreter shutdown.
            while os.read(0, 4096):
                pass
        except OSError:
            pass
        try:
            output.mkdir(parents=True, exist_ok=True)
            (output / "cancel.request").write_text("Owner disconnected\n")
        except OSError: pass
        # Give the ordinary cancellation path time to clean staging directories
        # and nested workers, then bound calls that do not reach checkpoints.
        time.sleep(2.)
        os._exit(1)
    threading.Thread(target=monitor, daemon=True).start()


def write_worker_reply(payload):
    encoded = json.dumps(payload, allow_nan=False).encode()
    try:
        sys.stdout.buffer.write(struct.pack("<I", len(encoded)) + encoded)
        sys.stdout.buffer.flush()
    except BrokenPipeError:
        # The owner has already disconnected and the job has finished its cleanup.
        # Exit without another attempt to flush the closed pipe at shutdown.
        os._exit(1)


def configure(output):
    global _output, _checked
    _output, _checked = Path(output) if output is not None else None, 0.


def checkpoint(message=None, fraction=None):
    global _checked
    if _output is None:
        return
    now = time.monotonic()
    if message is None and now - _checked < .1:
        return
    _checked = now
    if (_output / "cancel.request").exists():
        raise InterruptedError("Dataset study cancelled")
    if message is not None:
        pending = _output / "progress.pending"
        pending.write_text(json.dumps({"message": message, "fraction": fraction}) + "\n")
        pending.replace(_output / "progress.json")
