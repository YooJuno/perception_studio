"""Latest transfer snapshot for a single Scene import, including its worker processes."""

import json
import os
from pathlib import Path
import time


_last_update = None


def report_progress(stage, done=0, total=0, unit="bytes", *, received=0):
    """Keep UI reporting optional. Never count an import budget as a download size."""
    global _last_update
    target = os.environ.get("MOBIUS_RECORDING_PROGRESS")
    if not target:
        return
    now = time.monotonic()
    if _last_update:
        previous, label, timestamp = _last_update
        if (target, stage) == (previous, label) and now - timestamp < .15 and not (total and done == total):
            return
    path = Path(target)
    pending = path.with_suffix(f".{os.getpid()}.tmp")
    snapshot = dict(stage=stage, done=int(done), total=int(total), unit=unit, received=int(received))
    try:
        pending.write_text(json.dumps(snapshot), encoding="utf-8")
        pending.replace(path)
        _last_update = target, stage, now
    except OSError:
        # A busy status file must never interrupt a valid transfer.
        pass


def report_transfer(event):
    """Camera and KITTI samplers expose byte counts, sometimes also a file count."""
    received = event["bytes_done"]
    if event.get("phase") == "validating":
        report_progress("Checking files", received=received)
    elif event.get("files_total"):
        report_progress("Downloading", event.get("files_done", 0), event["files_total"], "files",
                        received=received)
    else:
        report_progress("Downloading", received)
