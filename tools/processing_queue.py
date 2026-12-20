"""Atomic queue status and content-addressed processing artifacts."""

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import time
import uuid

if __package__:
    from .nuscenes_download import install_lock
else:
    from nuscenes_download import install_lock


def stable_hash(value):
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value, *, compact=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name("." + path.name + "." + uuid.uuid4().hex)
    try:
        with pending.open("x", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=None if compact else 2,
                      separators=(",", ":") if compact else None)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def outputs(folder):
    # User review revisions are editable; original predictions and labels are verified.
    return {p.relative_to(folder).as_posix(): digest(p) for p in sorted(folder.rglob("*"))
            if p.is_file() and "reviews" not in p.relative_to(folder).parts
            and p.name != "receipt.json" and p.suffix != ".log"}


def cached(root, key):
    try:
        index = read_json(root / "cache" / (key + ".json"))
        folder = (root / index["artifact"]).resolve(strict=True)
        folder.relative_to((root / "artifacts" / key).resolve(strict=True))
        receipt = read_json(folder / "receipt.json")
        if (receipt.get("type") != "SceneProcessingArtifact" or receipt.get("key") != key
                or not receipt.get("files") or outputs(folder) != receipt["files"]):
            return None
        return folder, receipt
    except (OSError, KeyError, ValueError, TypeError):
        return None


@contextmanager
def queue_run(root, request, queue_type):
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with install_lock(root / ".worker.lock"):
        path = root / "queue.json"
        if path.exists():
            previous = read_json(path)
            if previous.get("type") != queue_type or previous.get("schema_version") != 1:
                raise ValueError("The selected queue uses an unsupported format")
            if previous.get("status") in ("checking", "running"):
                previous.update(status="interrupted", finished_at=now())
                for job in previous["jobs"]:
                    if job["status"] == "running":
                        job["status"] = "interrupted"
                write_json(root / "history" / (previous["id"] + "-interrupted.json"), previous)
        state = {"type": queue_type, "schema_version": 1, "id": uuid.uuid4().hex,
                 "request": request, "status": "checking", "jobs": [], "started_at": now()}

        def save():
            state["updated_at"] = now()
            write_json(path, state)

        save()
        try:
            yield state, save
            state["status"] = "complete"
        except BaseException as error:
            cancelled = isinstance(error, (KeyboardInterrupt, SystemExit))
            state["status"] = "cancelled" if cancelled else "failed"
            state["error"] = "Processing stopped; completed stages are saved." if cancelled else str(error)
            for job in state["jobs"]:
                if job["status"] == "running":
                    job.update(status=state["status"], error=state["error"])
            raise
        finally:
            state["finished_at"] = now()
            save()
            write_json(root / "history" / (state["started_at"].replace(":", "-") + "-" + state["id"] + ".json"), state)


def publish(root, key, definition, controller_sha256, execute):
    destination = root / "artifacts" / key / uuid.uuid4().hex
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".pending-", dir=destination.parent) as temporary:
        work = Path(temporary) / "data"
        work.mkdir()
        execute(work)
        files = outputs(work)
        if not files:
            raise ValueError("The processor returned no result files")
        receipt = {"type": "SceneProcessingArtifact", "schema_version": 1,
                   "key": key, "definition": definition, "files": files, "finished_at": now(),
                   "controller_sha256": controller_sha256}
        write_json(work / "receipt.json", receipt)
        work.rename(destination)
    write_json(root / "cache" / (key + ".json"), {"artifact": destination.relative_to(root).as_posix()})
    return destination, receipt


def process_step(root, state, save, job, definition, verify, execute):
    label = job.get("scene", job.get("graph"))
    name = job["name"].lower()
    key = stable_hash(definition)
    job.update(key=key, inputs=definition["inputs"])
    hit = cached(root, key)
    if hit:
        verify(f"{label}: inputs changed while checking saved results")
        folder, receipt = hit
    else:
        job.update(status="running", started_at=now())
        state["status"] = "running"
        save()

        def build(work):
            execute(work)
            verify(f"{label}: inputs changed during {name}; refresh the queue")

        folder, receipt = publish(root, key, definition, state["request"].get("controller_sha256"), build)
    job.update(status="cached" if hit else "complete", output=str(folder), finished_at=now())
    save()
    print(f"{label} · {'Reused' if hit else 'Finished'} {name}", flush=True)
    return folder, receipt


def run_process(command, log, *, message="Running scene processor", progress=None):
    print(message, flush=True)
    with log.open("w", encoding="utf-8") as stream:
        process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT)
        try:
            previous = ""
            while process.poll() is None:
                with log.open("rb") as tail:
                    tail.seek(max(0, log.stat().st_size - 2000))
                    lines = tail.read().decode("utf-8", errors="replace").strip().splitlines()
                last = lines[-1] if lines else ""
                status = progress(last) if progress is not None else last
                if status and status != previous:
                    previous = status
                    print(status, flush=True)
                time.sleep(.2)
            if process.returncode:
                text = log.read_text(encoding="utf-8", errors="replace")[-2500:]
                raise RuntimeError(text or "Scene processing exited without a result")
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
