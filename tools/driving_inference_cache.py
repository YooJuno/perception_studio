"""Immutable per-sensor inference results, independent of the fusion calibration."""

from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile


def source_revision(path):
    status = path.stat()
    return [str(path.resolve()), status.st_size, status.st_mtime_ns, status.st_ctime_ns]


class InferenceCache:
    def __init__(self, root: Path | None):
        self.root = root

    def get(self, stage, path, configuration, infer):
        if self.root is None:
            return infer(), False
        revision = source_revision(path)
        key = sha256(json.dumps([stage, revision, configuration], sort_keys=True, allow_nan=False,
                                separators=(",", ":")).encode("utf-8")).hexdigest()
        folder = self.root / "v1" / stage / key[:2]
        destination = folder / f"{key}.json"
        if destination.is_file():
            try:
                if destination.stat().st_size <= 4 * 1024 * 1024:
                    item = json.loads(destination.read_text(encoding="utf-8"))
                    if item.get("schema_version") == 1 and item.get("key") == key:
                        return item["result"], True
            except (OSError, ValueError, KeyError, AttributeError):
                pass
        result = infer()
        if source_revision(path) != revision:
            raise ValueError(f"The sensor file changed during inference: {path.name}")
        folder.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(mode="w", encoding="utf-8", suffix=".pending", dir=folder, delete=False) as stream:
            pending = Path(stream.name)
            try:
                json.dump(dict(schema_version=1, key=key, result=result), stream, allow_nan=False, separators=(",", ":"))
                stream.close()
                pending.replace(destination)
            finally:
                pending.unlink(missing_ok=True)
        return result, False
