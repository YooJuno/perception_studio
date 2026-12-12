"""Stream bounded, SHA256-pinned model files from non-Range artifact servers."""

import hashlib
import ssl
from urllib.request import Request, urlopen

from mask_model_assets import matches


def download_verified(output, budget, assets, sizes, *, opener=urlopen):
    import certifi
    context = ssl.create_default_context(cafile=certifi.where())
    for name, (url, expected_digest) in assets.items():
        destination = output / name
        budget.checkpoint()
        if matches(destination, expected_digest):
            continue
        size = sizes[name]
        if not url.startswith("https://") or not isinstance(size, int) or size <= 0:
            raise ValueError("Expected a pinned HTTPS artifact with a known byte size")
        budget.check(size)
        received, digest = 0, hashlib.sha256()
        partial = destination.with_suffix(destination.suffix + ".part")
        try:
            request = Request(url, headers={"Accept-Encoding": "identity", "User-Agent": "PerceptionStudio/1"})
            with opener(request, context=context, timeout=30) as response, partial.open("wb") as file:
                length = response.headers.get("Content-Length")
                if response.status != 200 or (length and int(length) != size) or response.headers.get("Content-Encoding", "identity") != "identity":
                    raise ValueError(f"Unexpected response for {name}")
                while received < size:
                    budget.checkpoint()
                    chunk = response.read(min(1_048_576, size - received))
                    if not chunk: break
                    received += len(chunk); file.write(chunk); digest.update(chunk)
                    budget.emit(phase="downloading", current_file=name, pending_received=received,
                                message=f"Downloading {name}")
            if received != size or digest.hexdigest() != expected_digest:
                raise ValueError(f"{name} does not match the pinned artifact")
            budget.checkpoint()
            partial.replace(destination)
        finally:
            if received:
                budget.record(url, 0, size, received, {"kind": "model_artifact", "file": name})
            partial.unlink(missing_ok=True)
