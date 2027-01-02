"""Verified, on-demand upstream DMPR-PS and Tongji PS2.0 test assets."""

from contextlib import contextmanager
import hashlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen
from zipfile import ZipFile

if __package__:
    from .processing_queue import digest as checksum_file
    from .nuscenes_download import tls_context
else:
    from processing_queue import digest as checksum_file
    from nuscenes_download import tls_context

REVISION = "72dc056abe0a953049cc62aca0cc6b85f12b03f0"
DRIVE = "https://drive.usercontent.google.com/download?id={}&export=download&confirm=t"
PS = DRIVE.format("1i1pSnkIRyTgt6kmWr_sN6jrasX2HngWc")
TOTAL = 2403675670
VPS_REVISION = "17051d2807ceb84ab4268b6a5c1d3f78b85a291e"
ARTIFACTS = {
    "vps-src.zip": (
        f"https://codeload.github.com/weili1457355863/VPS-Net/zip/{VPS_REVISION}",
        None,
        5862485,
        "7728c146b20e79939c27f260a9aa644543da92b6b6d4fa3dc02dd559c7ee9013",
    ),
    "vps-weights.zip": (
        DRIVE.format("1mkrQ5ehgZY5iOM3HnXR5hPBw1kjXXo6a"),
        None,
        237480188,
        "f8e374b06fd6629abb7cb5d403074e8edbed40d542c76eba3ea9583cabe89869",
    ),
    "vps-labels.zip": (
        DRIVE.format("1IQxiXrfdIxfpHaTWyXGHQCvZUSRMTGSK"),
        None,
        5969762,
        "440a8539cc29a9145b1551947f94dd3264d7f0ed975729f4d4c14ec6cf967c74",
    ),
    "upstream.zip": (
        f"https://codeload.github.com/Teoge/DMPR-PS/zip/{REVISION}",
        None,
        470784,
        "45dd08aff6b3f4149d57baf809384c1c4d3a383c3dda16d996697d9adc532819",
    ),
    "dmpr-ps.pth": (
        DRIVE.format("1OuyF8bGttA11-CKJ4Mj3dYAl5q4NL5IT"),
        None,
        121327443,
        "089d8c01b687838c75c96eafcc831d941ea2cbfb10520d9bdab35e5a27e8e125",
    ),
    "ps-test.bin": (PS, 0, 357455297, "8c5302c9f09f1cc1f323dac6657b0a1cecb8649f3c6ed9742479975625b41471"),
    "ps-tail": (
        PS,
        TOTAL - 4000000,
        4000000,
        "94c70bc13c466e64b8dda8150cf8eb03f6d4d63e22c9bc6b5534137fbbb3fbcc",
    ),
}


def acquire(root, name, artifacts=ARTIFACTS, total=TOTAL, *, progress=None):
    url, offset, size, digest = artifacts[name]
    target = root / name
    if target.is_file() and target.stat().st_size == size:
        if checksum_file(target) == digest:
            if progress is not None:
                progress(size)
            return target
    headers = {"Accept-Encoding": "identity"}
    if offset is not None:
        headers["Range"] = f"bytes={offset}-{offset+size-1}"
    with TemporaryDirectory(dir=root) as temp:
        pending = Path(temp) / name
        checksum = hashlib.sha256()
        print("Downloading", name, flush=True)
        reported = 0
        if progress is not None:
            progress(0)
        with urlopen(
            Request(url, headers=headers), context=tls_context(), timeout=150
        ) as response, pending.open("wb") as out:
            if (
                offset is not None
                and response.headers.get("Content-Range") != f"bytes {offset}-{offset+size-1}/{total}"
            ):
                raise ValueError("Parking data range unavailable. Retry the original dataset download.")
            while chunk := response.read(1024**2):
                received = out.tell() + len(chunk)
                if received > size:
                    raise ValueError(f"Unexpected length for {name}")
                checksum.update(chunk)
                out.write(chunk)
                if progress is not None and received - reported >= 8 * 1024**2 and received < size:
                    progress(received)
                    reported = received
        if pending.stat().st_size != size or checksum.hexdigest() != digest:
            raise ValueError(f"Cannot verify {name}. Check access to the original release and retry.")
        pending.replace(target)
    if progress is not None:
        progress(size)
    return target


class TestArchive(io.RawIOBase):
    """Expose only testing/all and the central index without downloading training images."""

    def __init__(self, prefix, tail, total=TOTAL, prefix_size=ARTIFACTS["ps-test.bin"][2]):
        self.total = total
        self.prefix_size = prefix_size
        self.prefix, self.tail = prefix, tail
        self.pos = 0

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        new = [0, self.pos, self.total][whence] + offset
        if new < 0:
            raise OSError("Invalid dataset offset")
        self.pos = new
        return new

    def read(self, size=-1):
        end = self.total if size < 0 else min(self.total, self.pos + size)
        if end <= self.pos:
            return b""
        if self.pos >= self.total - len(self.tail):
            start = self.total - len(self.tail)
            data = self.tail[self.pos - start : end - start]
        elif end <= self.prefix_size:
            self.prefix.seek(self.pos)
            data = self.prefix.read(end - self.pos)
        else:
            raise ValueError("Only the requested test split is installed")
        self.pos = end
        return data


@contextmanager
def dataset(root):
    with acquire(root, "ps-test.bin").open("rb") as prefix:
        tail = acquire(root, "ps-tail").read_bytes()
        with ZipFile(TestArchive(prefix, tail)) as archive:
            entries = [
                i
                for i in archive.infolist()
                if i.filename.startswith("testing/") and i.filename.endswith(".jpg")
            ]
            tags = {
                (i.CRC, i.file_size): i.filename.split("/")[1]
                for i in entries
                if not i.filename.startswith("testing/all/")
            }
            tests = [
                (i.filename, tags[(i.CRC, i.file_size)])
                for i in entries
                if i.filename.startswith("testing/all/")
            ]
            if len(tests) != 2338:
                raise ValueError("Incomplete PS2.0 test split")
            yield archive, tests
