"""Verify bounded full downloads on servers without HTTP Range support."""

import hashlib
import io
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/industrial/python"))
from artifact_download import download_verified


class Budget:
    def __init__(self): self.received = 0; self.cancel = False
    def check(self, size):
        if size > 100: raise ValueError("budget")
    def checkpoint(self):
        if self.cancel: raise InterruptedError("cancelled")
    def emit(self, **event): pass
    def record(self, url, start, requested, received, metadata): self.received += received


class Response(io.BytesIO):
    status = 200
    def __init__(self, content, headers=None):
        super().__init__(content); self.headers = headers or {}


class ModelArtifactTests(unittest.TestCase):
    def test_non_range_stream_is_verified_and_reused_without_network(self):
        body = b"verified source zip"
        assets = {"source.zip": ("https://example.test/source", hashlib.sha256(body).hexdigest())}
        budget = Budget()
        def open_file(request, **_):
            self.assertFalse(request.has_header("Range"))
            return Response(body)  # Chunked response: no Content-Length required.
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            download_verified(root, budget, assets, {"source.zip": len(body)}, opener=open_file)
            self.assertEqual((root / "source.zip").read_bytes(), body)
            self.assertEqual(budget.received, len(body))
            download_verified(root, budget, assets, {"source.zip": len(body)}, opener=lambda *_a, **_k: self.fail("Cached asset triggered a request"))

    def test_mismatch_truncation_and_cancellation_never_commit_partial_files(self):
        body = b"expected bytes"
        assets = {"weights.pt": ("https://example.test/weights", hashlib.sha256(body).hexdigest())}
        for content, cancel in ((b"different data", False), (b"short", False), (body, True)):
            with self.subTest(content=content, cancel=cancel), tempfile.TemporaryDirectory() as temporary:
                budget = Budget()
                def open_file(*_args, **_kwargs):
                    budget.cancel = cancel
                    return Response(content)
                with self.assertRaises((ValueError, InterruptedError)):
                    download_verified(Path(temporary), budget, assets, {"weights.pt": len(body)}, opener=open_file)
                self.assertEqual(list(Path(temporary).iterdir()), [])
                self.assertEqual(budget.received, 0 if cancel else len(content))

    def test_oversized_response_is_rejected_before_reading(self):
        with tempfile.TemporaryDirectory() as temporary:
            budget = Budget()
            response = Response(b"not read", {"Content-Length": "1000000"})
            with self.assertRaisesRegex(ValueError, "Unexpected"):
                download_verified(Path(temporary), budget, {"x": ("https://example.test/x", "bad")}, {"x": 8}, opener=lambda *_a, **_k: response)
            self.assertEqual(budget.received, 0)


if __name__ == "__main__":
    unittest.main()
