import json
from pathlib import Path
import tempfile
import types
import unittest

import torch

from trustdoc.styles import runner


class FakeModel:
    """Answers one request at a time; any batch larger than ``limit`` runs out of memory."""

    def __init__(self, limit):
        self.torch, self.limit = torch, limit
        self.spec = {"name": "fake", "batch": 4}
        self.calls = []

    def answer(self, images, texts):
        self.calls.append(len(images))
        if len(images) > self.limit:
            raise torch.cuda.OutOfMemoryError("fake")
        return [{"raw": f"answer {t}", "truncated": False, "output_tokens": 1, "input_tokens": 1} for t in texts]


class OutOfMemoryRetryTest(unittest.TestCase):
    def setUp(self):
        self.empty = torch.cuda.empty_cache
        torch.cuda.empty_cache = lambda: None            # no GPU on the login node
        self.load = runner.load_image
        runner.load_image = lambda path: __import__("PIL.Image", fromlist=["Image"]).new("RGB", (8, 8))

    def tearDown(self):
        torch.cuda.empty_cache = self.empty
        runner.load_image = self.load

    def tasks(self, n):
        return [{"id": f"t{i}", "image": "x", "schema": ["company"], "card": None} for i in range(n)]

    def run_all(self, limit):
        out = Path(tempfile.mkdtemp()) / "raw.jsonl"
        model = FakeModel(limit)
        runner.run(model, self.tasks(6), out, 524288)
        return model, [json.loads(l) for l in out.read_text().splitlines()]

    def test_batch_that_fits_is_unchanged(self):
        model, rows = self.run_all(limit=4)
        self.assertEqual(model.calls, [4, 2])
        self.assertEqual([r["id"] for r in rows], [f"t{i}" for i in range(6)])
        self.assertFalse(any("batch_fallback" in r for r in rows))

    def test_oom_batch_is_retried_one_by_one_and_marked(self):
        model, rows = self.run_all(limit=1)
        self.assertEqual([r["id"] for r in rows], [f"t{i}" for i in range(6)])     # all answered, in order
        self.assertTrue(all(r["batch_fallback"] for r in rows))
        self.assertEqual(model.calls[:5], [4, 1, 1, 1, 1])

    def test_request_too_big_even_alone_raises(self):
        with self.assertRaises(torch.cuda.OutOfMemoryError):
            self.run_all(limit=0)


if __name__ == "__main__":
    unittest.main()
