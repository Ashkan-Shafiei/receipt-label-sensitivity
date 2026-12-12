import csv
import io
import random
import unittest

from fastapi.testclient import TestClient

from app import charts, export, main
from labellens.core import report, table
import service.server as server


def make(models, agree_always=False, n=30):
    rng = random.Random(1)
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["item_id", "field", "model", "answer", "label_set_A", "label_set_B"])
    for i in range(n):
        a = f"Shop {i}"
        b = a if agree_always or rng.random() < 0.7 else a + " Ltd"
        for m in models:
            writer.writerow([f"d{i}", "company", m, a if rng.random() < 0.8 else "x", a, b])
    return table.read(buffer.getvalue())


class EdgeCaseTest(unittest.TestCase):
    def test_tables_of_any_size(self):
        for models in (["m1"], ["m1", "m2"], ["a", "b", "c"]):
            t = make(models)
            out = main.audit(t, False, "light")
            self.assertIn("ll-cards", out[0], models)
            main.anomalies(t, report.default_k(t.models), 0.5, "light")

    def test_labels_that_always_agree(self):
        out = main.audit(make(["m1", "m2", "m3"], agree_always=True), False, "light")
        self.assertIn("never disagree", out[5])

    def test_default_k(self):
        self.assertEqual([report.default_k(["x"] * n) for n in (1, 2, 3, 5, 10)], [1, 2, 3, 4, 8])

    def test_k_above_model_count_is_clamped(self):
        status = main.anomalies(make(["m1", "m2"]), 5, 0.5, "light")[0]
        self.assertIn("2 of 2", status)

    def test_user_text_is_escaped_in_charts(self):
        t = make(["<b>x</b>%{y}", "m2"])
        fig = main.audit(t, False, "light")[6]
        self.assertTrue(all("<b>x</b>" not in str(trace.y) for trace in fig.data))
        self.assertEqual(charts.safe("<i>%"), "&lt;i&gt;&#37;")

    def test_csv_cells_cannot_be_formulas(self):
        self.assertEqual(export.cell("=HYPERLINK(1)"), "'=HYPERLINK(1)")
        self.assertEqual(export.cell("-1.5"), "-1.5")
        self.assertEqual(export.cell("@x"), "'@x")
        self.assertEqual(export.cell(None), "")


class FakeEngines(server.Engines):
    def get(self, key):
        return None

    def _answer(self, key, image, style):
        return {"fields": {f: None for f in server.FIELDS}, "raw": "{}", "parsed": True, "latency_ms": 1.0,
                "model": server.MODELS[key]["label"], "vram_mib": None, "style": style}


class ServiceEndpointTest(unittest.TestCase):
    def setUp(self):
        self.saved = server.ENGINES, server.STEERING
        server.ENGINES = FakeEngines(["2b"], 0.4)
        server.STEERING = server.steering_keys("qwen3vl-2b")
        self.client = TestClient(server.app)

    def tearDown(self):
        server.ENGINES, server.STEERING = self.saved

    def png(self):
        from PIL import Image

        buffer = io.BytesIO()
        Image.new("RGB", (40, 60), "white").save(buffer, "PNG")
        return buffer.getvalue()

    def test_extract_and_errors(self):
        ok = self.client.post("/extract", files={"image": ("r.png", self.png())}, data={"model": "2b"})
        self.assertEqual(ok.status_code, 200)
        self.assertEqual(set(ok.json()["fields"]), set(server.FIELDS))
        steered = self.client.post("/extract", files={"image": ("r.png", self.png())},
                                   data={"model": "Qwen3-VL-2B (BF16)", "style": "shortest"})
        self.assertEqual(steered.status_code, 200)
        self.assertEqual(self.client.post("/extract", files={"image": ("r.png", b"not an image")}).status_code, 400)
        self.assertEqual(self.client.post("/extract", files={"image": ("r.png", self.png())},
                                          data={"model": "8b"}).status_code, 400)       # not loaded
        self.assertEqual(self.client.post("/extract", files={"image": ("r.png", self.png())},
                                          data={"model": "gpt"}).status_code, 400)      # unknown
        self.assertEqual(self.client.post("/extract", files={"image": ("r.png", self.png())},
                                          data={"style": "loud"}).status_code, 400)
        big = b"0" * (server.MAX_UPLOAD_BYTES + 10)
        self.assertEqual(self.client.post("/extract", files={"image": ("r.png", big)}).status_code, 413)
        self.assertEqual(self.client.get("/health").json()["status"], "ok")

    def test_style_refused_without_steering(self):
        server.STEERING = set()
        refused = self.client.post("/extract", files={"image": ("r.png", self.png())},
                                   data={"model": "2b", "style": "full"})
        self.assertEqual(refused.status_code, 400)

    def test_unknown_steering_name_fails_loudly(self):
        with self.assertRaises(ValueError):
            server.steering_keys("qwen3vl-99b")


if __name__ == "__main__":
    unittest.main()
