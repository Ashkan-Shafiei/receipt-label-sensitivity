"""The B1, D3 and B2 analyses run before their GPU jobs exist: synthetic job outputs with known answers are written to
a temporary folder (never to runs/), and the analyses must give the known results. Skipped without the local data."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

PROJECT = Path(__file__).resolve().parents[1]
DATA = PROJECT / "runs/lsens/data/nontwins.jsonl"
TABLE = PROJECT / "runs/lsens/tables/twins.csv"


@unittest.skipUnless(DATA.is_file() and TABLE.is_file(), "local LSENS data not present")
class AnalysisDryRunTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(PROJECT / "scripts/lsens"))
        import analyse

        cls.analyse = analyse
        cls.tmp = Path(tempfile.mkdtemp(prefix="lsens-dry-"))

    def write(self, path, rows):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))

    def test_b1_skips_a_model_that_failed_and_needs_four(self):
        rows = [json.loads(l) for l in DATA.read_text().splitlines()]
        good = (self.tmp / "b1/raw/qwen3vl-2b.jsonl")
        if not good.is_file():
            self.test_b1_perfect_answers()
        folder = self.tmp / "b1-skip"
        (folder / "raw").mkdir(parents=True, exist_ok=True)
        (folder / "failed").mkdir(parents=True, exist_ok=True)
        for model in self.analyse.MODELS[:4]:
            (folder / "raw" / f"{model}.jsonl").write_text((self.tmp / "b1/raw" / f"{model}.jsonl").read_text())
        (folder / "failed" / f"{self.analyse.MODELS[4]}.json").write_text("{}")
        result = self.analyse.b1(folder / "raw")
        self.assertTrue(result["available"])
        self.assertEqual(len(result["per model"]), 4)
        (folder / "raw" / f"{self.analyse.MODELS[3]}.jsonl").unlink()
        (folder / "failed" / f"{self.analyse.MODELS[3]}.json").write_text("{}")
        self.assertFalse(self.analyse.b1(folder / "raw")["available"])    # 3 models: not available

    def test_b1_perfect_answers(self):
        """Every non-twin answered with its ReceiptBench labels: non-twin accuracy must be 100%."""
        rows = [json.loads(l) for l in DATA.read_text().splitlines()]
        twins = [json.loads(l) for l in (PROJECT / "runs/styles/data/twins.jsonl").read_text().splitlines()]
        twins = [t for t in twins if t["shared"] == ["company", "date", "total"]]
        stored = {}
        for line in (PROJECT / "runs/styles/raw/qwen3vl-2b.jsonl").read_text().splitlines():
            stored[json.loads(line)["id"]] = json.loads(line)
        for model in self.analyse.MODELS:          # amendment 2: twins answered again inside the B1 job
            self.write(self.tmp / "b1/raw" / f"{model}.jsonl",
                       [{"id": f"{r['rb_id']}|standard", "raw": json.dumps({f: r["rb_fields"][f] for f in r["schema"]}),
                         "truncated": False} for r in rows]
                       + [stored[f"{t['rb_id']}|standard"] for t in twins])
        result = self.analyse.b1(self.tmp / "b1/raw")
        self.assertTrue(result["available"])
        for model, entry in result["per model"].items():
            self.assertEqual(entry["non-twin accuracy"], 1.0, model)
            self.assertLess(entry["raw difference"], 0, model)     # twins are not perfect, so twins minus non-twins < 0
        self.assertIn(result["verdict"], ("no evidence of contamination by this detector", "inconclusive"))

    def test_d3_obedient_model_passes_t3(self):
        """A model that writes the short label when asked for the shortest form and the long one otherwise."""
        from trustdoc.lsens.data import d3_twins, selected_twins

        twins = d3_twins(selected_twins(PROJECT))
        rows = []
        for t in twins:
            a, b = t["source_fields"]["company"], t["rb_fields"]["company"]
            short, full = sorted((a, b), key=lambda x: len(self.analyse.canon("company", x)))
            rows += [{"id": f"{t['rb_id']}|shortest", "raw": json.dumps({"company": short}), "truncated": False},
                     {"id": f"{t['rb_id']}|full", "raw": json.dumps({"company": full}), "truncated": False}]
        for model in self.analyse.MODELS:
            self.write(self.tmp / "d3/raw" / f"{model}.jsonl", rows)
        result = self.analyse.d3(self.tmp / "d3/raw")
        self.assertTrue(result["available"])
        self.assertEqual(result["T3 pooled"]["difference"], 1.0)
        self.assertTrue(result["T3 pooled"]["passed"])
        for model, entry in result["models"].items():
            self.assertEqual(entry["shortest"]["short"], 1.0, model)
            self.assertEqual(entry["full"]["short"], 0.0, model)

    def test_b2_copy_of_an_existing_model(self):
        """A 'sixth model' that repeats Qwen3-VL-2B's answers ties with it exactly under both label sets."""
        from labellens.core import table

        source = PROJECT / "runs/styles/raw/qwen3vl-2b.jsonl"
        (self.tmp / "b2/raw").mkdir(parents=True, exist_ok=True)
        (self.tmp / "b2/raw/copy-model.jsonl").write_text(source.read_text())
        (self.tmp / "b2/chosen.json").write_text(json.dumps({"model": "copy-model"}))
        result = self.analyse.b2(table.read(TABLE.read_text()), self.tmp / "b2")
        self.assertTrue(result["available"])
        self.assertEqual(result["T2 (six models)"]["pairs"], 45)
        scores = result["scores"]
        for key in ("A", "B", "strict", "lenient"):
            self.assertEqual(scores["copy-model"][key]["estimate"], scores["qwen3vl-2b"][key]["estimate"], key)


if __name__ == "__main__":
    unittest.main()
