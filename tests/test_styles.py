"""CPU checks of STYLES: variants from human annotations, twin scoring, reversals and the verdict."""

import json
from pathlib import Path
import tempfile
import unittest

from trustdoc.styles import data, runner, score


def box(label, text, top, left=0):
    return {"label": label, "text": text, "box": [left, top, left + 50, top, left + 50, top + 10, left, top + 10]}


class VariantsTest(unittest.TestCase):
    def test_wildreceipt_variants(self):
        annotations = [box(1, "CAFE", 0), box(1, "ROMA", 20), box(3, "1 MAIN ST", 40), box(5, "555-1234", 60)]
        fields = {"company": "CAFE ROMA", "address": "1 MAIN ST"}
        variants = data.clean(data.wild_variants(annotations, fields), fields, "wildreceipt")
        self.assertEqual(variants["company"], ["CAFE", "ROMA"])
        self.assertEqual(variants["address"], ["1 MAIN ST 555-1234"])

    def test_clean_drops_equal_variants(self):
        self.assertEqual(data.clean({"date": ["01/02/2016"]}, {"date": "01-02-2016"}, "receiptbench"), {})

    def test_user_turn(self):
        text = runner.user_turn(["total"], None)
        self.assertIn("report what is printed", text)
        self.assertIn("- total:", text)
        self.assertIn("- total: the subtotal", runner.user_turn(["total"], {"total": "the subtotal"}))


def twin(doc, source_total, rb_total, source="wildreceipt"):
    return {"rb_id": doc, "source": source, "shared": ["total"], "source_fields": {"total": source_total},
            "rb_fields": {"total": rb_total}, "rb_alternatives": {}}


class TwinsTest(unittest.TestCase):
    def test_scoring_and_reversal(self):
        twins = [twin(f"rb/{n}", "10.00", "12.00") for n in range(40)]
        # Model a writes the source label, model b ReceiptBench's: a ranks first under one set, b under the other.
        raw = {"a": {f"rb/{n}|standard": {"raw": json.dumps({"total": "10.00"}), "truncated": False} for n in range(40)},
               "b": {f"rb/{n}|standard": {"raw": json.dumps({"total": "12.00"}), "truncated": False} for n in range(40)}}
        records = score.twin_records(twins, raw["a"], "a") + score.twin_records(twins, raw["b"], "b")
        a = [r for r in records if r["model"] == "a"]
        self.assertTrue(all(r["source_right"] == 1 and r["rb_right"] == 0 and not r["labels_agree"] for r in a))
        found = score.reversals(records, ["a", "b"], 500, 0.9975)
        self.assertTrue(found[0]["significant reversal"])
        self.assertEqual(score.kendall(score.ranking(records, "source_right"), score.ranking(records, "rb_right")), -1.0)

    def test_analyse_end_to_end(self):
        twins = [twin(f"rb/{n}", "10.00", "12.00") for n in range(30)]
        rows = [{"id": "sroie/x", "dataset": "sroie", "schema": ["total"], "fields": {"total": "9.90"}, "variants": {}}]
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "raw").mkdir()
            models = []
            for number, value in enumerate(("10.00", "12.00", "10.00", "11.00")):
                name = f"m{number}"
                models.append({"name": name, "family": f"family{number}"})
                lines = [json.dumps({"id": f"rb/{n}|standard", "raw": json.dumps({"total": value}), "truncated": False})
                         for n in range(30)]
                lines.append(json.dumps({"id": "sroie/x|standard", "raw": '{"total": "9.90"}', "truncated": False}))
                (root / "raw" / f"{name}.jsonl").write_text("\n".join(lines) + "\n")
            config = {"models": models, "bootstrap_draws": 300, "c1_level": 0.99, "c1_margin": 0.02,
                      "c2_level": 0.9975, "minimum_families": 4}
            result = score.analyse(twins, rows, root, config)
            self.assertEqual(result["verdict"], "the choice of human labels changes model rankings")
            self.assertEqual(result["human label agreement"]["wildreceipt/total"]["agree"], 0.0)
            self.assertIn("**Verdict:", score.markdown(result, {}))


if __name__ == "__main__":
    unittest.main()
