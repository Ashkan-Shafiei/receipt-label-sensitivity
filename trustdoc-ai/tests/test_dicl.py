"""Correctness checks of the Qwen counterfactual study that need no GPU and no downloaded data."""

import importlib.util
import unittest

DEPENDENCIES = all(importlib.util.find_spec(name) for name in ("numpy", "PIL"))


@unittest.skipUnless(DEPENDENCIES, "numpy and Pillow are required")
class DICLTests(unittest.TestCase):
    def test_normalisation_is_exact_about_money_and_dates(self):
        from trustdoc.dicl.fields import canon

        self.assertEqual(canon("total", "Eur154,40", "wildreceipt"), canon("total", "$154.40", "wildreceipt"))
        self.assertEqual(canon("total", "746.028", "synth"), "746028")
        self.assertEqual(canon("total", "1,591,600", "cord"), canon("total", "1.591.600", "cord"))
        self.assertNotEqual(canon("total", "9.00", "sroie"), canon("total", "90.0", "sroie"))
        self.assertEqual(canon("date", "03 Dec 2010", "synth"), canon("date", "Dec 3, 2010", "synth"))
        self.assertNotEqual(canon("date", "03/12/2010", "synth"), canon("date", "12/03/2010", "synth"))
        self.assertIsNone(canon("company", "  ", "synth"))

    def test_source_edit_changes_exactly_the_edited_field(self):
        from trustdoc.dicl import synth
        from trustdoc.dicl.fields import FIELDS, canon

        for field in ("total", "date", "company", "address"):
            _, variants = synth.group(11, 0, edited=field)
            labels = {name: synth.labels(data) for name, (data, _) in variants.items()}
            for name in ("x1", "xc"):
                changed = [f for f in FIELDS
                           if canon(f, labels[name][f], "synth") != canon(f, labels["x0"][f], "synth")]
                self.assertEqual(changed, [field] if name == "x1" else [])
                self.assertNotEqual(variants[name][1].tobytes(), variants["x0"][1].tobytes())

    def test_arithmetic_stays_consistent_after_a_total_edit(self):
        from trustdoc.dicl import synth

        original = synth.content(5, 1)
        for data in (original, synth.edit(original, "total", 5)):
            subtotal, tax, total, cash, change = synth.amounts(data)
            self.assertEqual(subtotal, sum(q * p for _, q, p in data["items"]))
            self.assertEqual(total, subtotal + tax)
            self.assertEqual(cash - total, change)

    def test_conflicting_demonstrations_never_show_the_correct_value(self):
        from trustdoc.dicl.demos import conflicting, records
        from trustdoc.dicl.fields import canon

        truths = {"total": "129.36", "date": "2020-12-09", "company": "ACME STORE", "address": "1 OAK ROAD"}
        pool = {"company": ["ACME STORE", "OTHER CAFE"], "address": ["1 OAK ROAD", "2 ELM ROAD"]}
        for field, truth in truths.items():
            for seed in range(100):
                wrong = conflicting(field, truth, "synth", pool, seed)
                self.assertNotEqual(canon(field, wrong, "synth"), canon(field, truth, "synth"))
        row = {"fields": truths, "retrieved": [{"total": "5.00"}] * 2, "random": [{"total": "6.00"}] * 2,
               "wrong": [{"total": "7.00"}, {"total": "8.00"}]}
        self.assertEqual(records("none", row, ("total",)), [])
        self.assertEqual(records("conflict", row, ("total",)), [{"total": "7.00"}, {"total": "8.00"}])
        self.assertEqual(records("irrelevant", row, ("total",)), [{"total": "5.00"}] * 2)
        self.assertEqual(records("structure", row, ("total",)), [{"total": "AMOUNT"}] * 2)

    def test_value_spans_cover_exactly_the_value_and_its_closing_quote(self):
        from trustdoc.dicl.model import answer_with_spans

        text, spans = answer_with_spans(("company", "date", "total"),
                                        {"company": 'A "B" C', "date": None, "total": "9.00"})
        self.assertEqual({f: text[a:b] for f, (a, b) in spans.items()}, {"company": 'A \\"B\\" C"', "total": '9.00"'})

    def test_requests_carry_no_label_of_the_target(self):
        from trustdoc.dicl.demos import records, request

        row = {"fields": {"total": "SECRET-1"}, "retrieved": [{"total": "5.00"}] * 2,
               "random": [{"total": "6.00"}] * 2, "wrong": [{}, {}]}
        for condition in ("none", "full", "structure", "random"):
            self.assertNotIn("SECRET-1", str(request(("total",), records(condition, row, ("total",)))))

    def test_copying_is_counted_only_for_a_differing_shown_value(self):
        from trustdoc.dicl.analyze import score

        row = {"id": "cord/a", "dataset": "cord", "split": "evaluation", "fields": {"total": "10.000"},
               "retrieved": [{"total": "10.000"}, {"total": "20.000"}], "group": "g", "lang": "id", "wrong": [{}, {}]}
        document = {**row, "dataset": "coru", "id": "coru/a", "fields": {"total": "10.00"},
                    "retrieved": [{"total": "10.00"}, {"total": "20.00"}]}
        output = lambda value: {"raw": '{"company": null, "date": null, "total": "%s"}' % value, "truncated": False,
                                "seconds": 1.0, "input_tokens": 1, "output_tokens": 1}
        for value, copied, correct in (("20.00", 1.0, 0.0), ("10.00", 0.0, 1.0), ("30.00", 0.0, 0.0)):
            fields, requests = score({"coru/a": document}, {"coru/a|full": output(value)})
            record = fields["coru/a", "full", "total"]
            self.assertEqual((record["eligible"], record["copied"], record["correct"]), (1.0, copied, correct))
            self.assertTrue(requests[0]["valid"])

    def test_bootstrap_resamples_documents_and_finds_a_real_difference(self):
        from trustdoc.dicl.analyze import bootstrap, holm

        pairs = {f"doc{i}": [(0.0, 1.0 if i % 3 == 0 else 0.0)] * 2 for i in range(300)}
        result = bootstrap(pairs, 2000)
        self.assertAlmostEqual(result["difference"], -1 / 3, places=2)
        self.assertLess(result["interval"][1], 0)
        self.assertEqual((result["clusters"], result["observations"]), (300, 600))
        self.assertLessEqual(holm({"a": dict(result)})["a"]["p_holm"], 1.0)

    def test_decision_is_complete_and_serialisable(self):
        from trustdoc.dicl import config
        from trustdoc.dicl.analyze import decide
        from trustdoc.storage import json_bytes

        def run(copied):
            fields, requests = {}, [{"panel": "independent", "valid": True}]
            for i in range(40):
                dataset = ("wildreceipt", "coru")[i % 2]
                for condition in ("full", "conflict"):
                    fields[f"{dataset}/{i}", condition, "total"] = {
                        "panel": "independent", "dataset": dataset, "condition": condition, "group": f"g{i}",
                        "correct": 1.0, "eligible": 1.0, "copied": copied if i % 4 == 0 else 0.0,
                        "edited": None, "field": "total"}
                fields[f"synth/{i}", "full", "total"] = {
                    "panel": "synthetic", "dataset": "synth", "condition": "full", "group": f"s{i}", "correct": 1.0,
                    "eligible": 1.0, "copied": 0.0, "edited": "total", "field": "total", "variant": "x0",
                    "parent": f"p{i}"}
                fields[f"synth/{i}b", "full", "total"] = {**fields[f"synth/{i}", "full", "total"], "variant": "x1"}
            return fields, requests

        result = decide({"E10": [run(0.0)], "E6": [run(1.0)]}, config())
        self.assertTrue(result["supported"], result["criteria"])
        self.assertTrue(result["replicated"] is False or result["replicated"] is True)
        json_bytes(result)
        self.assertFalse(decide({"E10": [run(1.0)], "E6": [run(1.0)]}, config())["supported"])

    def test_decision_needs_both_arms(self):
        from trustdoc.dicl import config
        from trustdoc.dicl.analyze import decide

        self.assertFalse(decide({"E6": [({}, [])]}, config())["evaluated"])

    def test_plain_request_drops_every_warning(self):
        from trustdoc.dicl.demos import request

        shown = [{"total": "12.00"}]
        warned = str(request(("total",), shown))
        plain = str(request(("total",), shown, warn=False))
        self.assertIn("different purchase", warned)
        for phrase in ("different purchase", "Other document", "format only"):
            self.assertNotIn(phrase, plain)
        self.assertIn("12.00", plain)

    def test_hiding_a_piece_changes_only_that_piece(self):
        from PIL import ImageChops

        from trustdoc.dicl import synth

        content = synth.content(200_000, 0)
        names = []
        original = synth.render(content, 200_000, pieces_of=names)
        self.assertEqual({n.split(":")[0] for n in names}, {"company", "address", "date", "total"})
        self.assertEqual(original.tobytes(), synth.render(content, 200_000).tobytes())
        date = next(n for n in names if n.startswith("date"))
        changed = ImageChops.difference(original, synth.render(content, 200_000, hide={date})).convert("L")
        box = changed.point(lambda p: 255 if p > 25 else 0).getbbox()
        self.assertIsNotNone(box)
        self.assertLess(box[3] - box[1], original.height // 5)

    def test_degrading_stays_near_the_box_and_needs_events_to_report_copying(self):
        from PIL import Image, ImageChops, ImageDraw

        from trustdoc.dicl.legibility import LEVELS, cells, degrade

        page = Image.new("RGB", (200, 100), "white")
        ImageDraw.Draw(page).text((50, 40), "123.45", fill="black")
        for level in list(LEVELS)[1:]:
            box = ImageChops.difference(page, degrade(page, [(50, 40, 90, 52)], level)).getbbox()
            self.assertTrue(box[0] >= 47 and box[1] >= 37 and box[2] <= 93 and box[3] <= 55, (level, box))

        def record(i, demo, copied):
            return {"doc": f"d{i}", "field": "total", "dataset": "synth", "level": "hidden", "warn": "plain",
                    "demo": demo, "copied": copied, "correct": 0.0, "null": 0.0, "other": 1.0 - copied}

        for events, expected in ((0, False), (14, False), (20, True)):
            rows = [record(i, demo, float(demo == "conflict" and i < events))
                    for i in range(100) for demo in ("none", "conflict")]
            self.assertEqual(cells(rows, 500)[0]["present"], expected, events)

    def test_budget_counts_each_job_once_and_queued_jobs_at_their_limit(self):
        from pathlib import Path

        path = Path(__file__).resolve().parents[1] / "scripts/dicl/submit.py"
        spec = importlib.util.spec_from_file_location("dicl_submit", path)
        submit = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(submit)
        gpu = "gres/gpu=1"
        running = f"2|td-q-train|RUNNING|50|10||{gpu}"
        lines = [f"1|td-q-diagnose|COMPLETED|100|120|{gpu}|{gpu}", running, running,
                 f"3|td-q-evaluate|PENDING|0|20||{gpu}", "4|td-q-report|PENDING|0|120||cpu=4",
                 f"5|zsclip|RUNNING|9|999|{gpu}|{gpu}"]
        self.assertEqual(submit.gpu_seconds(lines), 100 + 600 + 1200)


if __name__ == "__main__":
    unittest.main()
