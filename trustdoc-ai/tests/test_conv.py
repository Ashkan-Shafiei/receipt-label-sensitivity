"""CPU checks of the conventions study: pages, rules, arms, requests and scoring."""

import json
from pathlib import Path
import tempfile
import unittest

from trustdoc.conv import build, infer, pages, rules, score, train
from trustdoc.dicl.demos import request
from trustdoc.dicl.fields import FIELDS, canon

COUNTS = {"pair_pages": 4, "single_pages": 8}


def synthetic_rows(root, role="train", count=8, offset=0, layouts=pages.TRAIN_LAYOUTS):
    return [build.synthetic(root, role, offset + n, layouts[(offset + n) % len(layouts)]) for n in range(count)]


def real_rows():
    return [{"id": "sroie/a", "dataset": "sroie", "role": "train", "synthetic": False, "image": "a.jpg",
             "schema": list(FIELDS), "fields": {"company": "X SDN BHD", "address": "1 ROAD", "date": "01/02/2018",
                                                "total": "9.90"}},
            {"id": "cord/b", "dataset": "cord", "role": "train", "synthetic": False, "image": "b.jpg",
             "schema": ["total"], "fields": {"total": "22.000"}}]


class PagesTest(unittest.TestCase):
    def test_strip_legal(self):
        self.assertEqual(pages.strip_legal("MAPLE CAFE SDN BHD"), "MAPLE CAFE")
        self.assertEqual(pages.strip_legal("ACME CO. LTD."), "ACME")
        self.assertEqual(pages.strip_legal("TEN SHOP INC"), "TEN SHOP")
        self.assertEqual(pages.strip_legal("RETAIL ENTERPRISE"), "RETAIL ENTERPRISE")

    def test_content_is_deterministic_and_money_is_exact(self):
        for seed in range(40):
            data = pages.content(seed, seed % 6)
            self.assertEqual(data, pages.content(seed, seed % 6))
            a = pages.amounts(data)
            self.assertEqual(a["bill"], a["subtotal"] + a["tax"] + a["service"])
            self.assertEqual(a["due"], a["bill"] + a["adjustment"] - a["voucher"])
            self.assertGreater(a["due"], 0)
            self.assertGreaterEqual(a["change"], 0)

    def test_rendered_pages_print_every_value(self):
        with tempfile.TemporaryDirectory() as folder:
            rows = synthetic_rows(Path(folder), "synth-eval", 6, 300_000, pages.EVAL_LAYOUTS)
            rows += synthetic_rows(Path(folder), "train", 6)
            build.check(rows, [])
            for row in rows:
                for field in FIELDS:
                    self.assertTrue(all(v for v in row["values"][field].values()))

    def test_missing_font_stops(self):
        with self.assertRaises(FileNotFoundError):
            pages.font("liberation/NotInstalled.ttf", 20)


class RulesTest(unittest.TestCase):
    def setUp(self):
        self.values = [pages.option_values(pages.content(seed, seed % 6)) for seed in range(60)]

    def test_pairs_differ(self):
        for number, values in enumerate(self.values):
            first, second = rules.pair(values, rules.seeded("t", number))
            self.assertTrue(any(rules.differs(values, f, first[f], second[f]) for f in FIELDS))

    def test_evaluation_requests_need_a_change(self):
        for number, values in enumerate(self.values):
            requests = rules.evaluation_requests(values, rules.seeded("e", number))
            self.assertTrue(requests["trained"]["convention"].keys() == set(FIELDS))
            self.assertTrue(rules.switches(values, requests["trained"]["convention"]))
            self.assertTrue(requests["novel"]["novel_fields"])
            for field in requests["novel"]["novel_fields"]:
                self.assertEqual(requests["novel"]["convention"][field], rules.NOVEL[field])
                self.assertIn(field, rules.switches(values, requests["novel"]["convention"]))

    def test_wordings(self):
        for field, options in rules.TRAINED.items():
            self.assertNotIn(rules.NOVEL[field], options)
            for option in options:
                self.assertEqual(len(rules.WORDINGS[field][option]), 4)
        rng = rules.seeded("w")
        for _ in range(200):
            convention = rules.sample(rng)
            text = rules.texts(convention, rng)
            for field, option in convention.items():
                self.assertNotEqual(text[field], rules.WORDINGS[field][option][3])
        with self.assertRaises(ValueError):
            rules.texts({"date": "us"}, rng)

    def test_requests(self):
        self.assertEqual(rules.messages(["total"], None), request(["total"], []))
        chat = rules.messages(["total"], {"total": "the subtotal"})
        self.assertIn("- total: the subtotal", chat[1]["content"][1]["text"])
        for dataset, card in rules.CARDS.items():
            self.assertTrue(card)


class ArmsTest(unittest.TestCase):
    def test_arms_make_equal_answers_and_never_see_novel_options(self):
        with tempfile.TemporaryDirectory() as folder:
            rows = real_rows() + synthetic_rows(Path(folder))
            self.assertEqual(set(train.answers_per_epoch(rows, COUNTS).values()), {2 + 8})
            used = train.options_used(rows, COUNTS, 2)
            for field in FIELDS:
                self.assertNotIn(rules.NOVEL[field], used[field])
            for group in train.groups(rows, "R", 0, COUNTS):
                if len(group["items"]) == 2:
                    a, b = group["items"]
                    self.assertEqual(a["image"], b["image"])
                    self.assertNotEqual(a["values"], b["values"])
            standard = train.groups(rows, "S", 0, COUNTS)
            self.assertTrue(all(e["rules"] is None for g in standard for e in g["items"]))
            cards = [e["rules"] for g in train.groups(rows, "R", 0, COUNTS) for e in g["items"]
                     if g["id"] == "cord/b"]
            self.assertEqual(cards, [{"total": rules.CARDS["cord"]["total"]}])


class ScoreTest(unittest.TestCase):
    def test_reformat_and_convert(self):
        self.assertEqual(score.reformat("26-May-2022", "iso"), "2022-05-26")
        self.assertEqual(score.reformat("2022-05-26", "us"), "05/26/2022")
        self.assertEqual(score.reformat("26/05/2022", "short"), "26/05/22")
        self.assertEqual(score.convert("company", "bare", "A B SDN BHD"), "A B")
        self.assertEqual(score.convert("total", "bill", "9.90"), "9.90")
        self.assertEqual(score.process("drop-phone", "1 ROAD, CITY, TEL: 03-7781 2234"), "1 ROAD, CITY")

    def test_records_and_criteria_pieces(self):
        with tempfile.TemporaryDirectory() as folder:
            rows = synthetic_rows(Path(folder), "synth-eval", 4, 300_000, pages.EVAL_LAYOUTS)
            raw = {}
            for row in rows:
                for kind in ("standard", "trained", "novel"):
                    values = row["requests"][kind]["values"] if kind != "standard" else row["fields"]
                    raw[f"{row['id']}|{kind}"] = {"raw": json.dumps(values), "truncated": False}
            chosen = score.records(rows, raw)
            self.assertTrue(chosen and all(r["correct"] == 1.0 for r in chosen))
            self.assertTrue(score.where(chosen, kind="novel", novel=True))
            converted = score.oracle_converted(score.where(chosen, kind="standard"),
                                               score.where(chosen, kind="novel", novel=True))
            self.assertEqual(len(converted), len(score.where(chosen, kind="novel", novel=True)))
            same = score.compare(chosen, chosen, 1000, 0.9833)
            self.assertEqual(same["difference"], 0)
            tasks = infer.plan(rows, "S-s1")
            self.assertEqual(len(tasks), 3 * len(rows))

    def test_processor_choice(self):
        chosen = [{"dataset": "wildreceipt", "field": "address", "kind": "standard", "doc": str(n),
                   "processed": {"none": 0.0, "drop-phone": 1.0}} for n in range(3)]
        self.assertEqual(score.choose_processor(chosen), {("wildreceipt", "address"): "drop-phone"})

    def test_canon_separates_options(self):
        values = pages.option_values(pages.content(3, 1))
        self.assertNotEqual(canon("date", values["date"]["short"], "synth"),
                            canon("date", values["date"]["printed"], "synth"))


if __name__ == "__main__":
    unittest.main()
