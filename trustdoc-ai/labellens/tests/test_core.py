import io
import unittest

from labellens.core import anomaly, normalise, scoring, table, validation
from labellens.core.table import Item, Table, TableError


def make_table(rows, models=("m1", "m2", "m3", "m4", "m5"), logprobs=False):
    """rows: (item_id, field, group, label_a, label_b, answers list)."""
    items = []
    for item_id, field, group, a, b, answers in rows:
        item = Item(item_id, field, group, a, b)
        item.answers = dict(zip(models, answers))
        items.append(item)
    return Table(items, list(models), logprobs, [])


class NormaliseTest(unittest.TestCase):
    def test_paper_rules(self):
        self.assertEqual(normalise.canon("total", "RM 3,341.00"), "3341")
        self.assertEqual(normalise.canon("total", "£6.19"), "6.19")
        self.assertEqual(normalise.canon("date", "23-May-2015"), "23-5-2015")
        self.assertEqual(normalise.canon("date", "2018-04-13"), "2018-4-13")
        self.assertEqual(normalise.canon("company", "Gap - 414"), "gap414")
        self.assertIsNone(normalise.canon("company", "  "))

    def test_distance(self):
        self.assertEqual(normalise.distance("abcdefghij", "abcdefghix"), 0.1)
        self.assertTrue(normalise.agree("abcdefghij", "abcdefghix"))
        self.assertFalse(normalise.agree("6.2", "6.19"))


class TableTest(unittest.TestCase):
    HEADER = "item_id,field,model,answer,label_set_A,label_set_B\n"

    def test_missing_column(self):
        with self.assertRaisesRegex(TableError, "missing column"):
            table.read("item_id,field,model\nx,y,z\n")

    def test_duplicate_answer(self):
        with self.assertRaisesRegex(TableError, "twice"):
            table.read(self.HEADER + "d1,total,m,1,1,1\nd1,total,m,1,1,1\n")

    def test_degrades_without_logprobs(self):
        t = table.read(self.HEADER + "d1,total,m,1.00,1,1\n")
        self.assertFalse(t.has_logprobs)
        self.assertTrue(any("consensus only" in w for w in t.warnings))

    def test_round_trip(self):
        t = make_table([("d1", "company", "g", "Kfc Ltd", "KFC", ["KFC", "kfc ltd", None, "KFC", "KFC"])])
        buffer = io.StringIO()
        table.write(t.items, t.models, buffer)
        again = table.read(buffer.getvalue())
        self.assertEqual(again.items[0].answers, t.items[0].answers)


class ScoringTest(unittest.TestCase):
    def test_strict_lenient_flip(self):
        t = make_table([("d1", "company", "g", "KFC Ltd", "KFC", ["KFC", "KFC Ltd", "Pizza", "KFC", "KFC"]),
                        ("d2", "total", "g", "5.00", "5", ["5", "5", "5", "6", "5"])], models=("m1", "m2", "m3", "m4", "m5"))
        s = scoring.model_scores(t.items, t.models, draws=50)
        self.assertEqual(s["m1"]["strict"]["estimate"], 0.5)   # d1 matches only B, d2 matches both
        self.assertEqual(s["m1"]["lenient"]["estimate"], 1.0)
        self.assertEqual(s["m1"]["flip"]["estimate"], 0.5)
        self.assertEqual(s["m3"]["lenient"]["estimate"], 0.5)

    def test_tau_b_with_tie(self):
        self.assertEqual(scoring.tau_b([3, 2, 1], [3, 2, 1]), 1.0)
        self.assertLess(scoring.tau_b([3, 2, 2], [3, 2, 1]), 1.0)

    def test_draws_match_sequential_generation(self):
        import numpy as np
        rng = np.random.default_rng(11)
        first = [rng.integers(0, 7, 7) for _ in range(3)]
        self.assertTrue((scoring.draws_for(7, 3, 11) == np.stack(first)).all())


class AnomalyTest(unittest.TestCase):
    def table(self):
        return make_table([
            ("d1", "company", "g", "Blue Kettle", "Blue Kettle", ["Blue Kettle"] * 5),                       # clean
            ("d2", "company", "g", "Blue Kettle Ltd", "Blue Kettle", ["Blue Kettle"] * 4 + ["x"]),            # style
            ("d3", "total", "g", "15.00", "15.00", ["16.00"] * 4 + ["15.00"]),                                 # suspect
            ("d4", "date", "g", "01/02/2020", "01/02/2020", ["01/02/2020", "02/02/2020", None, None, "x"]),  # hard
        ])

    def test_classes(self):
        records = anomaly.score(anomaly.signals(self.table()))
        classes = [r["class"] for r in records]
        self.assertEqual(classes, ["clean", "style conflict", "suspected label error", "hard or ambiguous"])
        self.assertEqual(records[2]["S1"], 0.8)
        self.assertTrue(records[2]["flag-eligible"])
        self.assertEqual(records[0]["score mode"], "consensus only")
        self.assertEqual(max(records, key=lambda r: r["score"])["item_id"], "d3")

    def test_k_control(self):
        records = anomaly.signals(self.table(), k_min=5)
        self.assertEqual(records[2]["class"], "hard or ambiguous")

    def test_logprob_signals(self):
        t = self.table()
        t.has_logprobs = True
        for item in t.items:
            for m in t.models:
                item.answer_lp[m], item.label_a_lp[m], item.label_b_lp[m] = -0.1, -2.0, -0.2
        records = anomaly.score(anomaly.signals(t))
        self.assertAlmostEqual(records[0]["S3"], 1.9)
        self.assertEqual(records[0]["score mode"], "consensus + confidence + label likelihood")

    def test_kind_and_rules(self):
        item = Item("d", "total", "g", "0.00", "12.5")
        self.assertEqual(anomaly.disagreement_kind(item), "different amount")
        self.assertIn("total is zero", anomaly.rules_for_label("total", "0.00"))
        self.assertIn("year 1985 outside 1990-2026", anomaly.rules_for_label("date", "1985-01-02"))
        self.assertEqual(anomaly.disagreement_kind(Item("d", "date", "g", "13/04/2018", "2018-04-13")),
                         "same date, written differently")
        self.assertEqual(anomaly.disagreement_kind(Item("d", "date", "g", "13/04/2018", "2018-04-14")),
                         "different date")
        self.assertEqual(anomaly.disagreement_kind(Item("d", "date", "g", "04/05/2018", "05/04/2018")),
                         "same date, written differently")


class ValidationTest(unittest.TestCase):
    def test_wilson_and_clopper_pearson(self):
        low, high = validation.wilson(40, 50)
        self.assertAlmostEqual(low, 0.6696, places=3)
        self.assertAlmostEqual(high, 0.8876, places=3)
        self.assertAlmostEqual(validation.clopper_pearson_lower(45, 50), 0.80117, places=4)  # scipy beta.ppf(0.05, 45, 6)

    def test_weighted_auc(self):
        self.assertEqual(validation.weighted_auc([3, 2, 1, 0], [1, 1, 0, 0], [1, 1, 1, 1]), 1.0)
        self.assertEqual(validation.weighted_auc([1, 1], [1, 0], [1, 1]), 0.5)
        self.assertAlmostEqual(validation.weighted_ap([3, 2, 1], [1, 0, 1], [1, 1, 1]), (1 + 2 / 3) / 2)

    def test_split_by_is_unweighted_and_skips_unsure(self):
        rows = [{"answer": "both wrong", "g": "a"}, {"answer": "labels fine, model answers wrong", "g": "a"},
                {"answer": "unsure", "g": "a"}, {"answer": "label error in set A", "g": "b"}]
        out = validation.split_by(rows, lambda r: r["g"])
        self.assertEqual((out["a"]["decided"], out["a"]["confirmed"]), (2, 1))
        self.assertEqual((out["b"]["decided"], out["b"]["confirmed"]), (1, 1))

    def test_threshold_and_t4(self):
        rows = []
        for q in (1, 2, 3, 4):
            for k in range(50):
                positive = (q == 4 and k < 45) or (q == 1 and k < 5)
                rows.append({"score": q + k / 100, "quartile": q, "probability": 0.1,
                             "half": "calibration" if k % 2 else "test",
                             "answer": "both wrong" if positive else "labels fine, model answers wrong"})
        out = validation.evaluate(rows, draws=50)
        self.assertTrue(out["T4"]["passed"])
        self.assertIsNotNone(out["threshold"]["threshold"])
        self.assertGreaterEqual(out["threshold"]["calibration lower bound"], 0.7)


if __name__ == "__main__":
    unittest.main()
