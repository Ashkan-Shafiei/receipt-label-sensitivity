"""CPU checks of the calibration study: candidates, choice, phases, scoring and the report."""

import json
from pathlib import Path
import tempfile
import unittest

from trustdoc.calib import method, study
from trustdoc.conv.rules import CARDS

SCHEMA = ["company", "address", "date", "total"]


def rows():
    def row(n, role):
        return {"id": f"wildreceipt/{role}{n}", "dataset": "wildreceipt", "role": role, "image": f"{n}.jpg",
                "schema": SCHEMA, "fields": {"company": f"SHOP {n}", "address": f"{n} MAIN ST", "date": "01/02/2016",
                                             "total": f"{n}.50"}}
    return [row(n, "calibration") for n in range(12)] + [row(n, "test") for n in range(10)]


def answer(row, address_phone):
    values = dict(row["fields"])
    if address_phone:
        values["address"] += " 555-123-4567"
    return json.dumps(values)


class MethodTest(unittest.TestCase):
    def test_candidates(self):
        for field, options in method.CANDIDATES.items():
            self.assertEqual(options[0], CARDS["wildreceipt"][field])
            self.assertEqual(len(set(options)), len(options))
        self.assertEqual(len(method.variants(SCHEMA)), 7)
        self.assertEqual(len(method.calibration_requests({"schema": SCHEMA})), 9)

    def test_choice_prefers_better_then_earlier(self):
        self.assertEqual(method.choose({"address": [0.2, 0.9, 0.9], "date": [0.8, 0.8]}), {"address": 1, "date": 0})
        self.assertEqual(method.choose({"total": [None, 0.5, 0.4]}), {"total": 1})


class StudyTest(unittest.TestCase):
    def test_end_to_end_on_fake_answers(self):
        documents = rows()
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            config = {"models": ["R-s1", "S-s1", "R-s2", "S-s2"], "bootstrap_draws": 1000, "interval_level": 0.975}
            for name in config["models"]:
                follows = name.startswith("R")
                raw = {}
                # Phase 1: the original address line makes rule followers add the phone; candidate 1 removes it.
                for task in study.first_phase(documents):
                    row = next(r for r in documents if r["id"] == task["id"].split("|")[0])
                    phone = follows and task["rules"] is not None and task["rules"]["address"] == method.CANDIDATES["address"][0]
                    raw[task["id"]] = {"raw": answer(row, phone), "truncated": False}
                choice = method.choose(method.field_scores(method.records(documents, raw)))
                self.assertEqual(choice["address"], 1 if follows else 0)
                for task in study.second_phase(documents, choice):
                    row = next(r for r in documents if r["id"] == task["id"].split("|")[0])
                    phone = follows and task["rules"] is not None and task["rules"]["address"] == method.CANDIDATES["address"][0]
                    raw[task["id"]] = {"raw": answer(row, phone) if follows else answer(row, row["fields"]["total"] == "3.50"),
                                       "truncated": False}
                (root / "raw").mkdir(exist_ok=True)
                (root / "raw" / f"{name}.jsonl").write_text("".join(json.dumps({"id": k, **v}) + "\n" for k, v in raw.items()))
                (root / "cards").mkdir(exist_ok=True)
                (root / "cards" / f"{name}.json").write_text(json.dumps(choice))
            result = study.report(documents, root, config, root / "out")
            self.assertTrue(result["criteria"]["H1"]["passed"])
            self.assertIn(result["verdict"], ("supported", "calibration helps, rule training adds nothing"))
            self.assertTrue((root / "out/calib-study.md").read_text().startswith("# Calibrating"))
            self.assertEqual(len(study.second_phase(documents, choice)), 12 + 3 * 10)


if __name__ == "__main__":
    unittest.main()
