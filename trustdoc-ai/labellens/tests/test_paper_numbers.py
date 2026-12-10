"""Drift tests: the paper's numbers must match the saved result files and the script-generated digest.

Always run: every headline number the app shows (from docs/results/lsens-analysis.json) is printed in DIGEST.md.
Run when the local per-field table exists (runs/, never committed because it holds dataset labels): the core
recomputes the paper's T1 and the saved LSENS numbers exactly.
"""

import json
from pathlib import Path
import unittest

from labellens.core import anomaly, scoring, table
from labellens.results import headline

REPO = Path(__file__).resolve().parents[2]
RESULTS = REPO / "docs/results"
TABLE = REPO / "runs/lsens/tables/twins.csv"
STYLES = REPO / "runs/styles/report.json"


@unittest.skipUnless((RESULTS / "lsens-analysis.json").is_file(), "saved results not present")
class DigestDriftTest(unittest.TestCase):
    def test_headline_numbers_are_in_the_digest(self):
        digest = (RESULTS / "DIGEST.md").read_text()
        for name, text in headline(RESULTS).items():
            for fragment in text if isinstance(text, list) else [text]:
                self.assertIn(fragment, digest, f"{name}: {fragment!r} is not in DIGEST.md (regenerate the digest)")


@unittest.skipUnless(TABLE.is_file() and STYLES.is_file(), "local per-field data not present")
class RecomputeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.table = table.read(TABLE.read_text())
        cls.saved = json.loads((RESULTS / "lsens-analysis.json").read_text())

    def test_t1_reproduces_the_paper(self):
        paper = json.loads(STYLES.read_text())["criteria"]["T1"]
        mine = scoring.pooled_flip(self.table.items, self.table.models)
        self.assertEqual(mine["estimate"], paper["estimate"])
        self.assertEqual(mine["interval"], paper["interval"])

    def test_rank_stability_and_classes_reproduce_saved_results(self):
        pooled = scoring.rank_stability(self.table.items, self.table.models)
        saved = self.saved["part1"]["2a rank stability"]["pooled"]
        self.assertEqual(pooled["Kendall tau-b"], saved["Kendall tau-b"])
        self.assertEqual(pooled["scores under A"], saved["scores under A"])
        counts = anomaly.triage(self.table)["counts"]
        if self.saved["anomaly"]["score mode"] == anomaly.triage(self.table)["mode"]:
            self.assertEqual(counts["all"], self.saved["anomaly"]["classes"]["all"])


if __name__ == "__main__":
    unittest.main()
