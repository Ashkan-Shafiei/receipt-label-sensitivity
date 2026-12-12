import fnmatch
import json
import os
from pathlib import Path
import unittest
from unittest import mock

from app import main
from labellens.core import table
from service.server import FIELDS, STYLES, parse, request_text

ROOT = Path(__file__).resolve().parents[1]


class AuditTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.table, _ = main.load_table(None, list(main.EXAMPLES)[0])

    def test_outputs(self):
        out = main.audit(self.table, False, "light")
        self.assertEqual(len(out), 13)
        self.assertIn("ll-cards", out[0])
        self.assertTrue(out[2].startswith("### "))            # takeaway heading
        self.assertTrue(out[10])                              # disagreement rows
        self.assertTrue(json.loads(Path(out[11]).read_text())["disagreements"])
        self.assertTrue(Path(out[12]).read_bytes().startswith(b"%PDF"))

    def test_app_sends_no_usage_statistics(self):
        # Gradio's statistics step also crashes at launch on this theme's font list.
        with mock.patch.dict(os.environ, {"GRADIO_ANALYTICS_ENABLED": "True"}):
            self.assertFalse(main.build().analytics_enabled)

    def test_working_files_stay_out_of_shared_temp_names(self):
        folder = Path(os.environ["GRADIO_TEMP_DIR"]).parent
        self.assertTrue(folder.name.startswith("labellens-"))
        self.assertEqual(folder.stat().st_mode & 0o077, 0)        # private to this user

    def test_consensus_toggle_and_dark_mode(self):
        out = main.audit(self.table, True, "dark")
        self.assertIn("Consensus subset", out[1])

    def test_empty_and_error_states(self):
        self.assertIn("No data loaded", main.audit(None, False, "light")[0])
        bad = ROOT / "tests/_bad.csv"
        bad.write_text("item_id,field\nx,y\n")
        try:
            t, message = main.load_table(str(bad), None)
        finally:
            bad.unlink()
        self.assertIsNone(t)
        self.assertIn("missing column", message)

    def test_anomalies_degrade_without_logprobs(self):
        t, _ = main.load_table(None, list(main.EXAMPLES)[1])
        status, _, _, queue, csv_path = main.anomalies(t, 4, 0.5, "light")
        self.assertIn("consensus only", status)
        self.assertTrue(Path(csv_path).is_file())
        self.assertIn("candidates for human review", status)

    def test_k_control_changes_classes(self):
        strict = main.anomalies(self.table, 5, 0.0, "light")
        loose = main.anomalies(self.table, 3, 0.0, "light")
        self.assertNotEqual(strict[1], loose[1])


class ServiceTest(unittest.TestCase):
    def test_request_matches_paper_wording(self):
        text = request_text()
        self.assertIn("Answer with one JSON object whose keys are exactly company, date, address, total.", text)
        self.assertIn(STYLES["shortest"], request_text("shortest"))

    def test_parse(self):
        fields, ok = parse('```json\n{"company": "KFC", "date": null, "total": "6.20"}\n```')
        self.assertTrue(ok)
        self.assertEqual(fields, {"company": "KFC", "date": None, "address": None, "total": "6.20"})
        self.assertEqual(parse("no json")[0], {f: None for f in FIELDS})


class DockerTest(unittest.TestCase):
    def allowed(self, ignore, path):
        """Docker allow-list semantics: the last matching pattern wins; '!' re-includes."""
        keep = True
        for line in (ROOT / "docker" / ignore).read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            negate = line.startswith("!")
            pattern = line[1:] if negate else line
            if fnmatch.fnmatch(path, pattern) or fnmatch.fnmatch(path, pattern.rstrip("*").rstrip("/") + "*"):
                keep = negate
        return keep

    def test_no_data_enters_the_images(self):
        for ignore in ("Dockerfile.audit.dockerignore", "Dockerfile.extract.dockerignore"):
            for path in ("runs/lsens/tables/twins.csv", "runs/rb/downloads/ReceiptBench_image_v1.zip",
                         "checks/twin-check/twin-check.html", ".venv/bin/python", "data/x.json"):
                self.assertFalse(self.allowed(ignore, path), f"{ignore} lets {path} in")
        self.assertTrue(self.allowed("Dockerfile.audit.dockerignore", "labellens/app/main.py"))
        self.assertTrue(self.allowed("Dockerfile.audit.dockerignore", "docs/results/lsens-analysis.json"))


if __name__ == "__main__":
    unittest.main()
