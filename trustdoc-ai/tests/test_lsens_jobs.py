import unittest

from trustdoc.lsens import config, teacher
from trustdoc.lsens.data import d3_turn, d3_twins
from trustdoc.styles.runner import user_turn


class ContinuationTest(unittest.TestCase):
    def test_span_covers_value_and_closing_quote(self):
        text, (start, end) = teacher.continuation("company", 'KFC "Main"')
        self.assertEqual(text[start:end], 'KFC \\"Main\\""')
        self.assertTrue(text.startswith('{"company": "'))

    def test_covered_tokens(self):
        offsets = [(0, 2), (2, 13), (13, 16), (16, 17)]
        self.assertEqual(teacher.covered(offsets, (13, 17)), [2, 3])
        self.assertEqual(teacher.covered(offsets, (12, 14)), [1, 2])

    def test_mean_logprob(self):
        self.assertAlmostEqual(teacher.mean_logprob([-1.0, -3.0, -5.0], [1, 2]), -4.0)
        self.assertIsNone(teacher.mean_logprob([-1.0], []))


class JobInputTest(unittest.TestCase):
    """Every image a GPU job opens must be an absolute, existing path: the job runs from an archived copy of the
    code in another folder (relative paths broke the first B1 job)."""

    def test_image_paths_are_absolute_and_exist(self):
        import json
        from pathlib import Path

        project = Path(__file__).resolve().parents[1]
        for name in ("runs/lsens/data/nontwins.jsonl", "runs/styles/data/twins.jsonl"):
            path = project / name
            if not path.is_file():
                self.skipTest(f"{name} not present")
            for row in map(json.loads, path.read_text().splitlines()):
                self.assertTrue(Path(row["image"]).is_absolute(), row["image"])
                self.assertTrue(Path(row["image"]).is_file(), row["image"])


class D3Test(unittest.TestCase):
    def test_turn_differs_from_styles_turn_only_in_description(self):
        standard = user_turn(["company"], None)
        for name, description in config()["d3_prompts"].items():
            turn = d3_turn(description)
            self.assertIn(description, turn)
            self.assertEqual(turn.replace(description, "X"), standard.replace(
                "the name of the business that issued the document", "X"), name)

    def test_set_excludes_identical_names(self):
        twins = [
            {"shared": ["company"], "source": "coru", "source_fields": {"company": "KFC"}, "rb_fields": {"company": "kfc"}},
            {"shared": ["company"], "source": "coru", "source_fields": {"company": "KFC"},
             "rb_fields": {"company": "KFC Maadi"}},
            {"shared": ["company"], "source": "coru", "source_fields": {"company": "KFC"},
             "rb_fields": {"company": "Pizza Hut"}},
        ]
        self.assertEqual(len(d3_twins(twins)), 1)


if __name__ == "__main__":
    unittest.main()
