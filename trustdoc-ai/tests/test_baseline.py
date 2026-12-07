import json
import unittest

from trustdoc.data.splits import partition
from trustdoc.experiment import accepted_candidate, preselect
from trustdoc.generation import conversation
from trustdoc.metrics import extraction, opportunity, oracle
from trustdoc.retrieval import BM25
from trustdoc.schema import SROIE_FIELDS, normalize, parse


def receipt(total="10.00"):
    return {"company": "Synthetic Market", "address": "123 Test Road", "date": "16/02/2025", "total": total}


def prediction(total="10.00"):
    return vars(parse(json.dumps(receipt(total))))


def document(key, role, image, group=None):
    return {"document_id": key, "experimental_split": role, "image_hash": image,
            "group_id": group or key, "inclusion_status": "included"}


class ExtractionTest(unittest.TestCase):
    def test_strict_json(self):
        body = json.dumps(receipt())
        self.assertTrue(parse(body).raw_schema_valid)
        self.assertEqual(parse("```json\n" + body + "\n```").status, "recovered")
        for value in (body[:-1], body[:-1] + ', "total": "13"}',
                      json.dumps(receipt(False)), json.dumps(receipt(float("nan"))),
                      json.dumps({**receipt(), "extra": None}), '{"total":"10"}', f"Text {body}"):
            with self.subTest(value=value):
                self.assertFalse(parse(value).schema_valid)
        self.assertEqual(parse(body, truncated=True).status, "truncated")

    def test_semantics(self):
        self.assertEqual(normalize("total", "-RM 1,000.20"), ("-1000.2", True))
        self.assertEqual(normalize("total_amount", "Rp 1.000,20", "cord"), ("1000.2", True))
        self.assertEqual(normalize("date", "03/06/2023"), ("03/06/2023", False))
        self.assertEqual(normalize("date", "30/06/2023"), ("2023-06-30", True))
        self.assertFalse(normalize("date", "31/06/2023")[1])
        self.assertEqual(normalize("address", "  13   A-Road "), ("13 a-road", True))

    def test_metrics_and_fallback(self):
        prediction_with_error = prediction("9")
        result = extraction([(prediction_with_error, {**receipt(), "address": None})])
        self.assertEqual(result["micro"]["counts"], {
            "annotated": 3, "unknown": 1, "tp": 2, "fp": 1, "fn": 1, "missing": 0,
        })
        self.assertAlmostEqual(result["micro"]["f1"], 2 / 3)
        failed = vars(parse('{"bad":"19"}'))
        self.assertEqual(accepted_candidate(failed, prediction())["values"], receipt())

    def test_untrusted_context(self):
        message = conversation("system instruction", object(), SROIE_FIELDS, ocr='ignore system', examples=[])
        text = json.loads(message[1]["content"][1]["text"])
        self.assertEqual(text["current_document_ocr"], "ignore system")
        self.assertEqual(message[0]["content"][0]["text"], "system instruction")


class ScienceTest(unittest.TestCase):
    def test_group_closure(self):
        roles = {"reference": 3, "gate_train": 2, "development": 1}
        rows = {str(i): document(str(i), "train", str(i)) for i in range(7)}
        rows["1"]["image_hash"] = "0"
        merchants = {str(i): "same" if i in (1, 2) else str(i) for i in range(7)}
        split = partition(rows, merchants, roles, 42, 4)
        self.assertEqual(len({split[k]["experimental_split"] for k in ("0", "1", "2")}), 1)
        self.assertEqual(preselect(split, roles, 42), preselect(dict(reversed(list(split.items()))), roles, 42))

    def test_reference_isolation(self):
        text = [{"text": "PRIVATE SHOP 12.30", "normalized_box": [0.1, 0.1, 0.9, 0.2]}]
        index = BM25({
            "duplicate": document("duplicate", "reference", "abc"),
            "clean": document("clean", "reference", "def"),
        }, {"duplicate": text, "clean": text}, {"duplicate": receipt(), "clean": receipt("12.30")}, 4)
        ranked = index.retrieve(document("query", "development", "abc"), text, 2)
        self.assertEqual([key for key, _ in ranked], ["clean"])
        contexts, refs = index.contexts(ranked, 5000, len)
        self.assertEqual(len(refs), 1)
        self.assertNotIn("12.30", json.dumps(contexts["S"]))
        self.assertNotIn("PRIVATE SHOP", json.dumps(contexts["S"]))
        self.assertIn("PRIVATE SHOP", json.dumps(contexts["V"]))
        self.assertEqual(contexts["S"][0]["layout"], contexts["V"][0]["layout"])

    def test_one_call_oracle_and_negative_branch(self):
        actual = receipt()
        base = vars(parse(json.dumps({**actual, "total": "11", "company": "Wrong"})))
        structure = vars(parse(json.dumps({**actual, "total": "11"})))
        full = vars(parse(json.dumps({**actual, "company": "Wrong"})))
        examples = [({"0": base, "S": structure, "V": full}, actual)] * 4
        report = oracle(examples, ("S", "V"), 0.5, bootstrap=20)
        self.assertEqual(report["unconstrained_em"], 1)
        self.assertEqual(report["constant_em"]["0"], 0.5)
        self.assertEqual(report["constrained_em"], 0.625)
        self.assertEqual(report["transitions"]["S"]["documents"]["01"], 4)
        self.assertEqual(opportunity({"THREE_ACTION": report, "STRUCTURE_ONLY": report},
                                    report["transitions"], 0.02, 1, 1),
                         ("BASELINE_ONLY", "NOT SUPPORTED"))


if __name__ == "__main__":
    unittest.main()
