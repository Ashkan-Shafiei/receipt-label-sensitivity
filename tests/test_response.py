import unittest

from trustdoc.response import amount_normalizer, read_response, with_fallback

FIELDS = ("company", "date", "address", "total")
GOOD = '{"company": "A SDN BHD", "date": "2018-03-22", "address": "1 JALAN", "total": "9.00"}'


class ResponseContractTests(unittest.TestCase):
    def test_numeric_total_is_recovered_and_does_not_erase_other_fields(self):
        response = read_response('```json\n{"company": "A", "date": null, "address": "x", "total": 79.50}\n```', FIELDS)
        self.assertTrue(response.valid)
        self.assertFalse(response.strict_valid)
        self.assertEqual(response.recoveries, ("markdown_fence", "number_to_string"))
        self.assertEqual((response.values["total"], response.normalized["total"]), ("79.50", "79.5"))
        self.assertEqual(response.values["company"], "A")

    def test_one_badly_typed_field_keeps_the_rest(self):
        response = read_response('{"company": "A", "date": [1], "address": "", "total": "2"}', FIELDS)
        self.assertEqual(response.failures, ("invalid_type",))
        self.assertEqual((response.values["company"], response.values["date"], response.values["total"]), ("A", None, "2"))

    def test_observed_failure_classes_are_named(self):
        cases = {
            "": ("empty",),
            '```json\n{"requested_fields": ["total_amount"]}\n```': ("prompt_copy", "missing_field", "extra_field"),
            '{"company": "COMPANY_NAME", "date": "1", "address": "a", "total": "2"}': ("placeholder_value",),
            '{"company": "c", "date": "d", "address": "a", "total": "2", "lines": []}': ("extra_field",),
            '{"company": "c"': ("malformed_json",),
            '["c"]': ("not_object",),
            '{"company": "c", "company": "d"}': ("malformed_json",),
            '{"total": NaN}': ("malformed_json",),
        }
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                self.assertEqual(read_response(raw, FIELDS).failures, expected)
        truncated = read_response('{"other_document_examples": [', FIELDS, truncated=True)
        self.assertEqual(truncated.failures, ("truncated", "prompt_copy"))
        self.assertTrue(read_response(GOOD, FIELDS).strict_valid)

    def test_fallback_replaces_only_unusable_fields(self):
        base = read_response(GOOD, FIELDS)
        candidate = read_response('{"company": "B", "date": "ADDRESS", "address": null, "total": "abc"}', FIELDS)
        chosen = with_fallback(candidate, base)
        self.assertEqual(chosen["fallback_fields"], ["date", "total"])
        self.assertEqual((chosen["values"]["company"], chosen["values"]["address"], chosen["values"]["total"]),
                         ("B", None, "9.00"))

    def test_amount_profile_normalizer(self):
        response = read_response('{"total_amount": "Rp 59.500"}', ("total_amount",),
                                 normalizer=amount_normalizer("cord-id-mixed"))
        self.assertEqual(response.normalized["total_amount"], "59500")

class UnclosedFenceTests(unittest.TestCase):
    def test_generation_stopped_at_the_brace_leaves_a_readable_answer(self):
        response = read_response('```json\n{"total": "9.00"}\n', ("total",))
        self.assertTrue(response.valid)
        self.assertEqual(response.values["total"], "9.00")
        self.assertIn("markdown_fence", response.recoveries)

    def test_an_incomplete_object_is_still_invalid(self):
        self.assertFalse(read_response('```json\n{"total": "9.0', ("total",)).valid)


if __name__ == "__main__":
    unittest.main()
