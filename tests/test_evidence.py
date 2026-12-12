import unittest

from PIL import Image
import torch

from trustdoc.evidence import alter_reference, answer_log_likelihood, matched_regions, visual_variants


class EvidenceTest(unittest.TestCase):
    def test_shifted_answer_scores(self):
        logits = torch.tensor([[[8., 1., 0.], [1., 4., 1.], [3., 1., 5.], [1., 2., 1.]]])
        ids = torch.tensor([[0, 0, 1, 2]])
        mask = torch.tensor([[False, False, True, True]])
        expected = (logits[0, 1].log_softmax(0)[1] + logits[0, 2].log_softmax(0)[2]) / 2
        torch.testing.assert_close(answer_log_likelihood(logits, ids, mask)[0], expected)

    def test_paired_reference_changes_only_one_field(self):
        original = [{"fields": {"total": "10.00", "date": "2023-02-13"}, "lines": ["TOTAL 10.00", "VAT 110.00"]}]
        modified, meta = alter_reference(original, "total", ["102.00", "23.99"])
        self.assertEqual(meta["new"], "23.99")
        self.assertEqual(modified[0]["lines"], ["TOTAL 23.99", "VAT 110.00"])
        self.assertEqual(modified[0]["fields"]["date"], "2023-02-13")
        self.assertEqual(original[0]["fields"]["total"], "10.00")

    def test_visual_control_uses_query_geometry(self):
        regions = [{"text": "Total 12.30", "box": [0, 50, 20, 60], "order": 0}]
        bounds, status = matched_regions("total", "12.30", regions, (80, 80))
        self.assertEqual(status, "OK")
        self.assertEqual(bounds[0], (0, 50, 20, 60))
        self.assertEqual(bounds[1], (0, 0, 20, 10))
        augmented = visual_variants(Image.new("RGB", (80, 80)), bounds)
        self.assertEqual(augmented["crop"].size, (20, 10))
        self.assertIsNone(matched_regions("company", "Example", regions, (80, 80))[0])
