# Calibrating written labelling rules: results

Pre-set rules: [protocol-calibration.md](../methodology/protocol-calibration.md). Exact match after normalisation, WildReceipt only. Candidate wordings were written by an AI assistant; no human label check.

**Verdict: calibration helps, rule training adds nothing.**

## Primary criteria

- **H1: passed.**
  - R-s1 calibrated vs R-s1 base: 74.8 vs 70.7, difference 4.0 points, 97.5% interval [2.7, 5.4], 487 documents
- **H2: not passed.**
  - S-s1 configuration chosen on the calibration set: standard
  - R-s1 calibrated vs S-s1 chosen: 74.8 vs 73.4, difference 1.3 points, 97.5% interval [-0.4, 3.0], 487 documents
  - R-s2 calibrated vs S-s2 chosen: 74.3 vs 73.2, difference 1.1 points, 97.5% interval [-0.3, 2.5], 487 documents

## Test accuracy (exact %)

| Model | Standard | Original card | Calibrated card | Configuration chosen on calibration set | Lines chosen (company, address, date, total) | Valid |
|---|---|---|---|---|---|---|
| frozen | 74.3 | 71.0 | 74.9 | standard | 2, 1, 0, 0 | 99.6 |
| R-s1 | 74.1 | 70.7 | 74.8 | standard | 0, 2, 0, 0 | 99.8 |
| S-s1 | 73.4 | 73.4 | 73.9 | standard | 0, 1, 0, 0 | 99.9 |
| R-s2 | 73.8 | 69.1 | 74.3 | standard+pp | 1, 1, 0, 0 | 99.7 |
| S-s2 | 73.2 | 72.1 | 72.7 | standard | 1, 2, 0, 0 | 99.7 |
| U-s1 | 73.9 | 70.1 | 74.2 | standard | 1, 1, 0, 0 | 99.8 |
| reference | 76.2 | 72.4 | 77.1 | calibrated | 0, 1, 0, 0 | 99.9 |

Line 0 is the original card line; the wordings are in `src/trustdoc/calib/method.py`.

## Secondary comparisons (95% intervals, no claim)

- frozen calibrated vs frozen standard: 74.9 vs 74.3, difference 0.6 points, 95.0% interval [-0.6, 1.7], 487 documents
- frozen calibrated vs frozen base: 74.9 vs 71.0, difference 3.9 points, 95.0% interval [2.6, 5.2], 487 documents
- reference calibrated vs reference standard: 77.1 vs 76.2, difference 0.8 points, 95.0% interval [-0.3, 2.0], 487 documents
- reference calibrated vs reference base: 77.1 vs 72.4, difference 4.7 points, 95.0% interval [3.5, 5.8], 487 documents
- reference calibrated vs R-s1 calibrated: 77.1 vs 74.8, difference 2.3 points, 95.0% interval [0.5, 4.1], 487 documents
- U-s1 calibrated vs R-s1 calibrated: 74.2 vs 74.8, difference -0.6 points, 95.0% interval [-1.9, 0.8], 487 documents
- R-s1 calibrated vs frozen calibrated: 74.8 vs 74.9, difference -0.1 points, 95.0% interval [-1.8, 1.5], 487 documents

## Per field on the test set (standard / original card / calibrated card)

- frozen: address 47.5 / 29.2 / 49.8; company 63.5 / 66.7 / 63.1; date 86.8 / 86.0 / 86.3; total 89.9 / 90.2 / 90.9
- R-s1: address 46.6 / 26.6 / 44.9; company 63.5 / 66.0 / 65.7; date 85.5 / 85.3 / 85.5; total 90.9 / 92.3 / 92.7
- S-s1: address 47.9 / 45.6 / 47.5; company 64.1 / 65.7 / 65.7; date 82.7 / 83.0 / 83.2; total 89.9 / 90.2 / 89.9
- R-s2: address 46.6 / 22.0 / 46.9; company 63.5 / 66.7 / 63.5; date 85.0 / 83.0 / 85.3; total 90.4 / 91.6 / 91.6
- S-s2: address 46.9 / 42.3 / 45.9; company 64.1 / 64.7 / 62.8; date 82.5 / 82.7 / 83.0; total 89.9 / 89.0 / 89.5
- U-s1: address 47.9 / 24.6 / 45.6; company 61.9 / 65.4 / 62.8; date 84.5 / 85.0 / 86.0; total 91.3 / 92.3 / 92.0
- reference: address 52.8 / 34.1 / 54.8; company 62.2 / 62.2 / 62.8; date 88.8 / 89.8 / 90.1; total 91.6 / 91.1 / 91.3

## Calibration checks

- frozen: calibrated card 72.5% on the calibration set against a per-field estimate of 73.1%; same card chosen with 10 documents 18.5%, 20 documents 21.5%, 50 documents 52.5%.
- R-s1: calibrated card 72.8% on the calibration set against a per-field estimate of 73.1%; same card chosen with 10 documents 12.0%, 20 documents 23.5%, 50 documents 17.0%.
- S-s1: calibrated card 72.8% on the calibration set against a per-field estimate of 72.8%; same card chosen with 10 documents 19.0%, 20 documents 27.5%, 50 documents 59.0%.
- R-s2: calibrated card 73.7% on the calibration set against a per-field estimate of 72.8%; same card chosen with 10 documents 3.5%, 20 documents 10.0%, 50 documents 22.0%.
- S-s2: calibrated card 74.1% on the calibration set against a per-field estimate of 74.1%; same card chosen with 10 documents 1.5%, 20 documents 11.0%, 50 documents 44.0%.
- U-s1: calibrated card 73.1% on the calibration set against a per-field estimate of 72.5%; same card chosen with 10 documents 2.5%, 20 documents 14.0%, 50 documents 33.5%.
- reference: calibrated card 75.9% on the calibration set against a per-field estimate of 75.6%; same card chosen with 10 documents 62.5%, 20 documents 66.0%, 50 documents 73.0%.

## Data

```
{
 "documents": {
  "calibration": 100,
  "test": 487
 },
 "labelled_fields": {
  "calibration/address": 77,
  "calibration/company": 76,
  "calibration/date": 79,
  "calibration/total": 84,
  "test/address": 305,
  "test/company": 312,
  "test/date": 394,
  "test/total": 427
 },
 "skipped": {
  "near-duplicate of a document used before": 68,
  "no usable label": 16
 }
}
```

Limitations: one source whose conventions were inspected before; candidates written after seeing earlier errors; no human label check; one trained model family.
