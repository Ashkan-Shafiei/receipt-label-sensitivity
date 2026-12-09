# Training a reader to follow written labelling rules: results

Pre-set rules: [protocol-conventions.md](../methodology/protocol-conventions.md). Exact match after normalisation. Rule cards and the audit behind them were written by an AI assistant, not a person.

**Verdict: rule following on synthetic pages only.**

## Gate (frozen model, 100 synthetic development pages)

Switch fields followed: trained options 17.3%, novel options 27.7% (training is skipped if both are at least 90.0%). Valid output 100.0%. Training ran.

## Primary criteria

- **1. Novel rules on synthetic pages: passed.**
  - R-s1 vs frozen: 48.4 vs 31.4: difference 17.0 points, 98.33% interval [10.4, 23.7], 300 documents, 440 fields
  - R-s1 vs S-s1: 48.4 vs 5.7: difference 42.7 points, 98.33% interval [36.7, 48.8], 300 documents, 440 fields
  - R-s2 vs S-s2: 51.8 vs 1.8: difference 50.0 points, 98.33% interval [43.8, 56.3], 300 documents, 440 fields
- **2. Fresh real documents: not passed.**
  - S-s1 configuration chosen on the choosing set: standard
  - R-s1 card vs S-s1 chosen: 70.0 vs 73.8: difference -3.8 points, 98.33% interval [-5.8, -1.8], 520 documents, 1495 fields
  - choosing set accuracy of S-s1: standard 74.3%, standard+pp 74.3%, card 74.1%
- **3. No harm on CORD and SROIE: passed.**
  - R-s1 card vs S-s1 standard: 91.6 vs 91.1: difference 0.5 points, 95.00% interval [-0.8, 1.8], 424 documents, 802 fields

## Every model

| Model | Novel switch | Trained switch | No-op fields | Format options | Content options | Standard (synthetic) | Fresh standard | Fresh card | Regression standard | Regression card | Valid |
|---|---|---|---|---|---|---|---|---|---|---|---|
| frozen | 31.4 | 13.3 | 94.2 | 18.0 | 20.3 | 94.9 | 73.6 | 69.8 | 87.5 | 87.5 | 99.9 |
| R-s1 | 48.4 | 91.3 | 99.2 | 87.6 | 69.4 | 97.0 | 74.3 | 70.0 | 91.0 | 91.6 | 99.9 |
| S-s1 | 5.7 | 1.4 | 99.2 | 1.7 | 4.0 | 99.6 | 73.8 | 73.2 | 91.1 | 91.1 | 100.0 |
| R-s2 | 51.8 | 89.7 | 98.6 | 85.3 | 71.3 | 96.9 | 74.4 | 69.3 | 90.3 | 91.3 | 99.9 |
| S-s2 | 1.8 | 2.3 | 98.9 | 0.8 | 3.7 | 99.2 | 73.3 | 72.0 | 91.0 | 90.8 | 99.9 |
| U-s1 | 52.3 | 93.5 | 98.5 | 89.7 | 71.7 | 97.2 | 75.1 | 70.7 | 91.5 | 92.0 | 99.9 |
| reference | 85.7 | 92.4 | 96.6 | 94.6 | 86.0 | – | – | 74.7 | – | – | 100.0 |

## Secondary analyses (no claim)

- S-s1 standard answers converted with the rule known: novel switch 35.2%, trained switch 44.6%.
- R-s1 vs S-s1 + converter, novel: 48.4 vs 35.2: difference 13.2 points, 95.00% interval [7.1, 19.2], 300 documents, 440 fields.
- shortcut check (no-op fields, R-s1 vs S-s1): 99.2 vs 99.2: difference 0.0 points, 95.00% interval [-0.9, 0.9], 300 documents, 1103 fields.
- pairing (R-s1 vs U-s1), novel: 48.4 vs 52.3: difference -3.9 points, 95.00% interval [-7.4, -0.2], 300 documents, 440 fields.
- pairing (R-s1 vs U-s1), fresh card: 70.0 vs 70.7: difference -0.7 points, 95.00% interval [-1.8, 0.4], 520 documents, 1495 fields.

**frozen, switch accuracy by option:** address=city 58.5%, address=street 0.6%, address=with-phone 0.0%, company=bare 2.6%, company=legal 33.3%, company=legal-bare 1.1%, date=iso 9.7%, date=short 15.4%, date=us 38.0%, total=bill 48.2%, total=pre-tax 11.5%

**R-s1, switch accuracy by option:** address=city 43.8%, address=street 99.4%, address=with-phone 53.1%, company=bare 100.0%, company=legal 100.0%, company=legal-bare 3.2%, date=iso 97.8%, date=short 95.9%, date=us 60.6%, total=bill 95.3%, total=pre-tax 89.7%

**S-s1, switch accuracy by option:** address=city 10.0%, address=street 0.0%, address=with-phone 0.0%, company=bare 0.0%, company=legal 8.9%, company=legal-bare 0.0%, date=iso 0.0%, date=short 0.0%, date=us 6.6%, total=bill 8.2%, total=pre-tax 3.8%

**R-s2, switch accuracy by option:** address=city 46.9%, address=street 99.4%, address=with-phone 55.4%, company=bare 100.0%, company=legal 100.0%, company=legal-bare 25.3%, date=iso 97.0%, date=short 93.5%, date=us 55.5%, total=bill 83.5%, total=pre-tax 85.9%

**S-s2, switch accuracy by option:** address=city 2.3%, address=street 0.0%, address=with-phone 0.0%, company=bare 1.3%, company=legal 14.4%, company=legal-bare 0.0%, date=iso 0.0%, date=short 0.0%, date=us 2.2%, total=bill 12.9%, total=pre-tax 2.6%

**U-s1, switch accuracy by option:** address=city 44.6%, address=street 99.4%, address=with-phone 66.9%, company=bare 100.0%, company=legal 100.0%, company=legal-bare 12.6%, date=iso 97.0%, date=short 95.9%, date=us 69.3%, total=bill 89.4%, total=pre-tax 83.3%

**reference, switch accuracy by option:** address=city 99.2%, address=street 100.0%, address=with-phone 92.3%, company=bare 94.8%, company=legal 57.8%, company=legal-bare 44.2%, date=iso 100.0%, date=short 89.3%, date=us 95.6%, total=bill 95.3%, total=pre-tax 96.2%

## Training

| Arm | Steps | Answers | Hours | Peak memory GiB | Novel options seen |
|---|---|---|---|---|---|
| R-s1 | 608 | 5044 | 0.84 | 4.6 | 0 |
| S-s1 | 631 | 5044 | 0.84 | 4.5 | 0 |
| R-s2 | 607 | 5044 | 0.84 | 4.6 | 0 |
| S-s2 | 631 | 5044 | 0.84 | 4.5 | 0 |
| U-s1 | 631 | 5044 | 0.86 | 4.5 | 0 |

## Data

```
{
 "documents": {
  "cord/regression": 298,
  "cord/train": 362,
  "coru/choosing": 195,
  "coru/fresh": 120,
  "fatura/train": 300,
  "sroie/regression": 126,
  "sroie/train": 260,
  "synth/synth-dev": 100,
  "synth/synth-eval": 300,
  "synth/train": 1600,
  "wildreceipt/choosing": 296,
  "wildreceipt/fresh": 400
 },
 "novel_fields": {
  "address": 174,
  "company": 128,
  "date": 179,
  "total": 107
 },
 "skipped": {
  "coru": {
   "near-duplicate of a document used before": 10,
   "no total": 536,
   "unreadable": 4
  },
  "wildreceipt": {
   "near-duplicate of a document used before": 26,
   "no usable label": 12
  }
 },
 "switch_fields": {
  "novel": {
   "address": 307,
   "company": 213,
   "date": 321,
   "total": 150
  },
  "trained": {
   "address": 261,
   "company": 140,
   "date": 274,
   "total": 75
  }
 }
}
```

Limitations: fresh documents come from sources inspected before; one trained model family; synthetic conventions simplify real ones; rule cards written by an AI assistant; no human label check.
