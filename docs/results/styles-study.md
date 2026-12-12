# Reading or labelling style? Results

Pre-set rules: [protocol-styles.md](../methodology/protocol-styles.md). Every label is a human annotation from the datasets; no label was judged by an AI. Models: qwen3vl-2b, internvl25-2b, smolvlm2-2b, qwen3vl-8b, llava-ov-7b.

**Verdict: the choice of human labels changes measured accuracy but does not reverse rankings.**

## Human labels of the same image (twins)

| Source / field | Twins | Labels agree % |
|---|---|---|
| coru/company | 259 | 79.5 |
| coru/date | 159 | 98.7 |
| coru/total | 152 | 97.4 |
| sroie/company | 105 | 76.2 |
| sroie/date | 105 | 93.3 |
| sroie/total | 105 | 97.1 |
| wildreceipt/company | 459 | 62.5 |
| wildreceipt/date | 493 | 95.5 |
| wildreceipt/total | 559 | 96.6 |

## Primary criteria

- **T1: passed.** share of model answers scored right under one human label set and wrong under the other, pooled over models and fields: 8.9 points, 99% interval [7.7, 10.2], 1005 twins.
- **T2: not passed.** 0 significant reversals among 30 model pairs.

## Twin accuracy by model (same answers, two human label sets)

| Source / model | Fields | Source labels % | ReceiptBench labels % | Either % | Valid % |
|---|---|---|---|---|---|
| coru/internvl25-2b | 570 | 71.4 | 71.1 | 74.4 | 93.0 |
| coru/llava-ov-7b | 570 | 71.4 | 71.8 | 74.7 | 100.0 |
| coru/qwen3vl-2b | 570 | 85.1 | 83.0 | 88.4 | 100.0 |
| coru/qwen3vl-8b | 570 | 82.8 | 82.8 | 87.4 | 100.0 |
| coru/smolvlm2-2b | 570 | 52.8 | 50.4 | 54.0 | 91.6 |
| sroie/internvl25-2b | 315 | 87.6 | 87.3 | 91.1 | 100.0 |
| sroie/llava-ov-7b | 315 | 75.9 | 79.4 | 81.0 | 100.0 |
| sroie/qwen3vl-2b | 315 | 83.5 | 83.5 | 87.6 | 100.0 |
| sroie/qwen3vl-8b | 315 | 90.8 | 88.6 | 94.6 | 100.0 |
| sroie/smolvlm2-2b | 315 | 54.6 | 53.3 | 56.5 | 100.0 |
| wildreceipt/internvl25-2b | 1511 | 81.3 | 83.9 | 87.8 | 98.2 |
| wildreceipt/llava-ov-7b | 1511 | 80.2 | 83.8 | 86.9 | 100.0 |
| wildreceipt/qwen3vl-2b | 1511 | 82.9 | 86.2 | 89.7 | 100.0 |
| wildreceipt/qwen3vl-8b | 1511 | 84.5 | 89.0 | 92.3 | 100.0 |
| wildreceipt/smolvlm2-2b | 1511 | 65.3 | 66.4 | 69.8 | 98.7 |

**rankings on coru twins:** source labels qwen3vl-2b > qwen3vl-8b > llava-ov-7b > internvl25-2b > smolvlm2-2b; ReceiptBench labels qwen3vl-2b > qwen3vl-8b > llava-ov-7b > internvl25-2b > smolvlm2-2b; Kendall tau 1.00.

**rankings on sroie twins:** source labels qwen3vl-8b > internvl25-2b > qwen3vl-2b > llava-ov-7b > smolvlm2-2b; ReceiptBench labels qwen3vl-8b > internvl25-2b > qwen3vl-2b > llava-ov-7b > smolvlm2-2b; Kendall tau 1.00.

**rankings on wildreceipt twins:** source labels qwen3vl-8b > qwen3vl-2b > internvl25-2b > llava-ov-7b > smolvlm2-2b; ReceiptBench labels qwen3vl-8b > qwen3vl-2b > internvl25-2b > llava-ov-7b > smolvlm2-2b; Kendall tau 1.00.

## Which annotators' style each model follows (fields where the two labels differ)

| Model | Fields | Source style only | ReceiptBench style only | Neither |
|---|---|---|---|---|
| qwen3vl-2b | 307 | 97 | 136 | 74 |
| internvl25-2b | 307 | 90 | 126 | 91 |
| smolvlm2-2b | 307 | 82 | 81 | 144 |
| qwen3vl-8b | 307 | 94 | 155 | 58 |
| llava-ov-7b | 307 | 69 | 136 | 102 |

## Variants on non-twin data (secondary)

| Set / request / model | Fields | Native % | Tolerant % | Valid % |
|---|---|---|---|---|

## Data

```
{
 "documents": {
  "cord": 100,
  "receiptbench": 300,
  "sroie": 126,
  "wildreceipt": 472
 },
 "fields_with_variants": {
  "receiptbench/date": 171,
  "wildreceipt/address": 255,
  "wildreceipt/company": 99
 },
 "labelled_fields": {
  "cord/total": 100,
  "receiptbench/company": 289,
  "receiptbench/date": 286,
  "receiptbench/total": 300,
  "sroie/address": 126,
  "sroie/company": 126,
  "sroie/date": 126,
  "sroie/total": 126,
  "wildreceipt/address": 366,
  "wildreceipt/company": 472,
  "wildreceipt/date": 380,
  "wildreceipt/total": 412
 },
 "receiptbench_skipped": {
  "near-duplicate of a known image": 733,
  "no usable label or image": 84,
  "unreadable image": 6
 },
 "twins": {
  "counts": {
   "receipts": 4611,
   "no twin": 1531,
   "twin of wildreceipt": 1470,
   "twin of coru": 1484,
   "twin of coru with a shared labelled field": 730,
   "twin of wildreceipt with a shared labelled field": 1308,
   "twin of sroie": 109,
   "twin of sroie with a shared labelled field": 108,
   "unreadable image": 17
  },
  "label agreement": {
   "coru/company/agree": 516,
   "coru/company/differ": 112,
   "coru/date/agree": 345,
   "coru/date/differ": 7,
   "coru/total/agree": 345,
   "coru/total/differ": 16,
   "sroie/company/agree": 83,
   "sroie/company/differ": 25,
   "sroie/date/agree": 101,
   "sroie/date/differ": 7,
   "sroie/total/agree": 105,
   "sroie/total/differ": 3,
   "wildreceipt/company/agree": 612,
   "wildreceipt/company/differ": 385,
   "wildreceipt/date/agree": 1040,
   "wildreceipt/date/differ": 48,
   "wildreceipt/total/agree": 1167,
   "wildreceipt/total/differ": 32
  },
  "rule": {
   "hash_bits": 6,
   "correlation": 0.95
  },
  "selected for models": {
   "wildreceipt": 600,
   "coru": 300,
   "sroie": 105
  },
  "distinct source images among all twins": 2756
 }
}
```

Limitations: twins exist only where ReceiptBench reused public images; rankings cover five models; two models run in 4-bit; variants are a lower bound on style effects.
