# ReceiptBench overlap and two human label sets of the same receipts

No model is involved. Rule: difference hash within 6 bits and 48×64 grey-thumbnail correlation ≥ 0.95 ([protocol-styles.md](../methodology/protocol-styles.md), amendment 1). ReceiptBench is `T0rl/ReceiptBench` revision `2e20fb6c`; only shop and restaurant receipts were checked.

## Overlap

Of 4611 ReceiptBench shop and restaurant receipts, 1470 are images of WildReceipt, 1484 of CORU and 109 of SROIE; 1531 matched none of them, 17 could not be read. The matched receipts come from 2756 distinct source images, so ReceiptBench also repeats some images.

## Agreement of the two human label sets

| Source | Field | Twins | Agree % | Kinds of disagreement |
|---|---|---|---|---|
| coru | company | 628 | 82.2 | one name contains the other 69, different name 43 |
| coru | date | 352 | 98.0 | different date 4, same date, written differently 3 |
| coru | total | 361 | 95.6 | different amount 10, amounts within 1% 6 |
| sroie | company | 108 | 76.9 | different name 14, one name contains the other 11 |
| sroie | date | 108 | 93.5 | different date 7 |
| sroie | total | 108 | 97.2 | different amount 1, amounts within 1% 1, amount not comparable 1 |
| wildreceipt | company | 997 | 61.4 | one name contains the other 240, different name 145 |
| wildreceipt | date | 1088 | 95.6 | different date 46, same date, written differently 2 |
| wildreceipt | total | 1199 | 97.3 | amounts within 1% 17, different amount 15 |

Agreement uses the earlier normalisation (case, spacing and punctuation ignored; amounts as numbers; dates by their printed number groups). Disagreements include labelling choices and annotation mistakes in either set; the kinds are assigned by rule, not judged.
