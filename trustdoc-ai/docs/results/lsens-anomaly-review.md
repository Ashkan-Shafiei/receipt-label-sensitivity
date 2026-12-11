# Human review of anomaly candidates (A1, T4)

Reviewer: the author. Score mode: consensus + confidence + label likelihood. Reviewed 200, unsure 44, unanswered 0. 100 items per half give wide intervals.

## Precision per score quartile

| Quartile | Decided | Confirmed | Share % | Wilson 95% |
|---|---|---|---|---|
| 1 | 22 | 3 | 13.6 | [4.7, 33.3] |
| 2 | 35 | 10 | 28.6 | [16.3, 45.1] |
| 3 | 49 | 28 | 57.1 | [43.3, 70.0] |
| 4 | 50 | 46 | 92.0 | [81.2, 96.8] |

**T4: passed** (top quartile Wilson 95% lower bound > 50% and above the bottom quartile's interval).

## Calibrated threshold

Threshold 0.531 (calibration: 33 of 39, one-sided 95% lower bound 71.9%). Test half: precision 78.4% [62.8, 88.6] on 37 flagged; coverage 36.0% of all fields.

## Discrimination (inverse-probability weighted)

| Ranking | AUROC [95%] | AUPRC [95%] |
|---|---|---|
| score | 0.82 [0.76, 0.89] | 0.81 [0.72, 0.90] |
| IsolationForest | 0.82 [0.75, 0.88] | 0.86 [0.80, 0.91] |
| any model disagrees | 0.40 [0.31, 0.48] | 0.55 [0.47, 0.63] |
| combined (S1+S2+S3) | 0.82 [0.76, 0.89] | 0.81 [0.72, 0.90] |
| consensus + confidence (S1+S2) | 0.51 [0.47, 0.54] | 0.57 [0.50, 0.63] |
| label likelihood only (S3) | 0.83 [0.77, 0.89] | 0.86 [0.79, 0.92] |
| majority only (S1) | 0.50 [0.47, 0.54] | 0.56 [0.49, 0.63] |
| plausibility rules (S5) | 0.52 [0.50, 0.54] | 0.57 [0.51, 0.63] |
| random | 0.49 [0.40, 0.58] | 0.56 [0.47, 0.66] |

## Post hoc: where the confirmed problems are (not pre-registered)

post hoc, not pre-registered; unweighted shares of the reviewed sample.

| Group | Decided | Confirmed | Share % | Wilson 95% |
|---|---|---|---|---|
| labels agree | 136 | 67 | 49.3 | [41.0, 57.6] |
| labels differ | 20 | 20 | 100.0 | [83.9, 100.0] |
| clean | 106 | 54 | 50.9 | [41.6, 60.3] |
| hard or ambiguous | 38 | 22 | 57.9 | [42.2, 72.1] |
| style conflict | 10 | 10 | 100.0 | [72.2, 100.0] |
| suspected label error | 2 | 1 | 50.0 | [9.5, 90.5] |

Answers when the labels agree: {'genuinely ambiguous': 5, 'label error in set A': 31, 'label error in set B': 31, 'labels fine, model answers wrong': 69, 'unsure': 44}.
Answers when the labels differ: {'both wrong': 3, 'label error in set A': 13, 'label error in set B': 4}.
AUROC of 'the two labels differ' alone: 0.61.
AUROC of the score among fields whose labels agree: 0.81.
Of the 307 fields whose two labels differ, 261 are at or above the threshold.
When the two labels are identical, "label error in set A" and "label error in set B" mean the same thing (the shared label is wrong); "both wrong" is the matching answer. Both count as confirmed problems in T4, but no per-set error rate is reported.

## Consequences

Without the 863 flagged fields: T1 2.5 points [1.5, 3.4]; T2 0 significant reversals; Kendall tau-b per source coru 1.00, sroie 0.95, wildreceipt 1.00. Primary STYLES results unchanged.
