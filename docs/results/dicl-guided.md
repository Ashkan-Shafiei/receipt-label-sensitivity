# Follow-up 2: written field rules, higher resolution and an arithmetic check

Exploratory, frozen model, no examples ([rules, fixed before it ran](../methodology/protocol-guided.md)). Exact match is the primary score; the secondary score gives company and address partial credit.

## Choosing set: WildReceipt and CORU pools, never scored before

| Request / image budget | Fields | Exact | Secondary | address | company | date | total | Valid | Truncated | Seconds per request |
|---|---|---|---|---|---|---|---|---|---|---|
| current / standard | 1347 | 73.2 | 82.0 | 40.5 | 58.9 | 89.2 | 86.2 | 99.4 | 0.4 | 1.03 |
| current / high | 1347 | 75.9 | 84.1 | 42.1 | 62.6 | 92.0 | 88.6 | 99.6 | 0.2 | 1.50 |
| rules / standard | 1347 | 74.4 | 82.2 | 42.6 | 62.0 | 89.2 | 86.4 | 92.2 | 0.1 | 1.03 |
| rules / high | 1347 | 76.2 | 83.6 | 41.5 | 64.0 | 91.2 | 89.3 | 93.5 | 0.1 | 1.50 |

## Regression set: CORD and SROIE development

| Request / image budget | Fields | Exact | Secondary | address | company | date | total | Valid | Truncated | Seconds per request |
|---|---|---|---|---|---|---|---|---|---|---|
| current / standard | 350 | 86.3 | 92.8 | 73.0 | 77.8 | 92.1 | 92.5 | 100.0 | 0.0 | 1.13 |
| current / high | 350 | 90.0 | 95.3 | 77.8 | 81.0 | 95.2 | 96.3 | 100.0 | 0.0 | 1.81 |
| rules / standard | 350 | 84.9 | 91.2 | 68.3 | 74.6 | 92.1 | 92.5 | 100.0 | 0.0 | 1.13 |
| rules / high | 350 | 89.1 | 94.2 | 74.6 | 77.8 | 95.2 | 96.9 | 100.0 | 0.0 | 1.81 |

## Inspected set: WildReceipt and CORU evaluation (not independent)

| Request / image budget | Fields | Exact | Secondary | address | company | date | total | Valid | Truncated | Seconds per request |
|---|---|---|---|---|---|---|---|---|---|---|
| current / standard | 2562 | 75.6 | 84.0 | 54.6 | 62.9 | 90.8 | 86.3 | 100.0 | 0.0 | 1.01 |
| current / high | 2205 | 77.1 | 85.3 | 55.7 | 64.2 | 92.5 | 90.0 | 100.0 | 0.0 | 1.49 |
| rules / standard | 2562 | 76.7 | 84.7 | 51.6 | 66.2 | 91.1 | 87.4 | 96.5 | 0.0 | 1.01 |
| rules / high | 2205 | 77.8 | 85.9 | 51.9 | 66.8 | 92.3 | 92.0 | 95.9 | 0.0 | 1.49 |

## Decision (rule 1)

Candidate: rules / high. Adopted: **rules / high**. Reason: better on the choosing set and no regression.
Choosing set difference 3.0 points, 95% [1.3, 4.8].

Inspected set, adopted against the main study's setting: 75.1 → 77.8 exact, difference 2.6 points, 95% [1.4, 3.9]. This set was inspected before; treat it as an indication.

## Arithmetic check of the total (rule 4, `rules` request only)

| Set | Image budget | Totals | Checkable % | Flagged % | Wrong among flagged % | Wrong totals flagged % | Right when consistent % | Right overall % |
|---|---|---|---|---|---|---|---|---|
| choosing | standard | 448 | 96.4 | 23.4 | 34.3 | 59.0 | 94.2 | 86.4 |
| choosing | high | 448 | 95.8 | 20.3 | 29.7 | 56.2 | 96.2 | 89.3 |
| regression | standard | 161 | 98.8 | 10.6 | 23.5 | 33.3 | 95.8 | 92.5 |
| regression | high | 161 | 99.4 | 9.9 | 18.8 | 60.0 | 99.3 | 96.9 |
| inspected | standard | 812 | 97.3 | 24.6 | 30.5 | 59.8 | 93.6 | 87.4 |
| inspected | high | 652 | 96.3 | 20.1 | 22.1 | 55.8 | 95.8 | 92.0 |

Reproducibility (rule 5): the main study's setting gave the same normalised answer as the main study's frozen run in 98.7% of 2562 inspected fields.

No multiplicity correction. Labels are not audited; see `runs/dicl/review/label-audit.csv`.
