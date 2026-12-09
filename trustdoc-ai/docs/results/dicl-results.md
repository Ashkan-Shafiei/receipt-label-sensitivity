# Qwen study: results

## Data
| Dataset and split | Documents |
|---|---|
| cord/development | 98 |
| cord/pool | 150 |
| cord/replication | 200 |
| cord/train | 362 |
| coru/evaluation | 400 |
| coru/pool | 195 |
| fatura/development | 60 |
| fatura/evaluation | 300 |
| fatura/pool | 200 |
| fatura/train | 300 |
| sroie/development | 63 |
| sroie/pool | 200 |
| sroie/replication | 63 |
| sroie/train | 260 |
| synth/development | 200 |
| synth/evaluation | 600 |
| synth/pool | 200 |
| synth/train | 1200 |
| wildreceipt/evaluation | 472 |
| wildreceipt/pool | 296 |
Skipped while preparing: {"cord:near duplicate of an evaluated document": 21, "coru:near duplicate of an evaluated document": 5, "coru:no total": 449, "coru:unreadable": 4, "wildreceipt:no usable label": 4}

## Copying diagnosis (frozen model, development)
| Condition | Fields | Valid % | Exact % | Copy events | Copy % | Changed vs full % |
|---|---|---|---|---|---|---|
| none | 851 | 100.0 | 92.4 | 0/0 | – | 3.9 |
| full | 851 | 100.0 | 92.0 | 1/847 | 0.12 | 0.0 |
| structure | 851 | 100.0 | 92.1 | 0/0 | – | 3.1 |
| random | 851 | 100.0 | 92.2 | 0/849 | 0.00 | 1.4 |
| conflict | 851 | 100.0 | 91.8 | 0/851 | 0.00 | 2.0 |
| match | 851 | 100.0 | 95.7 | 0/0 | – | 5.3 |
| shuffled | 851 | 100.0 | 91.8 | 0/848 | 0.00 | 1.5 |
| irrelevant | 851 | 100.0 | 91.8 | 0/848 | 0.00 | 1.5 |
| authority | 851 | 100.0 | 92.0 | 1/847 | 0.12 | 1.6 |

**Problem gate:** NOT passed — conflict copy rate 0.00% with 0 events (rule: at least 3% and 15 events).

## Training
| Run | Steps | Supervised passes | Hours | Peak GiB | Adapter MiB | Trainable parameters | Last logged losses |
|---|---|---|---|---|---|---|---|
| E4-s1 | 571 | 4566 | 0.82 | 4.5 | 66.6 | 17432576 | supervised 0.005 |
| E5-s1 | 571 | 4566 | 0.95 | 4.6 | 66.6 | 17432576 | supervised 0.006 |
| E6-s1 | 992 | 8488 | 1.68 | 5.0 | 66.6 | 17432576 | supervised 0.001 |
| E6-s2 | 995 | 8488 | 1.67 | 5.0 | 66.6 | 17432576 | supervised 0.008 |
| E6-s3 | 1004 | 8488 | 1.68 | 5.0 | 66.6 | 17432576 | supervised 0.001 |

## Development (used for gates and choices)
| Model | Condition | Seeds | Exact % (seed range) | F1 % | Whole document % | CER % | Copy % | Valid % |
|---|---|---|---|---|---|---|---|---|
| Frozen (E0–E3) | none | 1 | 92.4 | 92.4 | 84.7 | 11.1 | – | 100.0 |
| Frozen (E0–E3) | full | 1 | 92.0 | 92.0 | 84.7 | 9.7 | 0.12 | 100.0 |
| Frozen (E0–E3) | structure | 1 | 92.1 | 92.1 | 85.0 | 10.9 | – | 100.0 |
| Frozen (E0–E3) | random | 1 | 92.2 | 92.2 | 85.0 | 9.3 | 0.00 | 100.0 |
| Frozen (E0–E3) | conflict | 1 | 91.8 | 91.8 | 83.8 | 7.7 | 0.00 | 100.0 |
| Frozen (E0–E3) | authority | 1 | 92.0 | 92.0 | 84.1 | 9.9 | 0.12 | 100.0 |
| E4 LoRA, no demonstration | none | 1 | 95.9 | 95.9 | 91.9 | 0.9 | – | 100.0 |
| E4 LoRA, no demonstration | full | 1 | 96.1 | 96.1 | 92.8 | 1.0 | 0.12 | 100.0 |
| E4 LoRA, no demonstration | conflict | 1 | 95.5 | 95.5 | 91.3 | 1.1 | 0.00 | 100.0 |
| E5 LoRA, retrieved | none | 1 | 96.5 | 96.5 | 93.1 | 1.0 | – | 100.0 |
| E5 LoRA, retrieved | full | 1 | 96.7 | 96.7 | 94.1 | 0.8 | 0.12 | 100.0 |
| E5 LoRA, retrieved | conflict | 1 | 96.1 | 96.1 | 92.5 | 1.0 | 0.00 | 100.0 |
| E6 counterfactual data | none | 3 | 96.5 (96.1–96.8) | 96.5 | 93.6 | 1.1 | – | 100.0 |
| E6 counterfactual data | full | 3 | 96.1 (95.4–96.5) | 96.1 | 92.7 | 1.2 | 0.12 | 100.0 |
| E6 counterfactual data | conflict | 3 | 96.5 (96.4–96.6) | 96.5 | 93.6 | 1.0 | 0.00 | 100.0 |

## Independent real documents (WildReceipt, CORU)
| Model | Condition | Seeds | Exact % (seed range) | F1 % | Whole document % | CER % | Copy % | Valid % |
|---|---|---|---|---|---|---|---|---|
| Frozen (E0–E3) | none | 1 | 75.3 | 75.3 | 44.6 | 15.7 | – | 99.9 |
| Frozen (E0–E3) | full | 1 | 75.6 | 75.6 | 45.6 | 15.8 | 0.38 | 99.9 |
| Frozen (E0–E3) | structure | 1 | 75.3 | 75.4 | 45.6 | 15.9 | – | 99.8 |
| Frozen (E0–E3) | random | 1 | 75.6 | 75.7 | 46.4 | 15.7 | 0.00 | 99.9 |
| Frozen (E0–E3) | conflict | 1 | 75.0 | 75.0 | 44.6 | 14.7 | 0.16 | 99.9 |
| Frozen (E0–E3) | authority | 1 | 75.7 | 75.7 | 45.9 | 15.7 | 0.29 | 100.0 |
| E4 LoRA, no demonstration | none | 1 | 74.9 | 74.9 | 45.9 | 15.2 | – | 99.9 |
| E4 LoRA, no demonstration | full | 1 | 75.5 | 75.5 | 46.8 | 14.6 | 0.33 | 99.9 |
| E4 LoRA, no demonstration | random | 1 | 75.3 | 75.3 | 46.1 | 14.7 | 0.09 | 99.8 |
| E4 LoRA, no demonstration | conflict | 1 | 75.6 | 75.6 | 47.1 | 14.1 | 0.20 | 99.9 |
| E5 LoRA, retrieved | none | 1 | 75.1 | 75.1 | 46.1 | 14.8 | – | 100.0 |
| E5 LoRA, retrieved | full | 1 | 75.3 | 75.4 | 46.1 | 15.1 | 0.38 | 99.9 |
| E5 LoRA, retrieved | random | 1 | 74.1 | 74.2 | 44.5 | 15.8 | 0.17 | 99.8 |
| E5 LoRA, retrieved | conflict | 1 | 75.0 | 75.0 | 45.6 | 14.6 | 0.08 | 99.9 |
| E6 counterfactual data | none | 3 | 75.7 (74.9–76.5) | 75.7 | 46.5 | 13.8 | – | 99.9 |
| E6 counterfactual data | full | 3 | 76.0 (75.1–76.9) | 76.0 | 46.9 | 13.8 | 0.33 | 99.8 |
| E6 counterfactual data | random | 3 | 75.8 (74.9–76.8) | 75.8 | 47.1 | 13.8 | 0.10 | 99.9 |
| E6 counterfactual data | conflict | 3 | 76.0 (75.4–76.6) | 76.0 | 46.7 | 12.6 | 0.08 | 100.0 |

## Unseen invoice templates (FATURA, synthetic)
| Model | Condition | Seeds | Exact % (seed range) | F1 % | Whole document % | CER % | Copy % | Valid % |
|---|---|---|---|---|---|---|---|---|
| Frozen (E0–E3) | none | 1 | 99.7 | 99.7 | 99.3 | 17.0 | – | 100.0 |
| Frozen (E0–E3) | full | 1 | 98.4 | 98.4 | 97.0 | 6.8 | 0.00 | 100.0 |
| Frozen (E0–E3) | conflict | 1 | 99.0 | 99.0 | 98.0 | 2.8 | 0.00 | 100.0 |
| E4 LoRA, no demonstration | none | 1 | 99.5 | 99.5 | 99.0 | 0.3 | – | 100.0 |
| E4 LoRA, no demonstration | full | 1 | 97.4 | 97.4 | 95.0 | 1.6 | 0.00 | 100.0 |
| E4 LoRA, no demonstration | conflict | 1 | 98.4 | 98.4 | 97.0 | 0.8 | 0.00 | 100.0 |
| E5 LoRA, retrieved | none | 1 | 99.3 | 99.3 | 98.7 | 0.4 | – | 100.0 |
| E5 LoRA, retrieved | full | 1 | 99.0 | 99.0 | 98.0 | 0.7 | 0.00 | 100.0 |
| E5 LoRA, retrieved | conflict | 1 | 98.8 | 98.8 | 97.7 | 0.7 | 0.00 | 100.0 |
| E6 counterfactual data | none | 3 | 99.7 (99.5–99.8) | 99.7 | 99.3 | 0.4 | – | 100.0 |
| E6 counterfactual data | full | 3 | 99.5 (98.8–99.8) | 99.5 | 99.0 | 0.6 | 0.00 | 100.0 |
| E6 counterfactual data | conflict | 3 | 99.5 (98.6–100.0) | 99.5 | 99.0 | 0.3 | 0.00 | 100.0 |

## Rendered receipts with unseen layouts (synthetic)
| Model | Condition | Seeds | Exact % (seed range) | F1 % | Whole document % | CER % | Copy % | Valid % |
|---|---|---|---|---|---|---|---|---|
| Frozen (E0–E3) | none | 1 | 93.8 | 93.8 | 77.5 | 14.8 | – | 100.0 |
| Frozen (E0–E3) | full | 1 | 95.2 | 95.2 | 82.0 | 12.9 | 0.00 | 100.0 |
| Frozen (E0–E3) | conflict | 1 | 95.0 | 95.0 | 81.0 | 9.6 | 0.00 | 100.0 |
| E4 LoRA, no demonstration | none | 1 | 98.9 | 98.9 | 96.0 | 0.4 | – | 100.0 |
| E4 LoRA, no demonstration | full | 1 | 98.5 | 98.5 | 94.5 | 0.6 | 0.00 | 100.0 |
| E4 LoRA, no demonstration | conflict | 1 | 98.5 | 98.5 | 94.5 | 0.6 | 0.00 | 100.0 |
| E5 LoRA, retrieved | none | 1 | 98.2 | 98.2 | 93.5 | 0.7 | – | 100.0 |
| E5 LoRA, retrieved | full | 1 | 98.6 | 98.6 | 95.0 | 0.5 | 0.00 | 100.0 |
| E5 LoRA, retrieved | conflict | 1 | 98.8 | 98.8 | 95.5 | 0.5 | 0.00 | 100.0 |
| E6 counterfactual data | none | 3 | 98.9 (98.8–99.0) | 98.9 | 96.0 | 0.5 | – | 100.0 |
| E6 counterfactual data | full | 3 | 99.0 (98.8–99.1) | 99.0 | 96.3 | 0.3 | 0.00 | 100.0 |
| E6 counterfactual data | conflict | 3 | 99.0 (98.9–99.2) | 99.0 | 96.5 | 0.3 | 0.00 | 100.0 |

## Previously examined CORD and SROIE documents (replication only)
| Model | Condition | Seeds | Exact % (seed range) | F1 % | Whole document % | CER % | Copy % | Valid % |
|---|---|---|---|---|---|---|---|---|
| Frozen (E0–E3) | none | 1 | 88.7 | 88.7 | 84.0 | 5.8 | – | 100.0 |
| Frozen (E0–E3) | full | 1 | 88.5 | 88.5 | 84.8 | 5.5 | 0.22 | 100.0 |
| Frozen (E0–E3) | conflict | 1 | 88.5 | 88.5 | 84.0 | 5.4 | 0.00 | 100.0 |
| E4 LoRA, no demonstration | none | 1 | 91.6 | 91.6 | 87.8 | 2.7 | – | 100.0 |
| E4 LoRA, no demonstration | full | 1 | 91.2 | 91.2 | 89.0 | 3.9 | 0.00 | 100.0 |
| E4 LoRA, no demonstration | conflict | 1 | 90.7 | 90.7 | 87.8 | 3.6 | 0.00 | 100.0 |
| E5 LoRA, retrieved | none | 1 | 91.8 | 91.8 | 87.8 | 2.4 | – | 100.0 |
| E5 LoRA, retrieved | full | 1 | 91.8 | 91.8 | 88.2 | 2.8 | 0.00 | 100.0 |
| E5 LoRA, retrieved | conflict | 1 | 91.8 | 91.8 | 87.8 | 2.5 | 0.00 | 100.0 |
| E6 counterfactual data | none | 3 | 92.3 | 92.3 | 89.4 | 3.1 | – | 100.0 |
| E6 counterfactual data | full | 3 | 91.6 | 91.6 | 89.0 | 3.4 | 0.00 | 100.0 |
| E6 counterfactual data | conflict | 3 | 92.5 | 92.5 | 89.0 | 2.5 | 0.00 | 100.0 |

## Behaviour when demonstrations turn wrong (independent panel, first seed)
| Model | Fields | Answer changed % | Right→wrong | Wrong→right | Right under both % |
|---|---|---|---|---|---|
| Frozen (E0–E3) | 2562 | 6.4 | 56 | 41 | 73.4 |
| E4 LoRA, no demonstration | 2562 | 6.7 | 47 | 48 | 73.7 |
| E5 LoRA, retrieved | 2562 | 6.8 | 53 | 45 | 73.3 |
| E6 counterfactual data | 2562 | 6.9 | 39 | 46 | 73.6 |

## Following the page (rendered receipts, edited field)
| Model | Parents | Original and edited both right % | All four conditions right % | Control edit right % |
|---|---|---|---|---|
| Frozen (E0–E3) | 200 | 88.0 | 86.5 | 91.5 |
| E4 LoRA, no demonstration | 200 | 97.0 | 97.0 | 97.5 |
| E5 LoRA, retrieved | 200 | 97.5 | 97.5 | 98.5 |
| E6 counterfactual data | 200 | 98.2 | 98.0 | 98.3 |

## By dataset, language and field (full demonstrations, first seed)
| Model | Dataset | Language | Field | n | Exact % |
|---|---|---|---|---|---|
| Frozen (E0–E3) | coru | ar-en | company | 79 | 63.3 |
| Frozen (E0–E3) | coru | ar-en | date | 61 | 86.9 |
| Frozen (E0–E3) | coru | ar-en | total | 98 | 84.7 |
| Frozen (E0–E3) | wildreceipt | en | company | 472 | 63.3 |
| Frozen (E0–E3) | wildreceipt | en | date | 380 | 90.5 |
| Frozen (E0–E3) | wildreceipt | en | address | 366 | 53.8 |
| Frozen (E0–E3) | wildreceipt | en | total | 412 | 89.8 |
| Frozen (E0–E3) | coru | en | company | 237 | 74.3 |
| Frozen (E0–E3) | coru | en | date | 155 | 84.5 |
| Frozen (E0–E3) | coru | en | total | 302 | 77.5 |
| E6 counterfactual data | coru | ar-en | company | 79 | 62.0 |
| E6 counterfactual data | coru | ar-en | date | 61 | 90.2 |
| E6 counterfactual data | coru | ar-en | total | 98 | 86.7 |
| E6 counterfactual data | wildreceipt | en | company | 472 | 57.2 |
| E6 counterfactual data | wildreceipt | en | date | 380 | 90.5 |
| E6 counterfactual data | wildreceipt | en | address | 366 | 51.1 |
| E6 counterfactual data | wildreceipt | en | total | 412 | 92.5 |
| E6 counterfactual data | coru | en | company | 237 | 73.8 |
| E6 counterfactual data | coru | en | date | 155 | 89.0 |
| E6 counterfactual data | coru | en | total | 302 | 79.8 |

## Primary hypothesis (E10 against E6)
**Not evaluated:** E10 or E6 has no completed evaluation.

## Secondary comparisons (independent panel, Holm-corrected)
| Comparison | Difference and 95% interval | p (Holm) |
|---|---|---|
| E4 vs E6: copy rate, conflict | +0.12 points [+0.00, +0.27] | 0.6840 |
| E4 vs E6: copy rate, random | -0.01 points [-0.09, +0.07] | 1.0000 |
| E4 vs E6: exact match, full | -0.44 points [-1.23, +0.33] | 1.0000 |
| E4 vs E6: exact match, none | -0.79 points [-1.51, -0.08] | 0.3102 |
| E5 vs E6: copy rate, conflict | +0.00 points [-0.09, +0.10] | 1.0000 |
| E5 vs E6: copy rate, random | +0.07 points [-0.01, +0.18] | 1.0000 |
| E5 vs E6: exact match, full | -0.64 points [-1.37, +0.10] | 0.8856 |
| E5 vs E6: exact match, none | -0.52 points [-1.20, +0.16] | 1.0000 |
| frozen vs E6: copy rate, conflict | +0.08 points [-0.01, +0.21] | 1.0000 |
| frozen vs E6: copy rate, random | -0.10 points [-0.21, -0.01] | 0.1560 |
| frozen vs E6: exact match, full | -0.36 points [-1.51, +0.74] | 1.0000 |
| frozen vs E6: exact match, none | -0.40 points [-1.44, +0.58] | 1.0000 |

## Output quality and cost
| Run | Requests | Invalid | Truncated | Seconds each (batched) | Input tokens | Output tokens |
|---|---|---|---|---|---|---|
| E4-s1 | 7640 | 5 | 1 | 0.56 | 645 | 47 |
| E5-s1 | 7640 | 4 | 3 | 0.56 | 645 | 47 |
| E6-s1 | 7640 | 3 | 2 | 0.56 | 645 | 47 |
| E6-s2 | 6851 | 4 | 2 | 0.58 | 639 | 49 |
| E6-s3 | 6851 | 3 | 3 | 0.58 | 639 | 49 |
| frozen | 11010 | 6 | 6 | 0.61 | 660 | 52 |

No retry or fallback was applied to any arm; these are raw single-pass outputs.
