# Provisional label audit, reviewed by an AI

**Not a human review.** No person was available; an AI assistant (a language model) judged the cases
([rules](../methodology/protocol-label-audit.md), partly blinded). The human-review requirement stays open.
No label and no primary score is changed.

## Verdicts on 140 sampled disagreements (frozen model, no examples)

Answer wrong: 77. Label wrong: 20. Both acceptable: 34. Both wrong: 7. Unreadable: 2.

| Dataset | Field | Cases | Answer wrong | Label wrong | Both acceptable | Both wrong | Unreadable | Exact % | Estimate if acceptable answers count % |
|---|---|---|---|---|---|---|---|---|---|
| coru | company | 20 | 11 | 1 | 8 | 0 | 0 | 64.9 | 80.7 |
| coru | date | 20 | 19 | 1 | 0 | 0 | 0 | 89.8 | 90.3 |
| coru | total | 20 | 6 | 0 | 14 | 0 | 0 | 80.2 | 94.1 |
| wildreceipt | address | 20 | 7 | 5 | 4 | 4 | 0 | 53.8 | 74.6 |
| wildreceipt | company | 20 | 3 | 9 | 6 | 2 | 0 | 61.4 | 90.4 |
| wildreceipt | date | 20 | 13 | 3 | 1 | 1 | 2 | 90.8 | 92.6 |
| wildreceipt | total | 20 | 18 | 1 | 1 | 0 | 0 | 91.3 | 92.1 |

Pooled over 2562 labelled fields: exact match 75.3%, estimate 88.1%
(95% [85.8, 90.4], sampling of the audited rows only; it does not include the reviewer's own error).
The estimate only gives credit for rejected answers. It does not look for agreements where label and answer share a
mistake, so it can be too high. It applies to this model without examples only.

## Faults found in the scorer

The amount rule reads "720.000" (three decimals) as 720,000 and does not strip "Rs.". Such answers count as wrong
although they match the page. On these two datasets this affects about 4 of 812 totals of the frozen model.
The pre-set scorer is not changed; the effect is small and applies to every model.

## The 40 original and edited page pairs

Also checked by the AI, not by a person.

- By program: all 40 pairs re-render byte for byte (with the GPU node's fonts), their labels match the renderer, and
  only the declared field differs between the labels.
- By eye: on all 40 pairs both listed values are printed on their pages and the amounts add up. An edit to the total
  also changes one item, the subtotal, the tax and the cash, so that the receipt stays consistent.
- **Defect found:** in 5 of the 40 pairs the edited page has a different noise strength from its original
  ([Amendment 4](../methodology/protocol-dicl.md#amendment-4-2026-12-08-found-in-the-ai-check-of-the-page-pairs)).
