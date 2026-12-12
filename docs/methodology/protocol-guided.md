# Follow-up 2: written field rules, higher resolution and an arithmetic check

Version 1, 2026-12-08. Written before any request of this test was run.
**Exploratory.** Frozen Qwen3-VL-2B (same revision, BF16, greedy), no
demonstrations, trains nothing. It follows an error audit of the main study
(about 32 sampled failures, read by an AI assistant, not by an independent reviewer).

## Why

In the main study, fine-tuning did not improve the two independent sources
(WildReceipt, CORU). In the sampled failures, many disagreements were about
naming conventions (which name, which address lines) or label errors, and
several were misread digits on down-scaled photographs. Copying from examples
was not the problem.

## What is compared

| Factor | Levels |
|---|---|
| Request | `current`: the main study's request without examples. `rules`: the same fields, each with a written rule (which name, which address lines, which amount), plus four extra amounts (subtotal, tax, amount tendered, change) used only for the arithmetic check |
| Image budget | `standard`: 524,288 pixels (main study). `high`: 1,200,000 pixels (the most the stored WildReceipt and CORU images hold) |

Answers may be up to 256 new tokens in all four cells (192 in the main study),
so the extra amounts do not truncate the answer.

## Documents and their roles

| Role | Documents | Used for |
|---|---|---|
| Choosing set | WildReceipt pool (296) and CORU pool (195). Used only as demonstrations in the main study, never scored | Choosing the variant |
| Regression set | CORD (98) and SROIE (63) development documents | Checking that the choice does not hurt the training sources |
| Inspected set | WildReceipt (472) and CORU (400) evaluation documents | Reporting the chosen variant once |

**The inspected set is not independent.** Its aggregate scores are known, and
the rule text was written after reading failures from it. A result on it is
an indication only; a claim needs a source nobody has inspected.

## Rules, set now

1. **Choice.** On the choosing set, the cell with the highest pooled exact match
   over labelled fields is the candidate. It is adopted only if its paired
   difference from `current/standard` has a 95% bootstrap interval above zero
   (resampling documents) **and** its exact match on the regression set is at
   most 1 point below `current/standard`. Otherwise `current/standard` stays.
2. **Report.** On the inspected set, the adopted cell against `current/standard`,
   with a paired bootstrap interval. All four cells are reported in full.
3. **Second score.** Exact match stays the primary score. As a secondary score,
   company and address also get ANLS (normalised edit similarity, 0 below 0.5,
   as in DocVQA); date and total stay exact. The secondary score is also
   computed for every model of the main study, as a separate table.
4. **Arithmetic check** (`rules` cells only). The total is *consistent* if it
   equals, within 0.01, one of: amount tendered minus change; the amount
   tendered when no change is printed; subtotal; subtotal plus tax. It is
   *inconsistent* if at least one of these can be computed and none matches,
   and *uncheckable* otherwise. Reported: share checkable, share flagged,
   share of flagged totals that are wrong, share of wrong totals that are
   flagged, and accuracy of consistent totals. Descriptive only, no threshold.
5. **Reproducibility.** On the inspected set, the `current/standard` cell
   should repeat the main study's frozen answers without examples; the
   agreement is reported (batching can change a few answers).

## Label audit (human)

`runs/dicl/review/label-audit.csv` lists a stratified sample of disagreements
between the main study's frozen model and the labels (up to 20 per dataset and
field). Each row needs a person's verdict: label wrong, answer wrong, both
acceptable, or unreadable. Until someone fills it in, no label is corrected and
no score uses it.

## Not done here, and why

Training with varied naming styles waits for this result. If the written rules
close most of the gap, training is not needed for that. If they do not, the
result shows which convention to train. Either way, training needs a new,
uninspected test source.
