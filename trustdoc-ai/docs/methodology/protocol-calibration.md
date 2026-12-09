# Protocol: calibrating written labelling rules on a few labelled receipts

Written 2026-12-09, before any document of the test set below was loaded or any model answered a request of
this study. Changes after submission are added as dated amendments.

## Why

In the conventions study ([protocol-conventions.md](protocol-conventions.md), results in
[conv-study.md](../results/conv-study.md)) criterion 2 failed: on fresh real receipts the rule-trained reader
(R-s1) with the WildReceipt rule card scored 3.8 points below standard training. A breakdown made after the result
(so only a hint) showed the loss came almost entirely from one card line, WildReceipt address ("include a phone
number only when it is printed within the address lines"): readers that follow rules obeyed it and lost about 20
points on address. Without that field, rule-trained readers were level with or slightly ahead of standard training.
The choosing set had already shown the drop, but the protocol did not check card lines before testing.

## Hypothesis

**Rule calibration** (choosing each card line automatically, from a short list of candidate wordings, by accuracy
on 100 labelled receipts of the same source) makes a rule-following reader better on unseen receipts of that
source than (H1) the same reader with the hand-written card and (H2) standard fine-tuning given its own best
configuration, chosen on the same 100 receipts.

## Models

No training. The adapters of the conventions study (commit 0152d09): R-s1, S-s1, R-s2, S-s2, U-s1, the frozen
Qwen3-VL-2B and, as a reference, the frozen Qwen3-VL-8B 4-bit model. Settings as in `configs/experiments/conv.json`
(524,288-pixel cap, greedy, at most 256 new tokens). Evaluation order: frozen, R-s1, S-s1, R-s2, S-s2, U-s1, 8B.

## Data

- **Calibration set:** 100 WildReceipt documents from the conventions study's choosing set (the previous study's
  pool), taken in a fixed hash order. Development data: its labels may be used.
- **Test set:** up to 500 WildReceipt documents from the official training list that no study of this project has
  used (not in any manifest), skipping near-duplicates of any WildReceipt document used before and documents without
  a usable label. Nobody looks at them before the report. CORU has no unused labelled documents left, so the test is
  WildReceipt only.

## Candidate wordings (fixed now)

Defined in `src/trustdoc/calib/method.py`. The first candidate of every field is the conventions study's card line.
Address, company and total have three candidates, date two. They were written after seeing errors of the
conventions study's fresh set (already used); the new test set was not seen.

## Calibration

For each model: on the calibration set, the request with the original card (**base**), one request for each
non-first candidate with only that field's line replaced, the standard request, and finally the **calibrated**
card. A field's line is the candidate with the highest exact-match accuracy for that field; ties keep the earlier
candidate. Post-processors for the standard request are chosen on the calibration set as in the conventions study.

## Test

On the test set every model answers: standard request, base card, calibrated card. Exact match after the
earlier normalisation (`trustdoc.dicl.fields.canon`); unparseable output is wrong.

## Primary criteria (fixed now)

97.5% cluster-bootstrap intervals over documents (two primary comparisons, Bonferroni), 10,000 draws.

- **H1.** R-s1 calibrated vs R-s1 base: lower bound > 0.
- **H2.** R-s1 calibrated vs S-s1's best configuration, chosen on the calibration set among {standard,
  standard + post-processor, calibrated card}: lower bound > 0, and R-s2 calibrated beats S-s2's chosen
  configuration in the point estimate.

Verdict: **supported** if H1 and H2 hold; **calibration helps, rule training adds nothing** if only H1 holds;
**not supported** otherwise; **incomplete** if a model needed for H1 or H2 was not evaluated.

## Secondary (reported, no claim)

Frozen 2B and 8B: calibrated against standard and base; 8B calibrated against R-s1 calibrated; U-s1; lines chosen
per model; whether the calibrated card's accuracy on the calibration set matches the per-field estimate (field
lines assumed independent); how often 10, 20 or 50 calibration receipts choose the same lines as 100 (200 random
subsets, calibration answers only); per field.

## Budget

One GPU job (`td-k-calib`), time limit 400 minutes, refused by the submitter if used plus reserved GPU time would
pass the 72-hour cap. Resumable; the report is written from whatever finished; the 8B model runs last.

## Limitations known in advance

One source (WildReceipt) whose conventions were inspected before; candidates written by an AI assistant after
seeing earlier errors; no human label check; one trained model family.
