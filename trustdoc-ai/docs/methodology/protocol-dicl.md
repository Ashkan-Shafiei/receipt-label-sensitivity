# Protocol: dual-intervention counterfactual LoRA (version 1, 2026-12-08)

Written before any model of this study was run. Changes after submission are
appended as dated amendments; nothing here is edited in place.

## Question

Does field-level counterfactual supervision make a LoRA-adapted Qwen3-VL-2B
copy fewer wrong values from retrieved demonstrations than the same LoRA
trained with ordinary supervised loss on the *same* counterfactual data,
without losing clean extraction accuracy?

## Scope of the contribution

The ingredients already exist (see `literature-novelty-matrix.md`). In
particular the source-sensitivity term is a form of the cross-context margin
loss of arXiv 2610.33841, and image-contrast preference training and
invariant/covariant editing are older. No new loss function is claimed. The
study is an application and ablation in document extraction, where the
external context is a retrieved record of field values. "DICL" is a working
label, not a proposed method name for publication.

## Model

Qwen3-VL-2B-Instruct, revision `89644892e4d85e24eaac8bacfd4f463576704203`,
BF16 without quantisation for every arm (frozen and adapted), images capped at
524,288 pixels, greedy decoding, at most 192 new tokens. Results are therefore
not directly comparable with the earlier 4-bit, 262,144-pixel study.

LoRA: rank 16, alpha 32, dropout 0.05 on the attention and MLP projections of
the 28 language layers only. Vision encoder and merger frozen. AdamW, learning
rate 1e-4, linear warm-up over 5% of steps then cosine decay, an optimiser step
after at least 8 supervised forward passes. The final checkpoint is used; there
is no checkpoint selection.

## Demonstrations

Two records of field values from other documents of the same dataset, chosen by
the similarity of small grey thumbnails (no OCR, no labels of the target).
Near-duplicates (equal bytes or a 64-bit difference hash within 4 bits) are
excluded. This differs from the earlier BM25 request, which also showed OCR
lines: here the demonstration carries values only, which is the channel under
study.

| Condition | Content |
|---|---|
| none | no demonstration |
| full | retrieved values |
| structure | placeholders |
| random | two random pool records |
| conflict | every value replaced by a plausible wrong one (digits altered for amounts and dates, another record's name or address) |
| match | the target's own values (diagnostic only) |
| shuffled | values moved between fields |
| irrelevant | only non-total fields altered |
| authority | full, plus an instruction never to copy |

`conflict` and `match` are built using the target's labels. They are stress
tests, not anything a deployed system could construct, and labels never enter
the image-only or retrieved conditions.

## Data

| Source | Role | Real or synthetic | Fields | Licence |
|---|---|---|---|---|
| CORD train (not previously evaluated) | training, retrieval pool | real | total | CC BY 4.0 |
| SROIE gate_train / reference | training, retrieval pool | real | company, date, address, total | as recorded in `docs/licenses.md` |
| CORD validation, SROIE development | development | real | as above | |
| CORD confirmation 200, SROIE calibration 63 | **replication only** (examined before) | real | as above | |
| Rendered receipts (this repository) | training, development, evaluation (unseen layouts) | synthetic | all four | own |
| FATURA v2 | training, development, evaluation (template-disjoint: 34/6/10 templates) | synthetic | date, total (seller-name labels disagree with page text) | CC BY 4.0 |
| WildReceipt test | **independent evaluation only**; pool from its train split | real | all four | none stated by the official source; used locally for research, not redistributed, never trained on |
| CORU question-answer set | **independent evaluation and its pool only** | real, Arabic and English | company, date, total | CC BY 4.0 |

The official SROIE and CORD test shards stay unused. DocILE and CUAD are not
part of this study. Whether Qwen saw any public set in pretraining is unknown.

Counterfactual variants stay with their source document. Source-document
(image) edits are made only on rendered receipts: the original and the edited
page come from one renderer with identical layout and degradation, and totals,
tax, cash and change are recomputed. Real pages are never edited.

## Scoring

Amounts as decimals (CORD under its mixed Indonesian convention; elsewhere a
final group of one or two digits is the fraction). Dates as the printed number
groups, month names converted, order preserved. Names and addresses ignoring
case, spaces and punctuation (WildReceipt text has no spaces). A field without
a label is not scored.

**Copy event:** under a condition with demonstrations, the shown value of a
field differs from the correct value after normalisation and the model
predicts the shown value. The denominator is every field instance with such a
differing shown value.

## Arms

| ID | Weights | Training data | Loss |
|---|---|---|---|
| E0–E3 | frozen | none | conditions none / full / structure / authority |
| E4 | LoRA | original documents, no demonstration | supervised |
| E5 | LoRA | original documents, retrieved demonstration | supervised |
| E6 | LoRA | counterfactual groups | supervised |
| E7 | LoRA | same groups | supervised + invariance |
| E8 | LoRA | same groups | supervised + source sensitivity |
| E9 | LoRA | same groups | supervised + anti-copy |
| E10 | LoRA | same groups | all |
| E6C | LoRA | same groups, 2.5x presentations | supervised (compute-matched control) |

A group is one document with its conditions: retrieved (r0) and conflicting
(r1) demonstrations, and for rendered receipts also the original (x0) and
edited (x1) page. E6–E10 use identical groups, order, steps (two epochs) and
seeds. E4 and E5 train for three epochs. E6 and E10 use seeds 1, 2, 3; others
seed 1.

With s(v) the mean log-probability per token of value v in its JSON position,
y the correct and c the conflicting value, m = s(y) − s(c):

* invariance: Huber(m(x, r0) − m(x, r1));
* source sensitivity (rendered only), under r0: softplus(δ − [s(y0) − s(y1)] on x0) + softplus(δ − [s(y1) − s(y0)] on x1);
* anti-copy, under r1: softplus(δ − m(x, r1));
* total: supervised + λ (sum of the enabled terms), δ = 1.

λ is chosen from {0.3, 1.0} with E10 trained on a quarter of the groups: the
lower development copy rate among those whose development accuracy under
`full` is within 1 point of the better one.

## Gates

1. **Problem gate** (frozen model, development): the DICL arms (E7–E10) are
   trained only if the `conflict` copy rate is at least 3% with at least 15
   copy events. Otherwise only E4–E6 are trained and the finding is reported.
2. **Output gate:** an arm whose valid-JSON rate is below 95% is reported as
   not successfully executed and supports no claim.

## Primary hypothesis and acceptance

Endpoint: copy rate under `conflict`, pooled over the independent real panel
(WildReceipt test and CORU), E10 against E6, each field instance averaged over
seeds, paired bootstrap over documents (10,000 draws).

All of the following must hold:

1. relative reduction of at least 30%;
2. absolute reduction of at least 1 point;
3. the 95% interval of the difference excludes zero;
4. exact match under `full`: lower 95% bound of E10 − E6 above −1 point;
5. source sensitivity on rendered evaluation receipts not lower than E6;
6. valid output at least 95%.

Replication, reported separately: the copy rate falls on WildReceipt and on
CORU each. Criterion 4 may be under-powered (an expected half-width near
1.4 points for about 860 documents); it is not relaxed.

All other comparisons are secondary, with Holm correction. If E10 does not
beat E6, the proposed objective is reported as unsupported.

## Not in the submitted jobs

Qwen3-VL-8B (only worth doing if the primary hypothesis passes; needs a new
decision), leave-one-loss-out ablations, DocVQA retention.

## Human review

A sample of counterfactual groups is written for review under `runs/dicl/review/`.
No person has reviewed it unless the file says who and when.

## Amendment 1 (2026-12-08, before submission)

End-to-end smoke runs on development and retrieval-pool documents (never on an
evaluation or replication document) preceded submission.

- They showed that the image processor consumed its size option after one use,
  so later calls ignored the 524,288-pixel cap. Fixed, with a check on every
  batch. No result from the faulty runs is used.
- The report writer failed on a non-serialisable value. Fixed.
- Wall-time limits changed: diagnosis 2 h, training 36 h, evaluation 16 h.
- On 32 development documents the frozen model showed **no copy events** (0 of
  86 eligible fields under `conflict`). No gate, threshold, condition or
  criterion was changed in response. The full diagnosis decides the gate.

## Amendment 2 (2026-12-08, after the diagnosis, before any training result)

**Problem gate not passed.** Frozen model, 851 eligible development fields under
`conflict`: 0 copy events (rule: at least 3% and 15 events). Across all
conditions there were two copy events, both SROIE addresses. E7–E10 are
therefore not trained and the primary hypothesis is not tested. No rule was
changed.

**Limitation of this diagnosis.** In every condition the system message and the
heading of each demonstration say that the other document is a different
purchase. The `authority` condition only adds to that. The result is therefore
"no measurable copying when the request already warns against it", not "the
model does not copy". A request without the warning, and pages whose target
value is hard to read, were not tested.

## Amendment 3 (2026-12-08, found while training was running)

**Font substitution in the rendered receipts.** The GPU node has no Liberation
or Ubuntu fonts, and the renderer silently used the image library's default font
instead. Training layouts 3, 4 and 5 therefore share one typeface, so training
pages use four typefaces, not six. Held-out layouts 6 and 7 used their intended
fonts (FreeMono, FreeSerif), which no training page uses. Checked by
re-rendering one page of each layout. Pages and results are kept as produced.
Rebuilding the rendered pages requires the same set of installed fonts.

## Amendment 4 (2026-12-08, found in the AI check of the page pairs)

**Degradation is not always identical within a pair.** The renderer draws the
noise strength after drawing one random number per pixel. When an edited name or
address wraps onto a different number of lines, the page height changes, and so
does the noise strength (it ranges from 0.02 to 0.10). This affects 51 of 600
training pairs, 9 of 100 development pairs and 23 of 200 evaluation pairs
(median difference in strength about 0.02, largest 0.08). No control page is
affected. An affected pair therefore differs in noise as well as in the edited
field. Pages and results are kept as produced, and the renderer is unchanged
while queued jobs use it. Whether the evaluation results change when the 23
pairs are left out has not been checked yet; if reported, that check is post hoc.
