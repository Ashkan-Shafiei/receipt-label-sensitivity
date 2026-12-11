# Protocol A1: anomaly detection on fields with two human labels and five model answers

Written 2026-12-10, before any signal was computed, before the teacher-forced scoring job ran and before any person
reviewed a field. Changes after that are dated amendments. Design taken from docs/PROJECT_PLAN.md section 4. This is
an application of established label-error detection (model ensembles, Confident Learning / area-under-margin style
signals, algorithmic flagging followed by human validation) to receipts with two label sets; it is not a new method.
A flag is a candidate for human review, never a verified error.

## Unit and data

A field = (twin document, field) labelled in both sets: 2,396 fields of the 1,005 selected twins (set A = source
dataset, set B = ReceiptBench). Five answers per field: the stored STYLES answers of Qwen3-VL-2B, InternVL2.5-2B,
SmolVLM2-2.2B, Qwen3-VL-8B (4-bit), LLaVA-OV-7B (NF4).

## Agreement relation

`norm(x)` = the STYLES normalisation `canon(field, x, dataset)`. Two values agree when their normalised strings have
a normalised Levenshtein distance (distance divided by the longer length) of at most 0.1. A missing or unparsable
answer is "no value".

Clustering (deterministic): distinct normalised answers are sorted by count (descending) then string; each joins the
first existing cluster whose representative (its first member) it agrees with, otherwise it starts a new cluster.
"No value" answers form their own cluster, which is never the value cluster c. c = the largest value cluster
(ties: the earlier one), k = its size (0 if no answer has a value). c matches label L when its representative agrees
with norm(L).

## Signals

- **S1 consensus against labels**: k/5 if c matches neither label, else 0. Flag-eligible when k >= 4.
- **S2 cluster confidence**: mean over the models in c of the length-normalised log-probability of their own answer
  (teacher-forced, below). Oriented for the combined score: S2 when S1 > 0, else the lowest value of all fields.
- **S3 label likelihood**: for label L and model m, lp_m(L) = length-normalised log-probability of L. Self-confidence
  of L = mean over models of lp_m(L). Margin of L = mean over models with a value of lp_m(answer_m) - lp_m(L).
  S3 = max over the two labels of the margin (large = a label is disfavoured). Self-confidence (min over labels,
  low = suspect) is reported as an ablation.
- **S4 disagreement type** (`trustdoc.styles.describe.kind`): identical, same date written differently, one name
  contains the other, different name, amounts within 1%, different amount, different date, amount not comparable.
- **S5 plausibility rules** per label: date unparsable or year outside 1990 to 2026-12-10 (the year is the 4-digit group,
  else a 2-digit last group read as 20yy); total not numeric, zero or negative; length outlier: robust z-score of the
  normalised label length per source and field, |len - median| / (1.4826 MAD) > 3.5 (MAD 0: no outlier). S5 = number of
  rules fired over both labels.
- **IsolationForest baseline** (unsupervised): per field type, on the labels of both sets (features: length, digit
  ratio, uppercase ratio, token count of the raw label), scikit-learn defaults, 100 trees, random_state 0; field
  score = max over its two labels of -score_samples.

## Teacher-forced scoring (GPU job `td-l-tf`)

For each twin document and model: the STYLES user turn (schema = the twin's shared fields) and the same image
preprocessing; the prompt up to the start of the assistant turn is run once and its cache is reused. Each candidate
value v of field f is scored as the continuation `{"f": "v"` (JSON-escaped): the length-normalised log-probability is
the mean token log-probability over the tokens that cover v and the closing quote. Candidates per model: its own
stored answer, label A, label B (identical strings scored once). Check, recorded in the job log and the result file:
on the smoke documents the model's own raw answer, scored in full after the prompt, has its tokens as the argmax in at
least 95% of positions; if not, S2 and S3 of that model are dropped and the report says so.

## Combined score (primary, fixed now, no fitted weights)

score = mean of the percentile ranks (average ranks for ties, scaled to 0..1) over all 2,396 fields of oriented S1,
oriented S2 and S3. Ranking by z-scores gives the same ranks, so ranks are used directly. If S2/S3 are missing for
all models the score falls back to the rank of S1 and every output says "consensus only".

## Classes (applied in this order)

1. hard or ambiguous: k < 4 (includes fields where four or more models give no value).
2. suspected label error: k >= 4 and c matches neither label (includes labels that agree and a consensus on another value).
3. clean: the two labels are equal after normalisation (and c matches them).
4. style conflict: the labels differ and c (k >= 4) matches one of them.

## Baselines (all on the same human-reviewed fields)

Random ranking (seed 20261210); number of models whose answer matches neither label ("any single model disagrees");
majority only (S1); label likelihood only (S3); consensus plus confidence without S3 (rank mean of S1 and S2);
plausibility rules only (S5); IsolationForest.

## Human validation (the author; criterion T4 fixed now)

- Sample: 200 fields, 50 from each quartile of the combined score (seed 20261210), sampling probability = 50 /
  quartile size, recorded. Within each quartile 25 are assigned to the calibration half and 25 to the test half (seed
  20261210). The queue is shuffled; the reviewer sees the receipt image, the field, the two labels in a random order per
  item (called A and B; the key is kept apart) and the five answers without model names; not the score, quartile,
  signals or source.
- Answers: label error in set A; label error in set B; both wrong; genuinely ambiguous; labels fine, model answers
  wrong; unsure. Confirmed problem = any of the first four. Unsure items are excluded from rates and counted.
- Precision = confirmed / non-unsure with Wilson 95% intervals per quartile; AUROC and AUPRC of the combined score
  and every baseline with inverse-probability weights and 95% bootstrap intervals (resampling within quartiles).
- **T4**: top quartile confirmed share has a Wilson 95% lower bound above 50%, and its 95% interval lies entirely
  above the bottom quartile's interval.
- Threshold: on the calibration half, the smallest score threshold whose one-sided 95% Clopper-Pearson lower bound on
  precision among calibration items at or above it is at least 70% (none: "no threshold reached 70%"). Evaluated once on
  the test half: precision (Wilson 95%) and coverage = share of all 2,396 fields at or above it. 100 items give wide
  intervals; this is stated.
- Signal sets S1, S1+S2, S1+S2+S3 are compared by weighted AUROC; the combined score stays primary.

## Consequences (after validation)

Re-score the five models and T1/T2 after removing the fields flagged at the chosen threshold; report whether rankings,
T1 or T2 change. Primary STYLES results stay as pre-registered. Before validation, a secondary model-only version removes
the fields in class "suspected label error" and is labelled as unvalidated.

## Integrity

No flag is called an error until the author has reviewed it. AI checks are never presented as human review.

## Amendment 1 (2026-12-10, after the consensus-only classes were computed; clarification, no rule changed)

"c matches label L" is read with label set B as defined in protocol-lsens.md: ReceiptBench's main label or one of its
alternatives (other seller names, normalised total), the same set the scoring uses. Checked on the 2,396 fields: using
the main labels only changes the class of 0 fields (suspected label errors 25 either way), so no reported number
depends on this reading.

## Amendment 3 (2026-12-11, before any score was computed on the RTX): teacher-forced scoring moves to the RTX

On the user's instruction the teacher-forced job (td-l-tf, 103361) was stopped on the A100 after 43 minutes. Kept:
Qwen3-VL-2B, InternVL2.5-2B and SmolVLM2, each scored completely on the A100 in BF16 (argmax checks 1.00, 1.00,
0.97; bar 0.95). Qwen3-VL-8B was partly scored (353 of 1,005 documents); those rows are set aside
(`runs/lsens/tf/a100-partial/`) and not used. Qwen3-VL-8B and LLaVA-OV-7B are scored completely on one RTX 2080 Ti
in FP16 (no BF16 units), each with its own argmax check on that hardware.

- **One GPU per model.** Every model's log-probabilities come from one GPU and one precision; no model mixes the two.
  Across models, three come from the A100 (BF16) and two from the RTX (FP16). S2 and S3 average over models, so this
  mix is reported as a limitation; the argmax check (unchanged bar) guards each model.
- **A model that does not fit** (out of memory on 11 GB, for example LLaVA-OV-7B) is recorded in `failed/` and
  skipped; its partial scores are set aside, and S2 and S3 use the models with complete scores, as the protocol
  already provides for a model that fails its check.
- Nothing else changes: candidates, scoring rule, combined score, classes, human validation and T4.
