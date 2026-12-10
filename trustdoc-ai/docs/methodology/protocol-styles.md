# Protocol: reading or labelling style? (STYLES)

Written 2026-12-09 before any model of this study answered a request. Changes after that are dated amendments.

## Question

Exact-match scores on receipt extraction benchmarks mix two things: whether the model **read** the receipt correctly
and whether it wrote the answer in the **labelling style** the benchmark's annotators chose (shop name with all
lines or one, address with or without the phone number, date as printed or in standard form). If style is a real
share of measured error and differs between models, benchmark rankings partly rank styles. This study measures that
across five models from four families, with alternative answers taken only from **human annotations the datasets
already contain**, so no label is judged by an AI.

Earlier evidence (an AI-only audit, not human-reviewed): 54 of 140 disagreements on WildReceipt and CORU were not
reading errors ([dicl-label-audit.md](../results/dicl-label-audit.md)).

## Closest work (checked 2026-12-09)

Exact match penalises right keys with wrong spans ([arXiv 2609.17538](https://arxiv.org/abs/2609.17538)); answer
scores depend on the evaluator in general visual question answering ([arXiv 2607.10240](https://arxiv.org/abs/2607.10240));
DocVQA answers are undercounted by string metrics. None separates reading from labelling style using a dataset's own
alternative annotations, nor tests whether model rankings change.

## Models (no training)

| Model | Family | Weights | Precision |
|---|---|---|---|
| Qwen3-VL-2B-Instruct | Qwen3-VL | `89644892e4d85e24eaac8bacfd4f463576704203` | BF16 |
| InternVL2.5-2B-MPO (hf) | InternVL 2.5 | `7118a7ea7e78f25376c64f977ef81d8f48be64d5` | BF16 |
| SmolVLM2-2.2B-Instruct | SmolVLM2 | `be92141c8d0ceb98596a923c308ac2bbb4a7c466` | BF16 |
| Qwen3-VL-8B-Instruct | Qwen3-VL | unsloth 4-bit, `10d842936325905934ea24e64325d774693f166e` | 4-bit |
| LLaVA-OneVision-Qwen2-7B (hf) | LLaVA-OneVision | `0d50680527681998e456c7b78950205bedd8a068` | 4-bit NF4 at load |

Every image is resized to at most 524,288 pixels before it reaches any model. Greedy decoding, at most 256 new
tokens, instructions in the user turn (no system turn, identical for all models).

## Data

| Set | Documents | Style variants (all from the dataset's own human annotations) |
|---|---|---|
| WildReceipt official test split | 472 | shop name: all name boxes, or one name line; address: address boxes, or address + phone boxes |
| ReceiptBench (clean receipts, see [protocol-vex.md](protocol-vex.md) for the overlap rule) | 300 | date: as printed, or the annotated standard date; total: printed or normalised; other annotated seller names |
| SROIE (development + replication) | 126 | none (control) |
| CORD (development + replication) | 200, first 100 by hash | none (control) |

The **native** label is each dataset's primary label as used in the earlier studies. A field counts only if it has
a native label; the same fields are used for every score.

## Requests

1. **Standard**: the earlier plain request with the field descriptions (`trustdoc.dicl.demos.request`).
2. **Card**: the dataset's own convention written out (`src/trustdoc/styles/cards.py`, written from each dataset's
   annotation scheme before any model ran).

## Scores

- **Native**: exact match with the native label after the earlier normalisation (`trustdoc.dicl.fields.canon`).
- **Tolerant**: exact match with the native label or any variant. Tolerant ≥ native by construction.
- **Style share** of a model's error: (tolerant − native) / (1 − native).

## Primary criteria (standard request)

Cluster bootstrap over documents, 10,000 draws.

- **C1 (style is a real share of error).** On WildReceipt and on ReceiptBench separately, tolerant minus native
  accuracy, averaged over the five models, has a 99% lower bound above 2.0 points.
- **C2 (style changes rankings).** For some pair of models on WildReceipt or ReceiptBench, the native difference has
  an interval entirely below 0 and the tolerant difference an interval entirely above 0 (or the reverse). Ten pairs,
  two sets: 99.75% intervals (Bonferroni over 20).

Verdict: **style changes rankings** if C1 and C2 hold; **style inflates error but not rankings** if only C1 holds;
**no evidence that style matters** if C1 fails; **incomplete** if fewer than four families were evaluated.

## Secondary (no claim)

Same analyses with the card request; does the card close the native–tolerant gap; rankings by Kendall's tau;
controls (SROIE and CORD: tolerant equals native by construction); per field; style share per model; output validity.

## Failure handling

- **A model fails to load or answer:** a smoke test of each model on 4 documents runs first; a model that fails is
  recorded and skipped, never retried with other settings.
- **Fewer than four families answer:** verdict incomplete.
- **Time runs out:** models run in the order of the table; the job resumes; the report is written from whatever
  finished.
- **Unreadable images:** skipped and counted.
- **Budget:** one GPU job (480 minutes), refused if it would pass the 72-hour cap. Submitted only after the user's
  approval of this protocol (user rule of 2026-12-09).

## Limitations known in advance

Variants exist only where annotators marked them, so tolerant scores are a lower bound on style effects. The two
4-bit models are not identical to their BF16 versions. ReceiptBench may contain images from sources beyond the five
checked. Models were chosen for availability under open licences, not as a representative sample.

## Amendment 1 (2026-12-09, before any model answered a request): twins become the primary test

Checking ReceiptBench for overlap showed that 3,063 of its 4,611 shop receipts are the same image (difference hash
within 6 bits and grey-thumbnail correlation ≥ 0.95) as a receipt of WildReceipt (1,470), CORU (1,484) or SROIE (109);
a manual-free check of 120 flagged receipts gave correlation 1.0 for 118. Each such **twin** carries two independent
human labels of one image. This gives a cleaner test than variants: the same model answer to the same image is scored
against two human label sets, so any difference is labelling, not reading.

- **Twin set for the models:** one ReceiptBench copy per source image, with at least one field labelled by both
  (company, date or total), in a fixed hash order: 600 WildReceipt, 300 CORU and all 105 SROIE twins (1,005 images,
  2,396 fields; the two labels differ on 307 fields). Standard request only; the image is ReceiptBench's copy.
- **Human label agreement** on all twins is reported with no model involved.
- **T1 (replaces C1):** the share of model answers that one label set scores right and the other wrong, pooled over
  the five models and all fields, has a 99% lower bound above 2.0 points.
- **T2 (replaces C2):** for some pair of models and some source (10 pairs × 3 sources), the difference has an
  interval entirely below 0 under one label set and entirely above 0 under the other; 99.833% intervals
  (Bonferroni over 30).
- Verdict: **the choice of human labels changes model rankings** if T1 and T2 hold; **the choice of human labels
  changes measured accuracy but does not reverse rankings** if only T1 holds; **no evidence that the choice of human
  labels matters** if T1 fails; **incomplete** if fewer than four families answered. Disagreements between the two
  label sets include labelling choices and annotation mistakes; both are reported, sorted automatically into: same
  calendar date written differently, one name contained in the other, amounts within 1%, and different values.
- **Secondary:** per-model style alignment (on fields where the labels differ, whose label the answer matches),
  rankings and Kendall's tau per source.
- **Dropped to save GPU time:** the variant sets and the card request are not run. Job limit 300 minutes.

## Amendment 2 (2026-12-09, found while the job was running; no result of the study had been read)

**SmolVLM2 could not start:** its processor needs the Python package `num2words`, which was not installed, so the
smoke test failed with an `ImportError` and the model was skipped (as the protocol requires). A missing package says
nothing about the model, and four families are needed for a verdict. The package was installed in the project
environment and the model is run **once more with unchanged settings** after the main job ends: a failure marked as
`ImportError` or `ModuleNotFoundError` is retried once; any other failure, or a second failure, is final. Models whose
answers are already complete are not reloaded. No criterion, request, image size or decoding setting changes.
Interim scores of the two models that had finished were looked at before this amendment, but nothing in the criteria
depends on them.

Detail for amendment 2: the package was installed after the amendment was first committed, with
`uv pip install num2words` (num2words 0.5.14, which pulled in docopt 0.6.2); the SmolVLM2 processor then loaded.

## Amendment 3 (2026-12-10, written before any person judged a case): human check of the twin matches

The twin matches were found by an automatic rule (amendment 1). No person has looked at them beyond an automatic
check of 120 flagged receipts. This amendment adds a check by a person. It changes no criterion, no score and no
twin: all 1005 selected twins stay in the analysis whatever the check shows, and the result is reported as the
precision of the matching rule.

- **Sample:** `scripts/report/twin_check.py make`, seed 20261210. 100 twins drawn at random from the 1005 selected
  twins in proportion to source (60 WildReceipt, 30 CORU, 10 SROIE), plus the 15 selected twins with the lowest image
  correlation (0.9514 to 0.9871), which are the least certain matches. 115 cases in a shuffled order that hides the
  stratum and the source.
- **Question:** are image A (ReceiptBench) and image B (the source set) the same receipt, that is the same print of the
  same transaction? A darker, cropped, resized or partly redacted copy counts as the same. Answers: same, different,
  unsure. The person sees the two images only, not the labels, the correlation or the stratum.
- **Reported:** the share "same" among decided cases (same plus different) with a Wilson 95% interval, for the random
  sample, the borderline cases and both together, and the number of "unsure" cases. Unsure cases are not counted as
  same.
- **Who judges:** a person. An AI check is not recorded in this file and is never described as a human check.
- **Not covered:** accuracy on the 1531 non-matched receipts compared with the twins needs a new GPU run and falls
  under the novelty gate of 2026-12-09; it is not part of this amendment.

## Amendment 4 (2026-12-10, after the results; wording only, no criterion changed)

The rank-stability analysis pre-registered in [protocol-lsens.md](protocol-lsens.md) (2a) found that on CORU twins
InternVL2.5-2B and LLaVA-OV-7B have exactly the same accuracy under the source labels (a tie) and differ by 0.70 points
under ReceiptBench's labels. The earlier `kendall` helper counted a tie as agreement and printed tau 1.00; Kendall
tau-b for CORU is 0.95. Following the rule fixed in protocol-lsens.md before the analysis, the sentence "none of 30
model pairs changed order" is replaced by "no model pair showed a significant reversal (T2)". T1, T2 and the verdict
are unchanged. Numbers: [lsens-analysis.md](../results/lsens-analysis.md).
