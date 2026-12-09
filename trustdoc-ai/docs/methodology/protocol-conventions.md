# Protocol: training a document reader to follow written labelling rules

Written 2026-12-09, before any model of this study was run. Changes after submission are added as dated
amendments; nothing below is edited afterwards.

## Problem

In the previous study ([protocol-dicl.md](protocol-dicl.md)) fine-tuning helped on familiar receipts but not on
new sources. An AI-assisted audit of 140 disagreements on WildReceipt and CORU
([dicl-label-audit.md](../results/dicl-label-audit.md), not a human review) found that 54 were not reading errors:
label and answer were both acceptable (34) or the label was wrong (20). Datasets label the same receipt
differently: registered company name or the name printed at the top, address with or without the phone number,
total before or after rounding. A model trained on one convention is scored as wrong on another.

## Hypothesis

A reader fine-tuned on **convention pairs** (the same page shown twice with two different written labelling rules,
and the answer each rule requires) learns to follow written rules, including rules it never saw in training, better
than (a) the same model without fine-tuning, given the same rules, (b) standard fine-tuning, and (c) standard
fine-tuning plus a post-processor chosen on development data.

What is new, as far as a short search showed (a literature review must confirm it): guideline-following training
exists for text extraction (GoLLIE, ICLR 2024), and convention differences between receipt datasets have been noted
(arXiv 2512.09666). This study tests whether **same-image, different-rule pairs** teach a vision-language reader to
follow rules, and whether that transfers to real receipts. Novelty is claimed only if the pre-set criteria below are met.

## Model and training

Qwen3-VL-2B-Instruct, revision `89644892e4d85e24eaac8bacfd4f463576704203`, BF16, LoRA r16/α32/dropout 0.05 on the
language layers, AdamW 1e-4, 5% warm-up then cosine, 8 answers per optimiser step, 2 epochs, 524,288-pixel cap,
greedy decoding, at most 256 new tokens. Configuration: `configs/experiments/conv.json`.

| Arm | Synthetic pages | Prompt | Answers per page per epoch |
|---|---|---|---|
| **R** (convention pairs) | 800 | written rules | 2, with two different conventions, in the same optimiser step |
| **U** (unpaired) | 1,600 (the 800 of R plus 800 more) | written rules | 1, one convention |
| **S** (standard) | 1,600 (same as U) | standard request, no rules | 1, the default convention |

Every arm also trains on the same real pages as the previous study (CORD 362, SROIE 260, FATURA 300; R and U with
the dataset's written rule card, S with the standard request). Every arm makes 2,522 answers per epoch, so arms have
the same number of optimiser steps and supervised answers. Conventions are drawn again in each epoch. R and S are
trained with seeds 1 and 2, U with seed 1. Training and evaluation order: R-s1, S-s1, R-s2, S-s2, U-s1, so a time limit cuts the secondary arm first.

## Synthetic pages and conventions

A new renderer (`src/trustdoc/conv/pages.py`) draws receipts with a top name, sometimes a separate registered-company
line with a registration number, street, sometimes an area line, postcode and city, sometimes a telephone line,
items, subtotal, tax, sometimes a service charge, the bill total, sometimes a rounding adjustment and a voucher with
a separate amount due, cash and change. All money is exact. Only fonts installed on both the login and GPU nodes are
used, and a missing font stops the job (Amendment 3 of the previous study). All degradation parameters are drawn
before the pixel noise, so a page's degradation does not depend on its height (Amendment 4). A pair uses one page,
not two, so the pages in a pair are identical.

Each field has options. Training uses the first options; **novel options never appear in training**.

| Field | Default | Other training options | Novel (evaluation only) |
|---|---|---|---|
| company | name printed at the top, as printed | registered-company line without its number; top name without legal ending | registered name without legal ending |
| address | street, area, postcode and city, no phone | street line only; full address followed by the phone number | postcode and city only |
| date | as printed | YYYY-MM-DD; DD/MM/YY | MM/DD/YYYY |
| total | amount due after rounding and vouchers | bill total before rounding and vouchers | subtotal before tax and service charge |

Each option has three wordings used in training and one wording used only in evaluation. A field is a **switch**
field for a request when the requested option's value differs (after normalisation) from the default option's
value; otherwise it is a **no-op** field. Training pairs in R differ in at least one field.

Training layouts 0–5; evaluation layouts 6 and 7 with typefaces and total-line wording not used in training.

## Real data

- Training and regression: CORD, SROIE and FATURA, reusing the previous study's splits and images.
- **Fresh documents**: 400 WildReceipt documents from the official training list and 400 CORU documents, taken in the
  previous study's fixed order after the documents it used, skipping any near-duplicate of a document used before.
  Nobody has looked at them. These sources were inspected in the previous study, so they are fresh documents from
  known sources, not an independent new source.
- **Rule cards** (one written rule per field and dataset, in `src/trustdoc/conv/rules.py`) were written before
  submission from the training labels (CORD, SROIE, FATURA) or from the pool documents and the earlier audit
  (WildReceipt, CORU). Fresh documents were not used.
- Choosing set for post-processors: WildReceipt pool (296) and CORU pool (195).

## Evaluation

Models: frozen (F), R-s1, S-s1, R-s2, S-s2, U-s1, and, if time remains, the frozen Qwen3-VL-8B 4-bit model as a
reference (not part of any criterion).

| Set | Documents | Requests per document |
|---|---|---|
| Synthetic evaluation (layouts 6–7) | 300 | standard; trained options with evaluation wording; at least one novel option |
| Fresh real | 800 | standard; rule card |
| Choosing set | 491 | standard; rule card |
| Regression (CORD, SROIE development and replication) | 424 | standard; rule card |

Score: exact match after the previous study's normalisation (`trustdoc.dicl.fields.canon`), unparseable output
counted wrong. Post-processor for a model's standard answers: for each dataset and field, the best of a fixed list
(unchanged; remove a legal ending; remove a phone number) on the choosing set. On synthetic pages the comparison
post-processor is told which rule was requested and converts formats (legal ending, date order); it cannot change
which printed value was read.

## Gate before training

The frozen model answers 100 synthetic development pages with trained and novel options. If its accuracy on switch
fields is at least 90% for both, there is too little to learn: training is skipped and the report says so.

## Primary criteria (decided before any result)

Intervals are 98.33% cluster-bootstrap intervals (three primary comparisons, Bonferroni), resampling documents,
10,000 draws.

1. **Novel rules (synthetic).** On switch fields of novel options, R-s1 is better than F and better than S-s1 given
   the same rules (lower bound > 0 for both), and R-s2 beats S-s2 in the point estimate.
2. **Fresh real documents.** R-s1 with the rule card is better than S-s1's best configuration, chosen on the choosing
   set among {standard, standard + chosen post-processor, rule card} (lower bound > 0).
3. **No harm.** On the regression set R-s1 with the rule card is at most 1 point below S-s1 with the standard request
   (point estimate).

Verdict: **supported** if 1, 2 and 3 hold; **rule following on synthetic pages only** if 1 and 3 hold but not 2;
**not supported** otherwise; **stopped at the gate** if the gate stops training; **incomplete** if a model
needed for a criterion was not evaluated.

## Secondary analyses (reported, no claim)

Trained options with new wording; no-op fields (R must not change values that do not need changing: a drop of more
than 2 points against S-s1 is reported as a shortcut); format against content options; U against R (does pairing
matter); standard request for R; seed agreement; the 8B reference; per field and per dataset.

## Budget and failure handling

One GPU job (`td-c-study`) after the queued study jobs, so only one GPU job runs at a time. Time limit 780 minutes;
the submitter refuses if used plus reserved GPU time would pass the 72-hour cap. Stages resume from their own files;
a correctness failure exits 4 and is not retried. The report is written from whatever finished, and marks missing
parts.

## Limitations known in advance

Fresh documents come from inspected sources; rule cards were written by the AI assistant, not a person; one model
family is trained; synthetic conventions are a simplification of real ones. A new, unseen source and a human label
check are needed before any publication claim.

## Amendment 1 (2026-12-09, found while training was running, before any trained model was evaluated)

**Fewer fresh CORU documents.** The CORU archive held only 120 unused documents with a labelled total that are
not near-duplicates of documents used before (536 had no total, 10 were near-duplicates, 4 were unreadable). The
fresh set is therefore 400 WildReceipt and 120 CORU documents, not 400 and 400. Criteria and analyses are
unchanged; criterion 2 is pooled over both sources and so is weighted towards WildReceipt. Seen in
`runs/conv/data/summary.json`; only the gate's frozen-model answers existed at that point.
