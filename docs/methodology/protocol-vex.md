# Protocol: verify and escalate (VEX)

Written 2026-12-09, before the ReceiptBench test split was drawn and before any model answered a ReceiptBench
receipt. Changes after submission are dated amendments.

## Questions

1. **Signals.** Do signals that need no extra model call (token probabilities of the 2B answer, missing values and
   the arithmetic check) find the 2B model's errors as well as sampling the answer three times?
2. **Escalation.** Does sending only the documents those signals mark as uncertain to the 8B model give almost the
   8B model's accuracy, and more than escalating random documents?
3. **Risk control on a new source.** Does an accept threshold set on earlier sources keep the error rate among
   accepted fields at the target on an unseen source?

## Models and passes

Qwen3-VL-2B-Instruct (revision `89644892e4d85e24eaac8bacfd4f463576704203`, BF16) and Qwen3-VL-8B-Instruct 4-bit
(`unsloth/Qwen3-VL-8B-Instruct-bnb-4bit`, revision `10d842936325905934ea24e64325d774693f166e`). No training.
Requests: the earlier standard request (`trustdoc.dicl.demos.request`, no examples) for the fields of the document's
source, and an amounts request (total, subtotal, tax, cash, change). Greedy decoding unless stated, at most 256 new
tokens.

| Pass | Model | Image cap (pixels) | Use |
|---|---|---|---|
| `small` | 2B, greedy, token log-probabilities kept | 524,288 | The answer; probability signals |
| `amounts` | 2B, greedy | 524,288 | Arithmetic check of the total |
| `sample` | 2B, 3 samples, temperature 0.7, top-p 0.95 | 524,288 | Self-consistency (baseline signal) |
| `sharp` | 2B, greedy | 1,200,000 | Resolution agreement (secondary signal) |
| `large` | 8B 4-bit, greedy | 524,288 | Escalation target; agreement check |

## Data

- **Earlier-source calibration set** (`source-cal`): up to 400 WildReceipt, 300 CORU, 126 SROIE and 200 CORD
  documents already used by earlier studies (their labels are development data here).
- **ReceiptBench** (Hugging Face `T0rl/ReceiptBench`, revision `2e20fb6c4a482f1b61d68cf250be297c49f196b5`, MIT tag):
  PurchaseTicket, DiningPurchaseTicket and DiningTicket images with a normalised total. A receipt is removed if its
  image is a near-duplicate (difference hash within 4 bits) of **any** image of CORD, SROIE, WildReceipt, CORU or
  FATURA, or of another kept ReceiptBench receipt. The rest are ordered by a fixed hash: the first 300 form
  `rb-cal` (in-domain calibration), the next 1,200 form `rb-test`. Nobody looks at `rb-test` labels before the report.
- Labels: a receipt is skipped if its normalised total is missing or zero, or disagrees with the printed total
  after normalisation. Total = `orig_total` or `std_total`; date = `orig_invoice_time` (as printed); merchant = any entry of
  `seller_name`. Receipts in Egyptian pounds are also reported separately.

## Scoring

Exact match after the earlier normalisation (`trustdoc.dicl.fields.canon`): a total is right if it matches the
printed or the normalised label; a date if it matches the printed label (secondary: the same calendar date as
`std_invoice_time` under some reading of the printed order). Unparseable output is wrong. Primary fields: total and
date. Merchant is secondary.

## Risk scores (fitted on the calibration set only)

Logistic regression on fields of `source-cal`, predicting a wrong 2B answer, one model per score:

- **F (free):** mean and minimum token log-probability of the value, value missing, arithmetic check state
  (totals), field indicator. Needs only `small` and `amounts`.
- **S (self-consistency):** share of the three samples that match the greedy answer, field indicator.
- **A (all 2B):** F plus S plus agreement with `sharp`.
- **V (verify):** 2B–8B agreement (needs `large`).

## Primary criteria (rb-test, total and date fields)

98.33% cluster-bootstrap intervals over documents (three comparisons, Bonferroni), 10,000 draws.

- **P1 (free signals are enough).** AUROC(F) − AUROC(S) has a lower bound above −0.02.
- **P2 (escalation follows the signal).** A document is escalated if its highest F-score over total and date is
  above the threshold that escalates 30% of `source-cal` documents; escalated documents take the 8B answers.
  Accuracy of this cascade minus the expected accuracy of escalating random documents, in the same share as the
  cascade escalated on `rb-test`, has a lower bound above 0.
- **P3 (close to the large model).** Accuracy of the P2 cascade minus accuracy of the 8B model alone has a lower
  bound above −1.0 point.

Verdict: **supported** if P1, P2 and P3 hold; **escalation works, sampling needed** if P2 and P3 hold but not P1;
**signal works, cascade loses accuracy** if P2 holds but not P3; **not supported** if P2 fails; **incomplete** if a
pass needed for a criterion is missing.

## Question 3 (reported with a fixed rule, no hypothesis)

For target α = 5%, the accept threshold on score F is chosen on primary fields of the calibration set from a grid of
thresholds that accept 10%, 15%, …, 100% of its fields, tried in that order: the last threshold before the first
whose 95% one-sided Clopper–Pearson upper bound of the error rate among accepted fields exceeds α. Reported on `rb-test`: coverage and realized risk with a 95% document bootstrap interval;
**holds** if realized risk ≤ α and the upper bound ≤ 1.5α, otherwise **violated**. Repeated with the threshold set
on `rb-cal` (in-domain) and for the rule "accept when 2B and 8B agree".

## Secondary (no claim)

AUROC of every score per field and source; risk–coverage curves; cascades at 10–50% escalation; rescues
(8B right where 2B was wrong) and harms (the reverse); measured GPU-seconds per document; merchant; Egyptian-pound
receipts; lenient date match.

## Budget and failure handling

Data job without a GPU, then one GPU job (480 minutes) only if the data job succeeds. The GPU job runs all 2B passes
before the 8B pass and resumes from its files; the report is written from whatever finished. If valid output of
`small` on `source-cal` is below 95%, the job stops before the test set (correctness failure).

## Limitations known in advance

ReceiptBench images may come from public sources beyond the five checked; calibration documents were inspected in
earlier studies; one model family; merchant labels follow ReceiptBench's own convention.
