# Protocol: label sensitivity follow-ups (LSENS): rank stability, intervals, consensus, contamination (B1), steering (D3), stronger models (B2)

Written 2026-12-10, before any analysis below was computed, before any model answered a request of B1, D3 or B2, and
before any person judged a case. Changes after that are dated amendments at the end. Follows
[protocol-styles.md](protocol-styles.md); the anomaly module is pre-registered separately in
[protocol-anomaly.md](protocol-anomaly.md).

Common settings. Data: the 1,005 selected STYLES twins and their 2,396 fields labelled in both sets (set A = the
source dataset's labels, set B = ReceiptBench's). "Right" means equal after the STYLES normalisation
(`trustdoc.dicl.fields.canon`; ReceiptBench's alternative seller names and normalised total count as set B, exactly as
in `trustdoc.styles.score`). Bootstrap: 10,000 draws over documents, seed 20261210, percentile intervals. Model
settings for new runs: images at most 524,288 pixels, greedy decoding, at most 256 new tokens, the STYLES user turn
(no system turn), the five STYLES models at their pinned revisions. No prompt is tuned on any label.

Wording note (Step 1, 2026-12-10): ReceiptBench does not say whether its annotators saw the source labels, so the two
sets are called "separately produced", not "independent". No criterion depends on independence.

## Part 1: analyses of the stored STYLES answers (no GPU)

### 2a Rank stability

- Per source (WildReceipt, CORU, SROIE) and pooled, the unrounded accuracy of each model under set A and under set B.
- Kendall tau between the two rankings, point value and bootstrap distribution (share of draws with tau < 1, 95%
  interval). Exact ties in the point estimates are reported as ties (tau-b).
- Per model pair and source: the point difference under A and under B, and the flip probability = share of draws in
  which the sign of the difference under A differs from that under B (ties counted as half).
- Decision on the abstract sentence "none of 30 model pairs changed order": it stays only if no pair on any source
  has a different order (or a tie) in the unrounded point estimates; otherwise it is replaced by "no model pair showed
  a significant reversal (T2)", with the count of point-order changes. Either way a dated amendment to
  protocol-styles.md records the decision.

### 2b Label-sensitivity interval

- Strict score = answer right under both sets; lenient = right under either. Per model, per source and pooled, with
  95% bootstrap intervals. Interval width = lenient minus strict = the model's flip rate.
- Robustly ranked pair (A over B): strict(A) > lenient(B) in the point estimates; "robust with 95% support" if this
  holds in at least 97.5% of draws. Counted per source and pooled out of 10 pairs.

### 2c Consensus subset

- Consensus fields: the two labels are equal after normalisation; contested: they differ. Per model accuracy on the
  consensus subset (strict = lenient there) and on contested fields under A, under B, strict and lenient, with 95%
  intervals; rankings on the consensus subset and their Kendall tau with the rankings under A and under B.

### 2d Model-free and answer-only anomaly signals

- S1, S4, S5, the four classes and the IsolationForest baseline exactly as in protocol-anomaly.md, on all 2,396 twin
  fields; counts per class, source and field.
- Cluster bootstrap by source image: the 1,005 selected twins were chosen with one ReceiptBench copy per source image,
  so for them the cluster bootstrap equals the document bootstrap; this is checked by counting distinct source images
  and stated. Where all 3,063 twins are used (label agreement), agreement rates get a 95% document bootstrap and a 95%
  cluster bootstrap by source image (2,756 clusters), both reported.

## Part 2: B1 contamination (GPU)

Question: do the five models score higher on twins (images also published in WildReceipt, CORU or SROIE) than on
ReceiptBench receipts that matched no public image? This is a weak, indirect detector: contamination detectors made for
language models are often unreliable for vision-language models, and twins and non-twins may come from different
sources (the confound). A difference is not proof of contamination.

- Twins: the 529 selected twins whose request listed exactly company, date and total (their stored STYLES answers;
  identical request text). Non-twins: 600 drawn at random (seed 20261210) from the 1,270 ReceiptBench shop receipts
  that matched no public image and have all three ReceiptBench fields; unreadable images are skipped and counted.
  Images are stored exactly as for the twins (resized to at most 1.2 MP, JPEG 92, then capped at 524,288 pixels).
- Score: ReceiptBench labels only (set B, with alternatives).
- Model-free difficulty proxies (fixed now): original pixel count; text lines (bands of dark rows in the binarised
  grey image at 1,000 px height: Otsu threshold, a row counts if at least 1% of its pixels are dark, bands of at least 3
  rows); label length (characters of the normalised label); field. Strata: field x tercile of pixel count x tercile
  of text lines x tercile of label length (terciles over twins and non-twins together, per field for label length).
- Statistic per model: standardised difference = sum over strata of w_s (acc_twin,s - acc_nontwin,s), w_s = share of
  twin fields in stratum s, over strata that hold both groups (dropped strata and their twin share are reported).
  Pooled = mean over the five models. Bootstrap resamples twins and non-twins separately by document, 99% intervals.
  The raw difference without strata is reported next to it.
- Verdict: **evidence consistent with contamination** if the pooled 99% lower bound exceeds 2.0 points and at least 4
  of 5 models have a positive point difference; **no evidence** if the pooled 99% upper bound is below 2.0 points;
  **inconclusive** otherwise. In every case the report states the confound and that the detector is weak.

## Part 3: D3 steerability (GPU)

Question: can an instruction choose the labelling style of shop names?

- Data: selected twins whose two company labels are in the relation "one name contains the other"
  (`trustdoc.styles.describe.kind`), company only. The short label is the shorter after `compact`.
- Two requests that differ only in the company description of the STYLES user turn:
  - shortest: "the name of the business that issued the document, in its shortest common form: the brand or trading
    name only, without legal suffixes (such as Ltd, Inc, Sdn Bhd), branch names, addresses or other lines"
  - full: "the name of the business that issued the document, in its full form exactly as printed: every line of the
    name, including legal suffixes (such as Ltd, Inc, Sdn Bhd) and the branch name if printed"
  These texts are fixed here and were not tried on any label.
- match-short = the answer equals the short label after normalisation.
- **T3** per model: the 99% bootstrap lower bound of (match-short rate under "shortest" minus under "full") exceeds
  2.0 points. Pooled over the five models as the primary statement; per model as secondary (used to decide the
  app's toggle). Also reported per prompt: accuracy under A, under B, strict, lenient, and match-short under the
  stored standard request.

## Part 4: B2 stronger models (GPU, optional, dropped first)

One stronger open model on the 1,005 twins with the STYLES settings; then T1, T2 (now 6 models, 15 pairs per source,
99.833% intervals unchanged) and the Part 1 measures are re-applied as a secondary analysis. The STYLES verdict stays
the pre-registered five-model one. Candidates in order, the first that passes a 4-document smoke test in 20 GB is used:
InternVL3.5-14B-HF (`OpenGVLab/InternVL3_5-14B-HF`, revision `226b96d5912e69159abc0384cefcbd51487fdce0`, NF4 at load),
then Qwen3-VL-8B-Instruct in BF16 (`Qwen/Qwen3-VL-8B-Instruct`, revision `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`).

## GPU limits

One job at a time through Slurm; the four jobs together request at most 615 minutes (plan cap: under 11 h of new GPU
time). Order: B1, teacher-forced scoring (protocol-anomaly.md), D3, B2.

## Amendment 1 (2026-12-10, before any D3 request was run): D3 set

"One name contains the other" is a kind of *disagreement*: the D3 set contains only twins whose two company labels
differ after normalisation and where one compacted name contains the other (identical names are excluded; the
helper `kind` alone would also accept them). No answer had been produced when this was written.

## Amendment 2 (2026-12-11, before any B1 or D3 request was answered): move to the RTX partition

On the user's instruction no further GPU work runs on the A100 partition. The teacher-forced job (td-l-tf) was
already running there and finishes on the A100 in BF16 (the user's choice), so S2 and S3 of all five models come from
one GPU and one precision. The first B1 job answered nothing: every model's smoke test failed because the image paths
of the non-twin sample were relative to the project folder while the job runs from an archived copy of the code
(fixed; no answer was produced, so no result was seen). Changes for B1 and D3, which now run on one RTX 2080 Ti (11 GB):

- **Precision.** The RTX 2080 Ti has no BF16 units (BF16 ran about 40 times slower in an earlier test), so models
  run in FP16, and 4-bit layers compute in FP16. Everything else (images, request text, greedy decoding, 256 tokens)
  is unchanged.
- **B1 compares like with like.** The stored STYLES twin answers come from the A100 in BF16, so the 529 twins are
  answered again in the B1 job on the same RTX in FP16, and B1 uses these answers, not the stored ones. Sample, strata,
  statistic, intervals and the 2.0-point margin are unchanged.
- **A model that does not fit.** A model whose smoke test fails (for example LLaVA-OV-7B, which ran out of memory on
  this GPU in an earlier test) is recorded and skipped, as before. B1's verdict then needs a positive difference for
  at least 4 of the models that ran (with 4 models: all 4, which is stricter than 4 of 5), and B1 is "not available"
  with fewer than 4 models. D3's pooled T3 is over the models that ran.
- **D3** compares two instructions answered on the same GPU, so the change of hardware does not enter T3. The
  standard-request baseline in the D3 table comes from the stored A100 answers and is labelled as such.
- **B2 is dropped**, as the plan allows for the optional part: neither candidate fits in 11 GB (InternVL3.5-14B in
  4-bit needs about 9 GB of weights before activations; Qwen3-VL-8B in BF16 about 17.5 GB).
- **Extract benchmark** runs on the RTX in FP16 and reports that precision next to each number.
- The plan's cap (under 11 h of new GPU time) and the project cap (72 h) are unchanged.

## Amendment 3 (2026-12-11, after the first D3 job failed and before D3 was rerun; no D3 answer has been analysed)

The first D3 job (103619) stopped after 3 min 40 s: InternVL2.5-2B ran out of GPU memory on a batch of 8 (one receipt
splits into many image tiles, and attention on a 11 GB card without flash kernels grows with the square of the tile
count). Qwen3-VL-2B had answered all 294 requests and InternVL2.5-2B 136. Changes, for D3 and for any later job:

- A batch that runs out of memory is retried one request at a time with identical settings (greedy decoding, same
  request text and image size). Rows answered this way carry `batch_fallback: true`. Batch size changes only the padding
  of the input, not the request.
- A request that does not fit even alone marks the model as not fitting: it is recorded in `failed/`, its partial file
  is set aside (`*.partial-oom.jsonl`), and the analysis uses the models with complete answers, as in amendment 2.
- The 136 InternVL2.5-2B answers already written are kept (same settings); the rerun resumes after them.
- B1 and the teacher-forced job were not affected (no batch ran out of memory there; LLaVA-OV did not fit at all and was
  skipped in both, as amendment 2 provides).
