# LabelLens

How much of a benchmark score belongs to the label set rather than to the model? LabelLens scores the same model
answers against two label sets of the same documents, shows how far scores and rankings move, and ranks fields for
human review where the models agree on a value that matches neither label.

## Results (receipt extraction, five small vision-language models)

3,063 of 4,611 ReceiptBench shop receipts are copies of WildReceipt, CORU or SROIE images, so each carries two
separately produced human label sets. Five frozen models answered 1,005 of them. The numbers below are generated from
`docs/results/lsens-analysis.json` by `scripts/readme_assets.py`; the same numbers are in `docs/results/DIGEST.md`.

<!-- results:start -->
Answers that flip between right and wrong with the label set: **8.9 points**, 99% interval [7.7, 10.2] (T1). Significant ranking reversals: **0 of 30** model pairs (T2).

| Model | Under source labels (A) % | Under ReceiptBench labels (B) % | Strict % [95%] | Lenient % [95%] | Width |
|---|---|---|---|---|---|
| Qwen3-VL-8B (4-bit) | 84.9 | 87.5 | 81.0 [79.5, 82.5] | 91.4 [90.2, 92.6] | 10.4 |
| Qwen3-VL-2B | 83.5 | 85.1 | 79.4 [77.8, 81.0] | 89.1 [87.8, 90.4] | 9.7 |
| InternVL2.5-2B | 79.8 | 81.3 | 76.0 [74.5, 77.6] | 85.0 [83.6, 86.5] | 9.0 |
| LLaVA-OV-7B (NF4) | 77.5 | 80.3 | 74.7 [73.0, 76.4] | 83.2 [81.7, 84.8] | 8.6 |
| SmolVLM2-2.2B | 60.9 | 60.9 | 57.5 [55.5, 59.5] | 64.3 [62.4, 66.2] | 6.8 |

![Interval per model](docs/interval-chart.png)

### Extract benchmark

| Model | p50 ms | p95 ms | Receipts/min | Peak GPU memory MiB | Exact match % (company, date, total) |
|---|---|---|---|---|---|
| Qwen3-VL-2B in FP16 | 2055 | 3090 | 24.6 | 10068 | 84.7 (73.0, 88.0, 93.0) |
| Qwen3-VL-8B (4-bit) in FP16 | 6037 | 8279 | 9.4 | 9850 | 85.3 (75.0, 92.0, 89.0) |

100 fixed receipts (seed 20261210), GPU: NVIDIA GeForce RTX 2080 Ti. Peak memory includes the share vLLM reserves.

![Extract latency](docs/benchmark-chart.png)
<!-- results:end -->

Strict = right under both label sets; lenient = right under either; the width of [strict, lenient] is the share of
answers that flip with the choice of labels. A pair is robustly ordered when one model's strict score is above the
other's lenient score.

## Run it

**Audit mode (CPU, no model, no dataset).** Takes a CSV with one row per answer:
`item_id, field, model, answer, label_set_A, label_set_B` and optionally `group`, `answer_logprob`,
`label_a_logprob`, `label_b_logprob`, `label_set_A_alternatives`, `label_set_B_alternatives` (separated by ` || `).
Without the log-probability columns the anomaly score falls back to model consensus and says so. Any number of
models works; a consensus needs 80% of them by default (4 of 5, as in the paper), adjustable in the app.

```bash
docker compose -f labellens/docker/compose.yaml --profile audit up --build      # http://localhost:7860
# without Docker:
cd labellens && pip install -r requirements-audit.txt && python -m app.main
```

**Extract mode (one NVIDIA GPU, local).** FastAPI + vLLM 0.11.0 (torch 2.8.0, CUDA 12.8; exact versions in
`requirements-extract.lock`) return company, date, address and total for an uploaded receipt, with a switch between
Qwen3-VL-2B (BF16) and Qwen3-VL-8B (4-bit) and the measured latency. Uploads are limited to 20 MB; requests to one
model are served one at a time.

```bash
docker compose -f labellens/docker/compose.yaml --profile extract up --build    # app :7860, API :8000
curl -F image=@receipt.jpg -F model=2b http://localhost:8000/extract
```

The shop-name style switch ("shortest" / "full") is offered only for models where the pre-registered steering test
(D3) passed; set `LABELLENS_STEERING` to those models (for example `qwen3vl-2b`; an unknown name stops the service
at start-up).

On a Slurm cluster without Docker, one script starts the service as a GPU job, opens the app once the model has
loaded, and cancels the job on Ctrl+C:

```bash
cd labellens
VLLM_PYTHON=/path/to/vllm-env/bin/python APP_PYTHON=/path/to/app-env/bin/python bash scripts/start_extract.sh 2b
```

**Command line.** `python -m labellens.cli audit answers.csv --out report.json` prints the headline numbers and
writes the full summary and review queue.

Tests: `PYTHONPATH=. python -m unittest discover -s tests` (core, app, service, Docker allow-lists, and drift tests
that fail when the saved results and the digest disagree).

## Screenshots

| | |
|---|---|
| ![Summary](docs/screenshots/summary-desktop-light.png) | ![Intervals](docs/screenshots/intervals-desktop-light.png) |
| ![Anomalies](docs/screenshots/anomalies-desktop-light.png) | ![Intervals, dark](docs/screenshots/intervals-desktop-dark.png) |

All tabs at desktop and phone width, light and dark: `docs/screenshots/`. The app ships only synthetic example data.

## Limits

- It measures label sensitivity; it does **not** decide which label set is correct.
- Anomaly flags are **candidates for human review**, not verified label errors. On the paper's receipts, one person
  (the author) reviewed 200 fields: a threshold calibrated on one half had a precision of 78.4% [62.8, 88.6] on the
  other half and flagged 36.0% of all fields. That is one reviewer and 100 fields per half; the signal is the models'
  likelihood of each label, and model consensus alone was no better than chance. Load `lsens-anomaly-review.json` in
  the Anomalies tab to see it (`scripts/lsens/anomaly_review.py` in this repository).
- Contamination was tested only as pre-registered (B1: twins against non-matched receipts with difficulty strata);
  that test is weak, and a difference cannot separate contamination from a difference in sources.
- The receipt results cover five small models, two in 4-bit, on 1,005 receipts; the twin matches were found by an
  automatic rule that a person has not yet checked.
- Docker images were written and tested by simulation (allow-lists) on a cluster without Docker access; CI builds
  them.
- No third-party receipt image or label is included; dataset licences (WildReceipt, CORU, SROIE, ReceiptBench) apply
  to anyone who rebuilds the tables.
