# Label Sensitivity in Receipt Field Extraction

**An audit of two human label sets, five small vision-language models and a triage of label anomalies**

[![Tests](https://github.com/Ashkan-Shafiei/receipt-label-sensitivity/actions/workflows/ci.yml/badge.svg)](https://github.com/Ashkan-Shafiei/receipt-label-sensitivity/actions/workflows/ci.yml) [![LabelLens](https://github.com/Ashkan-Shafiei/receipt-label-sensitivity/actions/workflows/labellens.yml/badge.svg)](https://github.com/Ashkan-Shafiei/receipt-label-sensitivity/actions/workflows/labellens.yml)

How much of a benchmark score belongs to the labels rather than to the model? 3,063 of 4,611 ReceiptBench shop and
restaurant receipts are images already in WildReceipt, CORU or SROIE, so they carry two separately produced human
label sets. Five frozen models read 1,005 of them (company, date, total), and every answer is scored against both.

Paper source: [`paper/`](paper/) · App: [`labellens/`](labellens/) · Every result: [`docs/results/DIGEST.md`](docs/results/DIGEST.md)

## Results

- **Scores depend on the labels.** 8.9 points of answers are right under one label set and wrong under the other
  (99% interval [7.7, 10.2]).
- **No significant ranking reversal, but limited separation.** 0 of 30 model pairs show a significant reversal. The
  score intervals separate only the four pairs against SmolVLM2, so the order of the other four models is not
  established.
- **Label problems can be triaged.** In a review of 200 fields by the author, the share of confirmed label problems
  rose from 13.6% in the lowest score quartile to 92.0% in the highest.

| Model | Under source labels % | Under ReceiptBench labels % | Right under both % [95%] | Right under either % [95%] |
|---|---|---|---|---|
| Qwen3-VL-8B (4-bit) | 84.9 | 87.5 | 81.0 [79.5, 82.5] | 91.4 [90.2, 92.6] |
| Qwen3-VL-2B | 83.5 | 85.1 | 79.4 [77.8, 81.0] | 89.1 [87.8, 90.4] |
| InternVL2.5-2B | 79.8 | 81.3 | 76.0 [74.5, 77.6] | 85.0 [83.6, 86.5] |
| LLaVA-OneVision-7B (4-bit) | 77.5 | 80.3 | 74.7 [73.0, 76.4] | 83.2 [81.7, 84.8] |
| SmolVLM2-2.2B | 60.9 | 60.9 | 57.5 [55.5, 59.5] | 64.3 [62.4, 66.2] |

The twin matches come from an automatic rule that a person has not yet checked, and the review had one reviewer.

## The app: LabelLens

LabelLens shows how far scores and rankings move between two label sets, and ranks fields for human review. The
screenshots use the made-up example data that ships with it, not the results above.

![LabelLens summary: key numbers and main findings](labellens/docs/screenshots/summary-desktop-light.png)

**Score interval per model**

![Strict and lenient score per model](labellens/docs/screenshots/readme-intervals.png)

**Fields flagged for review**

![Anomaly classes per source](labellens/docs/screenshots/readme-anomalies.png)

**Extract mode: first run on a GPU**

![A made-up receipt and the four fields read from it](labellens/docs/screenshots/readme-extract.png)

The receipt is made up ([sample-receipt.png](labellens/examples/sample-receipt.png)). Qwen3-VL-2B on an RTX 2080 Ti read
its company, date, address and total correctly. The model does not check that an image is a receipt: given a made-up CV,
it returned an employer as the company, and a date and a total that are not on the page. This is one image of each and
says nothing about accuracy in general; speed and exact match on 100 receipts are in the
[LabelLens README](labellens/README.md).

## Quick start: audit your own answers (CPU, no model, no dataset)

```bash
git clone https://github.com/Ashkan-Shafiei/receipt-label-sensitivity.git && cd receipt-label-sensitivity/labellens
pip install -r requirements-audit.txt
python -m app.main            # web app on http://localhost:7860
```

The app takes a CSV of model answers with two label sets and ships with synthetic examples. Details, Docker profiles
and the command line: [`labellens/README.md`](labellens/README.md).

## Check the paper's numbers and figures

These steps use only the files in this repository (Python 3.11). The diagrams and the tests also need the DejaVu and
FreeFont typefaces (Debian or Ubuntu: `apt-get install fonts-dejavu-core fonts-freefont-ttf`).

```bash
pip install . -r requirements-report.lock
python scripts/digest.py                               # rebuild the results digest
python scripts/paper/check_numbers.py paper/main.tex   # every number must be in the digest or a protocol constant
python scripts/paper/paper_figures.py                  # charts
python scripts/paper/diagrams.py                       # diagrams
cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main
```

## Run the models

The GPU runs used Slurm on one NVIDIA A100 or RTX 2080 Ti. Versions: [`requirements-linux-cu128.lock`](requirements-linux-cu128.lock).
Datasets: [`docs/data.md`](docs/data.md). The stages, in order:

| # | Stage | Job script | Protocol |
|---|---|---|---|
| 1 | Copying study: data preparation, training, evaluation | `scripts/slurm/dicl/` | [dicl](docs/methodology/protocol-dicl.md) |
| 2 | Written labelling rules | `scripts/slurm/conv/` | [conventions](docs/methodology/protocol-conventions.md) |
| 3 | Rule calibration | `scripts/slurm/calib/` | [calibration](docs/methodology/protocol-calibration.md) |
| 4 | Hashes of known datasets and ReceiptBench sets | `scripts/slurm/vex/prepare.sbatch` | [vex](docs/methodology/protocol-vex.md) |
| 5 | Two label sets, five models | `scripts/slurm/styles/` | [styles](docs/methodology/protocol-styles.md) |
| 6 | Intervals, contamination, steering, anomaly scores | `scripts/slurm/lsens/` | [lsens](docs/methodology/protocol-lsens.md), [anomaly](docs/methodology/protocol-anomaly.md) |

**Not yet reproducible from a fresh download.** Stage 1 reads SROIE and CORD files and OCR output that earlier studies
produced; the code that made them is not in this repository. Later stages depend on stage 1. The job scripts also
expect this cluster's Slurm setup. Raw model answers and run outputs are not included.

## Repository layout

```
paper/        LaTeX source, bibliography and figures
docs/         protocols (methodology/), results (results/), data sources (data.md)
src/trustdoc/ Python package: data preparation, inference, scoring, analysis
scripts/      one folder per study, Slurm job scripts, paper checks and figures
configs/      pinned models, revisions and study settings
labellens/    audit web app and local extraction service
tests/        unit tests (python -m unittest discover -s tests, with PYTHONPATH=src)
```

## Pre-registration

Each protocol in [`docs/methodology/`](docs/methodology/) was committed before its results; later changes are dated
amendments, listed in the paper. The commit history was filtered for publication (unrelated files removed, commit
messages trimmed). Author dates are kept, and the commit IDs in the paper refer to this history.

## License

The code and documentation are under the [MIT License](LICENSE). The paper in `paper/` is not covered by it; all rights
in the paper are reserved. Third-party datasets and models, and any text taken from them, keep their own licenses.
