# TrustDoc AI

TrustDoc is a research prototype that studies when examples from other documents help a frozen model extract fields and when those fields need review. It checks syntax, field types and evidence from the target document independently. It is not validated for production use.

```mermaid
flowchart LR
    A[Target document] --> B[OCR or frozen Qwen]
    A --> C[Target OCR spans]
    D[Training references or glossary] --> B
    B --> E[Schema validation]
    E --> F[Source validation and selection]
    C --> F
    F --> G[Extracted fields or review]
```

<!-- recovery-status:start -->
## Current status (recovery study)

An audit found that two headline results do not hold. A repaired re-test is in progress; no new result is claimed yet.

| Historical study | Image only | Structure examples | Full examples | Status |
|---|---:|---:|---:|---|
| CVEG 2.0 SROIE development, 252 fields | 49.60% | 58.73% | 59.52% | Confounded by output typing |
| CVEG 2.1 SROIE official test, 1,444 fields | 43.70% | 53.95% | 56.44% | Confounded by output typing; the structure gain falls to +0.48 pp once corrected |
| CVEG 2.1 CORD official test, 32 totals | 12.50% | 12.50% | 12.50% | **Invalid**: the model copied the request; no arm extracted |

[Integrity report](trustdoc-ai/docs/audit/scientific-integrity-report.md) · [Recovery protocol](trustdoc-ai/docs/recovery/protocol.md) · [Reproduce](trustdoc-ai/docs/recovery/reproduce.md)
<!-- recovery-status:end -->

Earlier study notes, kept as history: [CVEG 2.0](trustdoc-ai/docs/development-results.md) · [CVEG 2.1](trustdoc-ai/docs/followup-v21-results.md) · [CVEG 3.0](trustdoc-ai/docs/cveg3/README.md) · [CUAD](trustdoc-ai/docs/cuad/README.md) · [Publication follow-up](trustdoc-ai/docs/publication/README.md). Their statements about retrieval benefit are superseded by the integrity report.

## Local demo

From `trustdoc-ai/`, use Python 3.11 and Tesseract with English trained data. The optional PDF path uses Poppler. Both services run locally.

```bash
python -m venv .venv-demo
. .venv-demo/bin/activate
python -m pip install -r requirements-demo.lock
python -m streamlit run scripts/demo_streamlit.py --server.address 127.0.0.1
```

[API and schema examples](trustdoc-ai/docs/cveg3/schema_examples.md) · [Research reproduction](trustdoc-ai/docs/cveg3/reproduce.md) · [Data and licenses](trustdoc-ai/docs/cveg3/data.md)
