# TrustDoc AI

TrustDoc studies when examples from other documents help a frozen model extract fields and when those fields need review. The current workflow checks syntax, field types and evidence from the target document independently.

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

| Historical study | Image only | Structure examples | Full examples |
|---|---:|---:|---:|
| CVEG 2.0 SROIE development, 252 annotated fields | 49.60% | 58.73% | 59.52% |
| CVEG 2.1 SROIE official test, 1,444 annotated fields | 43.70% | 53.95% | 56.44% |
| CVEG 2.1 CORD official test, 32 scorable totals | 12.50% | 12.50% | 12.50% |

All values are normalized field exact match. The CVEG 2.1 learned router missed its development acceptance criteria. Both CORD augmentation arms fell back to the image-only result. CVEG 3.0 treats those two official test sets as previously examined. [CVEG 2.0](trustdoc-ai/docs/development-results.md) · [CVEG 2.1](trustdoc-ai/docs/followup-v21-results.md) · [CVEG 3.0](trustdoc-ai/docs/cveg3/README.md)

The separate CUAD extension evaluates clause spans on official contracts. The local demo supports a contract template with page evidence and review. [CUAD study](trustdoc-ai/docs/cuad/README.md)

The publication follow-up diagnoses the vision failure, compares pretrained baselines, and reports the counterfactual selection result. [Publication validation](trustdoc-ai/docs/publication/README.md)

## Local demo

From `trustdoc-ai/`, use Python 3.11 and Tesseract with English trained data. The optional PDF path uses Poppler. Both services run locally.

```bash
python -m venv .venv-demo
. .venv-demo/bin/activate
python -m pip install -r requirements-demo.lock
python -m streamlit run scripts/demo_streamlit.py --server.address 127.0.0.1
```

[API and schema examples](trustdoc-ai/docs/cveg3/schema_examples.md) · [Research reproduction](trustdoc-ai/docs/cveg3/reproduce.md) · [Data and licenses](trustdoc-ai/docs/cveg3/data.md)
