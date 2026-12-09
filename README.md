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

## Current focus: reading versus copying (Qwen3-VL study)

Retrieved examples put other documents' values in front of a model. This study asks whether a LoRA-adapted
Qwen3-VL-2B can be taught to read the page instead of copying them, using counterfactual receipts, and whether
field-level losses add anything over the same data with ordinary training.

**Result: the training idea could not be tested, and the follow-up studies were mostly negative.** The frozen model
did not copy shown values from readable pages (0 of 851), so there was nothing for the new losses to fix; copying
appeared only when the target value was blurred or hidden. Training helped on receipt types seen in training
(CORD/SROIE 88.7% → 92.3%) but not on new sources (WildReceipt/CORU 75.3% → 75.7%). Training a reader to follow
written labelling rules worked on generated receipts but not on real ones, and calibrating the rules only undid the
cost of a bad rule. A larger untrained model and a sharper image helped most. A later study compares models against
two human label sets of the same receipts: see
[`trustdoc-ai/docs/results/DIGEST.md`](trustdoc-ai/docs/results/DIGEST.md) for every study's headline and
[`trustdoc-ai/docs/app.md`](trustdoc-ai/docs/app.md) for the app. No label has been audited by a person.

```mermaid
flowchart LR
    P[Document page] --> Q[Qwen3-VL-2B + LoRA on language layers]
    R[Retrieved values from other documents] --> Q
    Q --> J[JSON fields, all marked for review]
    subgraph Training interventions
      A[Alter the shown values: answer must not change]
      B[Alter the page: answer must change]
    end
    A -.-> R
    B -.-> P
```

[Protocol](trustdoc-ai/docs/methodology/protocol-dicl.md) ·
[Related work](trustdoc-ai/docs/methodology/literature-novelty-matrix.md) ·
[Reproduce](trustdoc-ai/docs/experiments/reproduce-dicl.md) ·
[Earlier studies](trustdoc-ai/docs/historical/README.md)

<!-- recovery-status:start -->
## Current status (recovery study)

| Historical result | Status |
|---|---|
| SROIE: structure examples add 10 points over image only | **Invalid** as a retrieval effect: output-typing artifact |
| CORD test, 12.50% in all three arms | **Invalid**: the model copied the request; no arm extracted |
| CUAD text-rule span F1, full-example guidance above target-only | Verified arithmetic; project metric, not the publisher's |
| SmolVLM2 receipt replication | Inconclusive: dominated by fallback |

Confirmed under pre-registered rules:

- Full example guidance on cord/confirmation: +7.50 pp exact match, 95% interval [+3.00, +12.50]. Caveat (post-hoc): on the 24 receipts whose examples print the same total the gain is +29.17 pp, and on the other 176 it is +4.55 pp [+0.00, +9.09]
- Full-example guidance over target-only contract rules: +5.67 pp span F1, interval [+1.61, +10.27] (55 contracts)
- Repaired contract-page vision (natural_1310k) vs historical: +18.71 pp quote F1, interval [+9.29, +27.82]

Tested and not supported:

- Structure-only example guidance on cord/confirmation: -1.00 pp exact match, 95% interval [-4.50, +2.50] — no benefit may be claimed
- Structure-only example guidance on sroie/confirmation: -0.40 pp exact match, 95% interval [-4.55, +2.87] — no benefit may be claimed
- Full example guidance on sroie/confirmation: +1.59 pp exact match, 95% interval [-1.17, +4.74] — no benefit may be claimed
- Second family (internvl), structure-only example guidance on cord/confirmation: +0.50 pp, 95% interval [-4.00, +5.00] — no benefit may be claimed
- Second family (internvl), full example guidance on cord/confirmation: -2.00 pp, 95% interval [-7.00, +3.00] — no benefit may be claimed
- Second family (internvl), structure-only example guidance on sroie/confirmation: +0.40 pp, 95% interval [-2.94, +3.88] — no benefit may be claimed
- Second family (internvl), full example guidance on sroie/confirmation: +1.98 pp, 95% interval [-2.61, +6.56] — no benefit may be claimed
- Evidence-completeness selection vs static_V on cord/confirmation: +0.00 pp
- Evidence-completeness selection vs static_V on sroie/confirmation: +0.79 pp

[Integrity report](trustdoc-ai/docs/audit/scientific-integrity-report.md) · [Recovery results](trustdoc-ai/docs/recovery/results.md) · [Manuscript draft](trustdoc-ai/docs/recovery/manuscript.md) · [Reproduce](trustdoc-ai/docs/recovery/reproduce.md)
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

### Containers

`trustdoc-ai/docker/` holds a CPU image (web page, API, OCR), a GPU image (Qwen view) and an Apptainer recipe; run
`docker compose up --build` from `trustdoc-ai/`. The Docker files are tested for what they would contain but have not
been built yet; see [the app guide](trustdoc-ai/docs/app.md).

[API and schema examples](trustdoc-ai/docs/cveg3/schema_examples.md) · [Research reproduction](trustdoc-ai/docs/cveg3/reproduce.md) · [Data and licenses](trustdoc-ai/docs/cveg3/data.md)
