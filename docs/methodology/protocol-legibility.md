# Follow-up test: does copying appear without the warning, or when the value is hard to read?

Version 1, 2026-12-08. Requested after the problem gate of
[`protocol-dicl.md`](protocol-dicl.md) was not passed (0 of 851). Written before
any request of this test was run. **Exploratory, development documents only.**
It does not reopen the primary hypothesis and trains nothing.

## Design

Frozen Qwen3-VL-2B (same revision, BF16, 524,288 pixels, greedy).

| Factor | Levels |
|---|---|
| Target legibility | clear; blurred (Gaussian radius 0.18 of the region height); heavily blurred (0.35); hidden (grey box) |
| Demonstration | none; conflicting values (as in the main study) |
| Warning | as in the main study; removed (no "different purchase" in the system message or headings) |

The task instruction still says to copy values from the image in both warning
levels.

Documents: the 100 rendered development receipts (x0), each of the four fields
degraded in turn; and the 98 CORD development receipts, with the total
degraded. For rendered receipts every printed place that reveals the field is
degraded (for the total: subtotal, tax, total, cash and change), found by
re-rendering with that text removed. For CORD the annotated total and every OCR
line containing the same amount are degraded; an occurrence the OCR missed
would remain, so CORD "hidden" is a weaker manipulation.

**Totals can be recomputed.** Line items stay visible, so a hidden total can
often be derived (item sum plus tax, or on CORD cash minus change). A right
total on a hidden page is therefore not evidence of guessing. Company, address
and date cannot be derived this way; they are also reported separately.

## Measures

Per cell, over (document, degraded field): copy rate (prediction equals a shown
wrong value), exact match, abstention (null) and other wrong answers. Without a
demonstration, the "copy rate" counts coincidences with the same wrong values
and is the baseline for guessing.

**Reading rule, set now:** copying is present in a cell with conflicting
demonstrations if the rate is at least 3% with at least 15 events and the
paired difference from the no-demonstration baseline has a 95% interval above
zero (bootstrap over documents). No multiplicity correction; the cells are
reported in full.

## Prior work

arXiv 2611.23127 crosses blur with a conflicting retrieved document about the
**same** item (closed-vocabulary questions). arXiv 2612.00531 crosses
down-scaled target crops with conflicting arithmetic in the **same** document.
Neither was found to test values shown from a **different** document in receipt
field extraction. Both were read only partly, and the search was limited; no
claim of being first is made.
