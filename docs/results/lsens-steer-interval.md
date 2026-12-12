# Does the shop-name instruction narrow the [strict, lenient] interval? (post hoc, not pre-registered)

147 twins whose shop names differ, 4 models (qwen3vl-2b, internvl25-2b, smolvlm2-2b, qwen3vl-8b). Strict is 0 by construction (no answer can equal both names), so the interval is [0, lenient] and its width is the lenient score.

| Prompt | Strict | Lenient | Width |
|---|---|---|---|
| standard | 0.0 | 77.7 | 77.7 |
| shortest | 0.0 | 60.5 | 60.5 |
| full | 0.0 | 52.9 | 52.9 |

- Width, shortest minus standard: -17.2 points, 99% interval [-22.6, -11.7].
- Width, full minus standard: -24.8 points, 99% interval [-31.1, -18.7].
