# Qwen study: status

## Stages
| Stage | State | Job | Commit |
|---|---|---|---|
| diagnose | passed | 102963 | 7a1f11c |
| evaluate | passed | 102965 | 7a1f11c |
| prepare | passed | 102962 | 7a1f11c |
| report | running | 102966 | 7a1f11c |
| train | passed | 102964 | 7a1f11c |

## Claims allowed

- The frozen model copied conflicting demonstration values in 0.00% of development cases, below the pre-set threshold, so the dual-intervention losses were not trained.
- No claim about the proposed objective can be made: E10 or E6 has no completed evaluation.
- No new loss function is claimed. WildReceipt has no stated data licence. The counterfactual review panel has not been checked by a person unless the panel file records a reviewer.

## GPU use

**Not available:** Slurm accounting returned nothing on this node. Query it with `sacct` on the login node.

## Not run

- Qwen3-VL-8B (needs a new decision after the 2B result).
- Leave-one-loss-out ablations and DocVQA retention.
- DocILE and CUAD (outside this study).

## Added after the main report

The main diagnosis told the model in every condition that the example was a different purchase, so its zero copy count holds only under that warning. The follow-up found copying under: rendered, blurred, warned (20.0%); rendered, blurred, plain (20.5%); rendered, heavily blurred, warned (28.7%); rendered, heavily blurred, plain (25.5%); rendered, hidden, warned (27.5%); rendered, hidden, plain (26.0%). This is exploratory and was not part of the primary hypothesis. See [the follow-up results](dicl-legibility.md).

The GPU node lacked two font families, so training layouts 3 to 5 of the rendered receipts share one default typeface (Amendment 3 of the protocol). Held-out layouts used their own fonts.
