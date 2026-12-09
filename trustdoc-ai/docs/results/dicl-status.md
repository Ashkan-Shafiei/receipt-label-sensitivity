# Qwen study: status

## Stages
| Stage | State | Job | Commit |
|---|---|---|---|
| diagnose | passed | 102963 | ffdc098 |
| evaluate | passed | 102965 | ffdc098 |
| prepare | passed | 102962 | ffdc098 |
| report | running | 102966 | ffdc098 |
| train | passed | 102964 | ffdc098 |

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
