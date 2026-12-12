#!/usr/bin/env python3
"""Control for the post hoc 'without the flagged fields' check (CPU only; run with .venv-ll).

Flips occur only where the two labels differ, and the anomaly score flags fields whose label looks unlikely, so removing
the flagged fields removes most fields with differing labels by construction. The control removes the same number of
fields at random, with the same split into fields with differing and identical labels, and asks how often T1 falls as far
as it does without the flagged fields. Writes docs/results/lsens-flag-control.json and .md.
"""

import json
from pathlib import Path
import sys

import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "labellens"))
from labellens.core import anomaly, scoring, table  # noqa: E402

DRAWS = 10000
SEED = 20261211


def main():
    t = table.read((PROJECT / "runs/lsens/tables/twins.csv").read_text())
    records = anomaly.triage(t)["records"]
    review = json.loads((PROJECT / "docs/results/lsens-anomaly-review.json").read_text())
    threshold = review["threshold"]["threshold"]
    flagged = {(r["item_id"], r["field"]) for r in records if r["score"] >= threshold}
    differ = {(r["item_id"], r["field"]) for r in records if not r["labels agree"]}
    keys, n, flip = [], [], []
    for item in t.items:
        keys.append(item.key)
        n.append(len(t.models))
        flip.append(sum(item.right(m, "A") != item.right(m, "B") for m in t.models))
    n, flip = np.array(n, float), np.array(flip, float)
    is_flag = np.array([k in flagged for k in keys])
    is_diff = np.array([k in differ for k in keys])
    total = flip.sum() / n.sum()
    kept = ~is_flag
    observed = flip[kept].sum() / n[kept].sum()
    rng = np.random.default_rng(SEED)
    n_fd, n_fa = int((is_flag & is_diff).sum()), int((is_flag & ~is_diff).sum())
    idx_d, idx_a, idx_all = np.flatnonzero(is_diff), np.flatnonzero(~is_diff), np.arange(len(keys))
    matched, anyrandom, diffonly = [], [], []
    for _ in range(DRAWS):
        drop = np.concatenate([rng.choice(idx_d, n_fd, replace=False), rng.choice(idx_a, n_fa, replace=False)])
        m = np.ones(len(keys), bool)
        m[drop] = False
        matched.append(flip[m].sum() / n[m].sum())
        m = np.ones(len(keys), bool)
        m[rng.choice(idx_all, int(is_flag.sum()), replace=False)] = False
        anyrandom.append(flip[m].sum() / n[m].sum())
        m = np.ones(len(keys), bool)
        m[rng.choice(idx_d, n_fd, replace=False)] = False
        diffonly.append(flip[m].sum() / n[m].sum())
    def summ(x):
        x = np.array(x)
        return {"mean": float(x.mean()), "p2.5": float(np.percentile(x, 2.5)), "p97.5": float(np.percentile(x, 97.5)),
                "share at or above the observed": float((x >= observed).mean())}
    out = {"threshold": threshold, "fields": len(keys), "flagged": int(is_flag.sum()),
           "flagged with differing labels": n_fd, "flagged with identical labels": n_fa,
           "fields with differing labels": int(is_diff.sum()), "T1 all fields": float(total),
           "T1 without the flagged fields": float(observed), "draws": DRAWS, "seed": SEED,
           "control, same split (differing + identical)": summ(matched),
           "control, same number of fields at random": summ(anyrandom),
           "control, same number of differing fields only": summ(diffonly),
           "differing fields left after flagged removal": int((is_diff & kept).sum())}
    (PROJECT / "docs/results/lsens-flag-control.json").write_text(json.dumps(out, indent=1))
    pc = lambda v: f"{100 * v:.1f}"
    L = ["# Control for 'without the flagged fields' (post hoc, not pre-registered)", "",
         f"T1 over all {out['fields']} fields: {pc(total)}%. Without the {out['flagged']} flagged fields: {pc(observed)}% "
         f"({out['differing fields left after flagged removal']} of {out['fields with differing labels']} fields with differing labels remain). "
         f"The flagged fields are {n_fd} with differing labels and {n_fa} with identical labels.", "",
         f"Control ({DRAWS} random draws, seed {SEED}): remove the same number of fields at random and re-compute T1 (point estimates).", ""]
    for key in ("control, same split (differing + identical)", "control, same number of differing fields only", "control, same number of fields at random"):
        s = out[key]
        L.append(f"- {key.replace('control, ', '')}: mean {pc(s['mean'])}%, 95% of draws [{pc(s['p2.5'])}, {pc(s['p97.5'])}]; "
                 f"share of draws at or above the observed {pc(observed)}%: {100 * s['share at or above the observed']:.1f}%.")
    (PROJECT / "docs/results/lsens-flag-control.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
