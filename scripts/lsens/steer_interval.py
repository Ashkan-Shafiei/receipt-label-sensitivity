#!/usr/bin/env python3
"""Does the shop-name instruction narrow the [strict, lenient] interval? (post hoc, CPU only; run with .venv-ll)

Re-reads the D3 answers that analyse.py already scores. On the twins used in D3 the two shop names differ, so no answer
can match both: strict is 0 by construction and the interval width equals the lenient score. Reports strict, lenient
and width per prompt, pooled over the models that ran, and the pooled difference in width against the standard prompt
with a 99% bootstrap interval over twins (same draws and seed as T3). Writes docs/results/lsens-steer-interval.json/.md.
"""

import json
from pathlib import Path
import sys

import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyse  # noqa: E402
from analyse import canon, jsonl, parsed_answers, scoring  # noqa: E402
from trustdoc.lsens.data import d3_twins, selected_twins  # noqa: E402

PROMPTS = ("standard", "shortest", "full")


def main():
    root = PROJECT / "runs/lsens/d3/raw"
    twins = d3_twins(selected_twins(PROJECT))
    ids = [t["rb_id"] for t in twins]
    models = [m for m in analyse.MODELS if (root / f"{m}.jsonl").is_file() and len(jsonl(root / f"{m}.jsonl")) >= 2 * len(twins)]
    per = {p: {"strict": [], "lenient": []} for p in PROMPTS}
    for m in models:
        got = parsed_answers(root / f"{m}.jsonl", lambda d: ["company"])
        std = parsed_answers(PROJECT / "runs/styles/raw" / f"{m}.jsonl",
                             lambda d: next(t["shared"] for t in twins if t["rb_id"] == d) if d in ids else [])
        for p in PROMPTS:
            source = std if p == "standard" else got
            s, l = [], []
            for t in twins:
                v = canon("company", (source.get((t["rb_id"], p)) or {}).get("company"))
                a, b = canon("company", t["source_fields"]["company"]), canon("company", t["rb_fields"]["company"])
                alts = {canon("company", x) for x in t["rb_alternatives"].get("company", [])}
                ra, rb = v is not None and v == a, v is not None and (v == b or v in alts)
                s.append(float(ra and rb))
                l.append(float(ra or rb))
            per[p]["strict"].append(s)
            per[p]["lenient"].append(l)
    arr = {p: {k: np.array(v) for k, v in per[p].items()} for p in PROMPTS}
    width = {p: (arr[p]["lenient"] - arr[p]["strict"]).mean(axis=0) for p in PROMPTS}  # per twin, mean over models
    draws = scoring.draws_for(len(twins), analyse.DRAWS, analyse.SEED)
    out = {"twins": len(twins), "models": models, "note": "post hoc, not pre-registered; strict is 0 by construction",
           "prompts": {}, "width difference vs standard": {}}
    for p in PROMPTS:
        out["prompts"][p] = {"strict": float(arr[p]["strict"].mean()), "lenient": float(arr[p]["lenient"].mean()),
                             "width": float(width[p].mean()),
                             "per model width": {m: float((arr[p]["lenient"][i] - arr[p]["strict"][i]).mean())
                                                 for i, m in enumerate(models)}}
    for p in ("shortest", "full"):
        d = width[p] - width["standard"]
        out["width difference vs standard"][p] = {"difference": float(d.mean()),
                                                  "interval99": scoring.interval(d[draws].mean(axis=1), 0.99)}
    (PROJECT / "docs/results/lsens-steer-interval.json").write_text(json.dumps(out, indent=1))
    pc = lambda v: f"{100 * v:.1f}"
    L = ["# Does the shop-name instruction narrow the [strict, lenient] interval? (post hoc, not pre-registered)", "",
         f"{len(twins)} twins whose shop names differ, {len(models)} models ({', '.join(models)}). Strict is 0 by construction "
         "(no answer can equal both names), so the interval is [0, lenient] and its width is the lenient score.", "",
         "| Prompt | Strict | Lenient | Width |", "|---|---|---|---|"]
    for p in PROMPTS:
        o = out["prompts"][p]
        L.append(f"| {p} | {pc(o['strict'])} | {pc(o['lenient'])} | {pc(o['width'])} |")
    L.append("")
    for p, o in out["width difference vs standard"].items():
        lo, hi = o["interval99"]
        L.append(f"- Width, {p} minus standard: {pc(o['difference'])} points, 99% interval [{pc(lo)}, {pc(hi)}].")
    (PROJECT / "docs/results/lsens-steer-interval.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
