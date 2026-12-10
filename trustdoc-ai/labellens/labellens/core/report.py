"""Everything the Audit tabs show, computed from one Table (pure Python + numpy)."""

from collections import Counter
from itertools import combinations

from labellens.core import anomaly, scoring


def default_k(models):
    """Models that must agree for a consensus: 4 of 5 in the paper, i.e. 80%, at least 2 (1 with one model)."""
    import math

    return min(len(models), max(2, math.ceil(0.8 * len(models))))


def summary(table, *, consensus_only=False, draws=2000, seed=20261210):
    items = [i for i in table.items if i.labels_agree()] if consensus_only else table.items
    models = table.models
    if not items:
        return {"empty": True, "reason": "no field left (the consensus subset is empty)"}
    scores = scoring.model_scores(items, models, draws=draws, seed=seed)
    stability = scoring.rank_stability(items, models, draws=draws, seed=seed)
    robust = scoring.robust_pairs(items, models, draws=draws, seed=seed)
    flip = scoring.pooled_flip(items, models, draws=draws, seed=seed, level=0.95)
    consensus, contested = scoring.consensus_split(table.items)
    agreement = {}
    for i in table.items:
        agreement.setdefault((i.group, i.field), []).append(i.labels_agree())
    kinds = Counter((i.field, anomaly.disagreement_kind(i)) for i in table.items if not i.labels_agree())
    return {
        "empty": False, "consensus only": consensus_only, "models": models, "groups": table.groups,
        "items": len({i.item_id for i in items}), "fields": len(items),
        "consensus fields": len(consensus), "contested fields": len(contested),
        "scores": scores, "stability": stability, "robust": robust, "flip": flip,
        "agreement": {f"{g}|{f}": {"group": g, "field": f, "fields": len(v), "agree": sum(v) / len(v)}
                      for (g, f), v in sorted(agreement.items())},
        "kinds": [{"field": f, "kind": k, "fields": n} for (f, k), n in kinds.most_common()],
        "warnings": table.warnings,
    }


def disagreements(table):
    """Contested fields with how many models match each label (for the table tab and the exports)."""
    rows = []
    for i in table.items:
        if i.labels_agree():
            continue
        a = sum(i.right(m, "A") for m in table.models)
        b = sum(i.right(m, "B") for m in table.models)
        neither = sum(not i.right(m, "A") and not i.right(m, "B") for m in table.models)
        rows.append({"item": i.item_id, "field": i.field, "group": i.group, "label A": i.label_a or "",
                     "label B": i.label_b or "", "kind": anomaly.disagreement_kind(i),
                     "models matching A": a, "models matching B": b, "models matching neither": neither})
    return sorted(rows, key=lambda r: (-abs(r["models matching A"] - r["models matching B"]), r["item"], r["field"]))


def takeaways(s):
    """One plain-language sentence per chart, computed from the data (used as chart titles)."""
    if s.get("empty"):
        return {}
    widths = [v["flip"]["estimate"] for v in s["scores"].values()]
    robust = len([x for x in s["robust"]["robustly ranked"] if x["robust with 95% support"]])
    changed = [p for p in s["stability"]["pairs"] if p["order changes"] or p["tie"]]
    worst = min(s["agreement"].values(), key=lambda a: a["agree"])
    top_kind = s["kinds"][0] if s["kinds"] else None
    total_kinds = sum(k["fields"] for k in s["kinds"])
    return {
        "forest": (f"Changing the label set moves each model's score by {100 * min(widths):.1f}\u2013"
                   f"{100 * max(widths):.1f} points"
                   + (f"; {robust} of {s['robust']['pairs']} pairs stay ordered" if s["robust"]["pairs"] else "")),
        "slope": ("One model: there is no ranking to compare" if len(s["models"]) < 2 else
                  "Every model keeps its place under both label sets" if not changed else
                  f"{len(changed)} model pair(s) change order or tie between the label sets")
                 + (f" (Kendall tau-b {s['stability']['Kendall tau-b']:.2f})"
                    if s["stability"]["Kendall tau-b"] is not None else ""),
        "heatmap": f"Labels agree least on {worst['field']} in {worst['group']} ({100 * worst['agree']:.1f}%)",
        "breakdown": ("The two label sets never disagree" if not top_kind else
                      f"Most disagreements are '{top_kind['kind']}' on {top_kind['field']} "
                      f"({top_kind['fields']} of {total_kinds})"),
    }


def pairs_text(models):
    return [f"{a} vs {b}" for a, b in combinations(models, 2)]
