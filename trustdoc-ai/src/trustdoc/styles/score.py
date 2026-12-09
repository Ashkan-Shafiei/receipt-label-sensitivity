"""Scoring and the pre-set criteria of STYLES (docs/methodology/protocol-styles.md).

Twins: one model answer per image, scored against two independent human labels (source dataset and ReceiptBench).
Variants: native label against native-or-variant (tolerant) on the non-twin sets.
"""

from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from trustdoc.dicl.analyze import load_raw
from trustdoc.dicl.fields import canon
from trustdoc.response import read_response


def value_of(output, schema):
    response = read_response(output["raw"], schema, truncated=output["truncated"])
    return response, {f: (None if response.values.get(f) is None else str(response.values[f])) for f in schema}


def same(field, value, label, dataset):
    return value is not None and label is not None and canon(field, value, dataset) == canon(field, label, dataset)


def twin_records(twins, raw, model):
    """Per (twin, shared field): right under the source label, under ReceiptBench's, under either."""
    out = []
    for t in twins:
        output = raw.get(f"{t['rb_id']}|standard")
        if output is None:
            continue
        response, values = value_of(output, t["shared"])
        for f in t["shared"]:
            a = same(f, values[f], t["source_fields"][f], t["source"])
            b = same(f, values[f], t["rb_fields"][f], "receiptbench") or any(
                same(f, values[f], alt, "receiptbench") for alt in t["rb_alternatives"].get(f, []) if f != "date")
            agree = canon(f, t["source_fields"][f], t["source"]) == canon(f, t["rb_fields"][f], "receiptbench")
            out.append({"model": model, "doc": t["rb_id"], "source": t["source"], "field": f, "source_right": float(a),
                        "rb_right": float(b), "either": float(a or b), "labels_agree": agree,
                        "valid": float(response.valid)})
    return out


def variant_records(rows, raw, model):
    out = []
    for row in rows:
        for kind in ("standard", "card"):
            output = raw.get(f"{row['id']}|{kind}")
            if output is None:
                continue
            response, values = value_of(output, row["schema"])
            for f in row["schema"]:
                native = same(f, values[f], row["fields"][f], row["dataset"])
                tolerant = native or any(same(f, values[f], v, row["dataset"]) for v in row["variants"].get(f, []))
                out.append({"model": model, "doc": row["id"], "dataset": row["dataset"], "kind": kind, "field": f,
                            "native": float(native), "tolerant": float(tolerant), "valid": float(response.valid),
                            "has_variant": f in row["variants"]})
    return out


def bootstrap(groups, statistic, draws, level, seed=11):
    rng = np.random.default_rng(seed)
    point = statistic(groups)
    values = [statistic([groups[i] for i in rng.integers(0, len(groups), len(groups))]) for _ in range(draws)]
    values = [v for v in values if v is not None]
    tail = 100 * (1 - level) / 2
    low, high = np.percentile(values, [tail, 100 - tail])
    return {"estimate": point, "interval": [float(low), float(high)], "level": level, "documents": len(groups)}


def documents(records, key="doc"):
    groups = defaultdict(list)
    for r in records:
        groups[r[key]].append(r)
    return [groups[k] for k in sorted(groups)]


def pair_difference(records, a, b, metric):
    """Per-document payloads with both models; statistic: mean metric of a minus mean of b."""
    by = defaultdict(dict)
    for r in records:
        by[(r["doc"], r["field"])][r["model"]] = r[metric]
    groups = defaultdict(list)
    for (doc, _), models in by.items():
        if a in models and b in models:
            groups[doc].append(models[a] - models[b])
    return [groups[d] for d in sorted(groups)]


def mean_of(groups):
    values = [v for g in groups for v in g]
    return float(np.mean(values)) if values else None


def reversals(records, models, draws, level):
    found = []
    for source in sorted({r["source"] for r in records}):
        chosen = [r for r in records if r["source"] == source]
        for a, b in combinations(models, 2):
            under = {}
            for metric in ("source_right", "rb_right"):
                groups = pair_difference(chosen, a, b, metric)
                if not groups:
                    break
                under[metric] = bootstrap(groups, mean_of, draws, level)
            if len(under) < 2:
                continue
            s, r = under["source_right"]["interval"], under["rb_right"]["interval"]
            reversed_ = (s[1] < 0 < r[0]) or (r[1] < 0 < s[0])
            found.append({"source": source, "pair": [a, b], "source labels": under["source_right"],
                          "ReceiptBench labels": under["rb_right"], "significant reversal": reversed_})
    return found


def ranking(records, metric):
    scores = defaultdict(list)
    for r in records:
        scores[r["model"]].append(r[metric])
    return sorted(((float(np.mean(v)), m) for m, v in scores.items()), reverse=True)


def kendall(first, second):
    order_a = [m for _, m in first]
    order_b = [m for _, m in second]
    agree = disagree = 0
    for x, y in combinations(order_a, 2):
        if order_b.index(x) < order_b.index(y):
            agree += 1
        else:
            disagree += 1
    total = agree + disagree
    return (agree - disagree) / total if total else None


def analyse(twins, variant_rows, root, config):
    draws = config["bootstrap_draws"]
    models = [m["name"] for m in config["models"] if (Path(root) / "raw" / f"{m['name']}.jsonl").is_file()]
    families = {m["family"] for m in config["models"] if m["name"] in models}
    twin_rows, variant_all = [], []
    for name in models:
        raw = load_raw(Path(root) / "raw" / f"{name}.jsonl")
        twin_rows += twin_records(twins, raw, name)
        variant_all += variant_records(variant_rows, raw, name)
    result = {"models": models, "families": sorted(families), "criteria": {}, "secondary": {}}
    # Human-human agreement (does not depend on any model).
    agreement = defaultdict(list)
    for t in twins:
        for f in t["shared"]:
            agreement[(t["source"], f)].append(
                canon(f, t["source_fields"][f], t["source"]) == canon(f, t["rb_fields"][f], "receiptbench"))
    result["human label agreement"] = {f"{s}/{f}": {"twins": len(v), "agree": float(np.mean(v))}
                                       for (s, f), v in sorted(agreement.items())}
    criteria = result["criteria"]
    if twin_rows:
        disagreeing = [r for r in twin_rows if not r["labels_agree"]]
        gap = bootstrap(documents(twin_rows),
                        lambda g: mean_of([[abs(r["source_right"] - r["rb_right"]) for r in d] for d in g]),
                        draws, config["c1_level"])
        criteria["T1"] = {"description": "share of model answers scored right under one human label set and wrong "
                          "under the other, pooled over models and fields",
                          **gap, "passed": gap["interval"][0] > config["c1_margin"]}
        found = reversals(twin_rows, models, draws, config["c2_level"])
        criteria["T2"] = {"description": "a model pair whose order reverses between the two human label sets",
                          "pairs tested": len(found), "reversals": [f for f in found if f["significant reversal"]],
                          "passed": any(f["significant reversal"] for f in found)}
        style = {}
        for name in models:
            split = [r for r in disagreeing if r["model"] == name]
            source_only = sum(1 for r in split if r["source_right"] and not r["rb_right"])
            rb_only = sum(1 for r in split if r["rb_right"] and not r["source_right"])
            style[name] = {"fields where labels differ": len(split), "matches source label only": source_only,
                           "matches ReceiptBench label only": rb_only, "matches neither": len(split) - source_only - rb_only}
        result["secondary"]["style alignment on twins"] = style
        for source in sorted({r["source"] for r in twin_rows}):
            chosen = [r for r in twin_rows if r["source"] == source]
            first, second = ranking(chosen, "source_right"), ranking(chosen, "rb_right")
            result["secondary"][f"rankings on {source} twins"] = {
                "source labels": first, "ReceiptBench labels": second, "Kendall tau": kendall(first, second)}
    if len(families) < config["minimum_families"]:
        verdict = f"incomplete: {len(families)} model families answered (minimum {config['minimum_families']})"
    elif "T1" not in criteria:
        verdict = "incomplete: no twin answers"
    elif criteria["T1"]["passed"] and criteria["T2"]["passed"]:
        verdict = "the choice of human labels changes model rankings"
    elif criteria["T1"]["passed"]:
        verdict = "the choice of human labels changes measured accuracy but does not reverse rankings"
    else:
        verdict = "no evidence that the choice of human labels matters"
    result["verdict"] = verdict
    table = {}
    for (dataset, kind, name), group in sorted(_group(variant_all, ("dataset", "kind", "model")).items()):
        table[f"{dataset}/{kind}/{name}"] = {"fields": len(group), "native": float(np.mean([r["native"] for r in group])),
                                             "tolerant": float(np.mean([r["tolerant"] for r in group])),
                                             "valid": float(np.mean([r["valid"] for r in group]))}
    result["secondary"]["variants (native vs tolerant)"] = table
    twin_table = {}
    for (source, name), group in sorted(_group(twin_rows, ("source", "model")).items()):
        twin_table[f"{source}/{name}"] = {k: float(np.mean([r[k] for r in group]))
                                          for k in ("source_right", "rb_right", "either", "valid")} | {"fields": len(group)}
    result["secondary"]["twin accuracy"] = twin_table
    return result


def _group(records, keys):
    groups = defaultdict(list)
    for r in records:
        groups[tuple(r[k] for k in keys)].append(r)
    return groups


def percent(value):
    return "–" if value is None else f"{100 * value:.1f}"


def markdown(result, summary):
    c = result["criteria"]
    lines = ["# Reading or labelling style? Results\n",
             "Pre-set rules: [protocol-styles.md](../methodology/protocol-styles.md). Every label is a human annotation "
             "from the datasets; no label was judged by an AI. Models: " + ", ".join(result["models"]) + ".\n",
             f"**Verdict: {result['verdict']}.**\n", "## Human labels of the same image (twins)\n",
             "| Source / field | Twins | Labels agree % |", "|---|---|---|"]
    for key, item in result["human label agreement"].items():
        lines.append(f"| {key} | {item['twins']} | {percent(item['agree'])} |")
    lines.append("\n## Primary criteria\n")
    if "T1" in c:
        low, high = c["T1"]["interval"]
        lines.append(f"- **T1: {'passed' if c['T1']['passed'] else 'not passed'}.** {c['T1']['description']}: "
                     f"{percent(c['T1']['estimate'])} points, {100 * c['T1']['level']:.0f}% interval "
                     f"[{percent(low)}, {percent(high)}], {c['T1']['documents']} twins.")
    if "T2" in c:
        lines.append(f"- **T2: {'passed' if c['T2']['passed'] else 'not passed'}.** {len(c['T2']['reversals'])} "
                     f"significant reversals among {c['T2']['pairs tested']} model pairs.")
        for f in c["T2"]["reversals"]:
            s, r = f["source labels"], f["ReceiptBench labels"]
            lines.append(f"  - {f['source']} twins, {f['pair'][0]} minus {f['pair'][1]}: source labels "
                         f"{percent(s['estimate'])} [{percent(s['interval'][0])}, {percent(s['interval'][1])}], "
                         f"ReceiptBench labels {percent(r['estimate'])} [{percent(r['interval'][0])}, "
                         f"{percent(r['interval'][1])}]")
    lines += ["\n## Twin accuracy by model (same answers, two human label sets)\n",
              "| Source / model | Fields | Source labels % | ReceiptBench labels % | Either % | Valid % |",
              "|---|---|---|---|---|---|"]
    for key, item in result["secondary"].get("twin accuracy", {}).items():
        lines.append(f"| {key} | {item['fields']} | {percent(item['source_right'])} | {percent(item['rb_right'])} | "
                     f"{percent(item['either'])} | {percent(item['valid'])} |")
    for key, item in result["secondary"].items():
        if key.startswith("rankings on"):
            lines.append(f"\n**{key}:** source labels " + " > ".join(m for _, m in item["source labels"])
                         + "; ReceiptBench labels " + " > ".join(m for _, m in item["ReceiptBench labels"])
                         + f"; Kendall tau {item['Kendall tau']:.2f}.")
    style = result["secondary"].get("style alignment on twins", {})
    if style:
        lines += ["\n## Which annotators' style each model follows (fields where the two labels differ)\n",
                  "| Model | Fields | Source style only | ReceiptBench style only | Neither |", "|---|---|---|---|---|"]
        for name, s in style.items():
            lines.append(f"| {name} | {s['fields where labels differ']} | {s['matches source label only']} | "
                         f"{s['matches ReceiptBench label only']} | {s['matches neither']} |")
    lines += ["\n## Variants on non-twin data (secondary)\n", "| Set / request / model | Fields | Native % | Tolerant % | Valid % |",
              "|---|---|---|---|---|"]
    for key, item in result["secondary"]["variants (native vs tolerant)"].items():
        lines.append(f"| {key} | {item['fields']} | {percent(item['native'])} | {percent(item['tolerant'])} | "
                     f"{percent(item['valid'])} |")
    lines += ["\n## Data\n", "```", json.dumps(summary, indent=1), "```",
              "\nLimitations: twins exist only where ReceiptBench reused public images; rankings cover five models; "
              "two models run in 4-bit; variants are a lower bound on style effects.\n"]
    return "\n".join(lines)
