"""Scoring, post-processors, the pre-set criteria and the report (docs/methodology/protocol-conventions.md)."""

from collections import defaultdict
import json
from pathlib import Path
import re

import numpy as np

from trustdoc.conv import infer, pages, rules
from trustdoc.dicl.analyze import load_raw, mean
from trustdoc.dicl.fields import canon
from trustdoc.response import read_response

PROCESSORS = {"company": ("none", "strip-legal"), "address": ("none", "drop-phone"), "date": ("none",),
              "total": ("none",)}
FORMAT_OPTIONS = {("company", "bare"), ("date", "iso"), ("date", "short"), ("date", "us")}
PHONE = re.compile(r"(?i)(?:tel|phone|ph|fax)?\s*[:.]?\s*\+?\(?\d[\d\s\-().]{6,}\d")


def process(name, value):
    if value is None or name == "none":
        return value
    if name == "strip-legal":
        return pages.strip_legal(value)
    if name == "drop-phone":
        return PHONE.sub("", value).strip(" ,;")
    raise ValueError(name)


def reformat(value, option):
    """Rewrite a read date into a requested format; None when it cannot be parsed."""
    parsed = canon("date", value, "synth") if value else None
    if not parsed or parsed.startswith("text:"):
        return None
    a, b, c = (int(p) for p in parsed.split("-"))
    year, month, day = (a, b, c) if a >= 1000 else (c, b, a)
    year += 2000 if year < 100 else 0
    return {"printed": value, "iso": f"{year}-{month:02d}-{day:02d}", "short": f"{day:02d}/{month:02d}/{year % 100:02d}",
            "us": f"{month:02d}/{day:02d}/{year}"}[option]


def convert(field, option, value):
    """The protocol's post-processor for synthetic pages: told the rule, changes formats, never what was read."""
    if value is None:
        return None
    if field == "company" and option in ("bare", "legal-bare"):
        return pages.strip_legal(value)
    if field == "date":
        return reformat(value, option)
    return value


def records(rows, raw):
    """One record per (request, labelled field) for one model."""
    by_id = {r["id"]: r for r in rows}
    result = []
    for key, output in raw.items():
        name, kind = key.rsplit("|", 1)
        row = by_id.get(name)
        if row is None:
            continue
        dataset = row["dataset"]
        names = infer.schema(row, kind)
        response = read_response(output["raw"], names, truncated=output["truncated"],
                                 normalizer=lambda f, v: (canon(f, v, dataset), True))
        request = row.get("requests", {}).get(kind)
        for field in names:
            if field not in row["fields"]:
                continue
            truth = request["values"][field] if request else row["fields"][field]
            value = response.values.get(field)
            value = None if value is None else str(value)
            record = {"doc": name, "role": row["role"], "dataset": row["dataset"], "kind": kind, "field": field,
                      "value": value, "truth": truth, "correct": float(canon(field, value, dataset)
                                                                       == canon(field, truth, dataset)),
                      "valid": float(response.valid), "truncated": float(output["truncated"])}
            if dataset == "synth":
                option = request["convention"][field] if request else rules.DEFAULT[field]
                record.update(option=option, switch=bool(request) and field in request["switch"],
                              novel=bool(request) and field in request["novel_fields"])
            else:
                record["processed"] = {p: float(canon(field, process(p, value), dataset) == canon(field, truth, dataset))
                                       for p in PROCESSORS[field]}
            result.append(record)
    return result


def index(chosen, key=("doc", "kind", "field")):
    return {tuple(r[k] for k in key): r for r in chosen}


def where(chosen, **conditions):
    return [r for r in chosen if all(r.get(k) == v for k, v in conditions.items())]


def accuracy(chosen, metric="correct"):
    return mean(r[metric] for r in chosen)


def interval(pairs, draws, level, seed=42):
    """``pairs``: document -> [(a, b)]. Difference of pooled means with a cluster bootstrap over documents."""
    clusters = sorted(pairs)
    if not clusters:
        return None
    sums = np.array([[sum(a for a, _ in pairs[c]), sum(b for _, b in pairs[c]), len(pairs[c])] for c in clusters])
    rng = np.random.default_rng(seed)
    draws_ = []
    for _ in range(0, draws, 500):
        total = sums[rng.integers(0, len(clusters), (500, len(clusters)))].sum(axis=1)
        draws_.append((total[:, 0] - total[:, 1]) / total[:, 2])
    differences = np.concatenate(draws_)[:draws]
    a, b, n = (float(v) for v in sums.sum(axis=0))
    tail = 100 * (1 - level) / 2
    low, high = np.percentile(differences, [tail, 100 - tail])
    return {"a": a / n, "b": b / n, "difference": (a - b) / n, "interval": [float(low), float(high)],
            "level": level, "documents": len(clusters), "fields": int(n)}


def compare(first, second, draws, level, key=("doc", "kind", "field"), metric_a="correct", metric_b="correct"):
    a, b = index(first, key), index(second, key)
    pairs = defaultdict(list)
    for k in sorted(a.keys() & b.keys()):
        pairs[k[0]].append((a[k][metric_a], b[k][metric_b]))
    return interval(pairs, draws, level)


def gate(dev, headroom):
    trained = accuracy(where(dev, kind="trained", switch=True))
    novel = accuracy(where(dev, kind="novel", novel=True))
    stop = trained is not None and novel is not None and trained >= headroom and novel >= headroom
    return {"trained_switch": trained, "novel_switch": novel, "headroom": headroom, "train": not stop,
            "valid": accuracy(dev, "valid")}


def choose_processor(chosen):
    """Per dataset and field: the post-processor that is best on the choosing set's standard answers."""
    best = {}
    for (dataset, field) in sorted({(r["dataset"], r["field"]) for r in chosen}):
        group = [r for r in chosen if r["dataset"] == dataset and r["field"] == field]
        scores = {p: mean(r["processed"][p] for r in group) for p in PROCESSORS[field]}
        best[dataset, field] = max(PROCESSORS[field], key=lambda p: (scores[p], p == "none"))
    return best


def with_processor(chosen, best):
    return [{**r, "kind": "standard+pp", "correct": r["processed"][best.get((r["dataset"], r["field"]), "none")]}
            for r in chosen if r["kind"] == "standard"]


def configurations(model_records, best):
    """A model's three real-data configurations: standard, standard + post-processor, rule card."""
    standard = [r for r in model_records if r["kind"] == "standard" and "processed" in r]
    return {"standard": standard, "standard+pp": with_processor(standard, best),
            "card": [r for r in model_records if r["kind"] == "card"]}


def oracle_converted(standard, requests):
    """S's standard answer converted to each requested option (synthetic pages)."""
    by = index(standard, ("doc", "field"))
    result = []
    for r in requests:
        base = by.get((r["doc"], r["field"]))
        if base is None:
            continue
        converted = convert(r["field"], r["option"], base["value"])
        result.append({**r, "correct": float(canon(r["field"], converted, "synth") == canon(r["field"], r["truth"], "synth"))})
    return result


def analyse(rows, root, config):
    draws, level = config["bootstrap_draws"], config["interval_level"]
    model = {}
    for name in config["evaluation_order"]:
        path = root / "raw" / f"{name}.jsonl"
        if path.is_file():
            model[name] = records(rows, load_raw(path))
    result = {"models": sorted(model), "criteria": {}, "secondary": {}}
    gate_path = root / "raw/gate.jsonl"
    if gate_path.is_file():
        result["gate"] = gate(records(rows, load_raw(gate_path)), config["gate_headroom"])
    novel = {m: where(r, role="synth-eval", kind="novel", novel=True) for m, r in model.items()}
    trained = {m: where(r, role="synth-eval", kind="trained", switch=True) for m, r in model.items()}
    criteria = result["criteria"]
    if {"R-s1", "frozen", "S-s1"} <= model.keys():
        against_f = compare(novel["R-s1"], novel["frozen"], draws, level)
        against_s = compare(novel["R-s1"], novel["S-s1"], draws, level)
        seed2 = (compare(novel["R-s2"], novel["S-s2"], draws, level) if {"R-s2", "S-s2"} <= model.keys() else None)
        criteria["1_novel_rules"] = {
            "R-s1 vs frozen": against_f, "R-s1 vs S-s1": against_s, "R-s2 vs S-s2": seed2,
            "passed": bool(against_f and against_s and against_f["interval"][0] > 0 and against_s["interval"][0] > 0
                           and seed2 is not None and seed2["difference"] > 0)}
    if {"R-s1", "S-s1"} <= model.keys():
        configs, best = {}, {}
        for name in ("R-s1", "S-s1"):
            chosen = [r for r in model[name] if r["role"] == "choosing"]
            best[name] = choose_processor([r for r in chosen if r["kind"] == "standard"])
            configs[name] = configurations(chosen, best[name])
        choosing_scores = {k: accuracy(v) for k, v in configs["S-s1"].items()}
        s_choice = max(choosing_scores, key=lambda k: (choosing_scores[k] or 0, k == "standard"))
        fresh = {name: configurations([r for r in model[name] if r["role"] == "fresh"], best[name])
                 for name in ("R-s1", "S-s1")}
        test = compare(fresh["R-s1"]["card"], fresh["S-s1"][s_choice], draws, level, key=("doc", "field"))
        criteria["2_fresh_documents"] = {"S-s1 configuration chosen on the choosing set": s_choice,
                                         "choosing set accuracy of S-s1": choosing_scores,
                                         "post-processors": {f"{d}/{f}": p for (d, f), p in best["S-s1"].items()},
                                         "R-s1 card vs S-s1 chosen": test,
                                         "passed": bool(test and test["interval"][0] > 0)}
        regression_r = where(model["R-s1"], role="regression", kind="card")
        regression_s = where(model["S-s1"], role="regression", kind="standard")
        drop = compare(regression_r, regression_s, draws, 0.95, key=("doc", "field"))
        criteria["3_no_harm"] = {"R-s1 card vs S-s1 standard": drop,
                                 "passed": bool(drop and drop["difference"] >= -config["regression_margin"])}
    if result.get("gate") and not result["gate"]["train"]:
        verdict = "stopped at the gate: the frozen model already follows the rules"
    elif len(criteria) < 3 or criteria["1_novel_rules"]["R-s2 vs S-s2"] is None:
        verdict = "incomplete: not every model needed for the criteria was evaluated"
    elif all(criteria[k]["passed"] for k in ("1_novel_rules", "2_fresh_documents", "3_no_harm")):
        verdict = "supported"
    elif criteria["1_novel_rules"]["passed"] and criteria["3_no_harm"]["passed"]:
        verdict = "rule following on synthetic pages only"
    else:
        verdict = "not supported"
    result["verdict"] = verdict

    secondary = result["secondary"]
    for name, chosen in model.items():
        synth = [r for r in chosen if r["role"] == "synth-eval"]
        noop = [r for r in synth if r["kind"] != "standard" and not r["switch"]]
        options = defaultdict(list)
        for r in synth:
            if r["switch"]:
                options[f"{r['field']}={r['option']}"].append(r["correct"])
        secondary[name] = {
            "novel switch": accuracy(novel[name]), "trained switch": accuracy(trained[name]),
            "no-op fields": accuracy(noop), "standard request, synthetic": accuracy(where(synth, kind="standard")),
            "format options": accuracy([r for r in synth if r["switch"] and (r["field"], r["option"]) in FORMAT_OPTIONS]),
            "content options": accuracy([r for r in synth if r["switch"]
                                         and (r["field"], r["option"]) not in FORMAT_OPTIONS]),
            "by option": {k: mean(v) for k, v in sorted(options.items())},
            "fresh standard": accuracy(where(chosen, role="fresh", kind="standard")),
            "fresh card": accuracy(where(chosen, role="fresh", kind="card")),
            "fresh card by dataset and field": {
                f"{d}/{f}": accuracy(where(chosen, role="fresh", kind="card", dataset=d, field=f))
                for d, f in sorted({(r["dataset"], r["field"]) for r in chosen if r["role"] == "fresh"})},
            "regression standard": accuracy(where(chosen, role="regression", kind="standard")),
            "regression card": accuracy(where(chosen, role="regression", kind="card")),
            "valid output": accuracy(chosen, "valid"), "truncated": accuracy(chosen, "truncated"),
        }
    if "S-s1" in model:
        standard = where(model["S-s1"], role="synth-eval", kind="standard")
        converted = oracle_converted(standard, novel.get("S-s1", []) + trained.get("S-s1", []))
        secondary["S-s1 + rule-aware converter"] = {
            "novel switch": accuracy([r for r in converted if r["novel"]]),
            "trained switch": accuracy([r for r in converted if not r["novel"]])}
        if "R-s1" in model:
            secondary["R-s1 vs S-s1 + converter, novel"] = compare(
                novel["R-s1"], [r for r in converted if r["novel"]], draws, 0.95)
            noop_r = [r for r in model["R-s1"] if r["role"] == "synth-eval" and r["kind"] != "standard" and not r["switch"]]
            noop_s = [r for r in model["S-s1"] if r["role"] == "synth-eval" and r["kind"] != "standard" and not r["switch"]]
            shortcut = compare(noop_r, noop_s, draws, 0.95)
            secondary["shortcut check (no-op fields, R-s1 vs S-s1)"] = {
                **(shortcut or {}), "shortcut": bool(shortcut and shortcut["difference"] < -config["shortcut_margin"])}
    if {"R-s1", "U-s1"} <= model.keys():
        secondary["pairing (R-s1 vs U-s1), novel"] = compare(novel["R-s1"], novel["U-s1"], draws, 0.95)
        secondary["pairing (R-s1 vs U-s1), fresh card"] = compare(
            where(model["R-s1"], role="fresh", kind="card"), where(model["U-s1"], role="fresh", kind="card"),
            draws, 0.95)
    return result


def percent(value):
    return "–" if value is None else f"{100 * value:.1f}"


def described(comparison):
    if not comparison:
        return "not available"
    low, high = comparison["interval"]
    return (f"{percent(comparison['a'])} vs {percent(comparison['b'])}: difference {percent(comparison['difference'])} "
            f"points, {100 * comparison['level']:.2f}% interval [{percent(low)}, {percent(high)}], "
            f"{comparison['documents']} documents, {comparison['fields']} fields")


def markdown(result, summary, trained_info):
    lines = ["# Training a reader to follow written labelling rules: results\n",
             "Pre-set rules: [protocol-conventions.md](../methodology/protocol-conventions.md). Exact match after "
             "normalisation. Rule cards and the audit behind them were written by an AI assistant, not a person.\n",
             f"**Verdict: {result['verdict']}.**\n"]
    if result.get("gate"):
        g = result["gate"]
        lines += ["## Gate (frozen model, 100 synthetic development pages)\n",
                  f"Switch fields followed: trained options {percent(g['trained_switch'])}%, novel options "
                  f"{percent(g['novel_switch'])}% (training is skipped if both are at least {percent(g['headroom'])}%). "
                  f"Valid output {percent(g['valid'])}%. Training {'ran' if g['train'] else 'was skipped'}.\n"]
    lines.append("## Primary criteria\n")
    names = {"1_novel_rules": "1. Novel rules on synthetic pages", "2_fresh_documents": "2. Fresh real documents",
             "3_no_harm": "3. No harm on CORD and SROIE"}
    for key, title in names.items():
        item = result["criteria"].get(key)
        if not item:
            lines.append(f"- **{title}:** not evaluated.")
            continue
        lines.append(f"- **{title}: {'passed' if item['passed'] else 'not passed'}.**")
        for label, value in item.items():
            if isinstance(value, dict) and "interval" in value:
                lines.append(f"  - {label}: {described(value)}")
            elif label not in ("passed",) and not isinstance(value, dict):
                lines.append(f"  - {label}: {value}")
        if key == "2_fresh_documents":
            scores = ", ".join(f"{k} {percent(v)}%" for k, v in item["choosing set accuracy of S-s1"].items())
            lines.append(f"  - choosing set accuracy of S-s1: {scores}")
    lines += ["\n## Every model\n",
              "| Model | Novel switch | Trained switch | No-op fields | Format options | Content options | "
              "Standard (synthetic) | Fresh standard | Fresh card | Regression standard | Regression card | Valid |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, s in result["secondary"].items():
        if isinstance(s, dict) and "novel switch" in s and "valid output" in s:
            lines.append(f"| {name} | " + " | ".join(percent(s[k]) for k in (
                "novel switch", "trained switch", "no-op fields", "format options", "content options",
                "standard request, synthetic", "fresh standard", "fresh card", "regression standard",
                "regression card", "valid output")) + " |")
    lines.append("\n## Secondary analyses (no claim)\n")
    for label, value in result["secondary"].items():
        if isinstance(value, dict) and "interval" in value:
            extra = " **Shortcut: R changes values that should stay.**" if value.get("shortcut") else ""
            lines.append(f"- {label}: {described(value)}.{extra}")
        elif label == "S-s1 + rule-aware converter":
            lines.append(f"- S-s1 standard answers converted with the rule known: novel switch "
                         f"{percent(value['novel switch'])}%, trained switch {percent(value['trained switch'])}%.")
    for name, s in result["secondary"].items():
        if isinstance(s, dict) and "by option" in s:
            lines.append(f"\n**{name}, switch accuracy by option:** " + ", ".join(
                f"{k} {percent(v)}%" for k, v in s["by option"].items()))
    lines += ["\n## Training\n", "| Arm | Steps | Answers | Hours | Peak memory GiB | Novel options seen |",
              "|---|---|---|---|---|---|"]
    for name, info in trained_info.items():
        lines.append(f"| {name} | {info['steps']} | {info['answers']} | {info['seconds'] / 3600:.2f} | "
                     f"{info['peak_memory_bytes'] / 2**30:.1f} | {info['novel_options_seen']} |")
    lines += ["\n## Data\n", "```", json.dumps(summary, indent=1), "```",
              "\nLimitations: fresh documents come from sources inspected before; one trained model family; "
              "synthetic conventions simplify real ones; rule cards written by an AI assistant; no human label check.\n"]
    return "\n".join(lines)


def report(project, rows, root, config, destination):
    result = analyse(rows, root, config)
    summary_path = root / "data/summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.is_file() else {}
    trained_info = {}
    for name in config["arms"]:
        path = root / "train" / name / "done.json"
        if path.is_file():
            trained_info[name] = json.loads(path.read_text())
    Path(destination).mkdir(parents=True, exist_ok=True)
    (root / "report.json").write_text(json.dumps(result, indent=1))
    target = Path(destination) / "conv-study.md"
    target.write_text(markdown(result, summary, trained_info))
    print(f"verdict: {result['verdict']}; written {target}")
    return result
