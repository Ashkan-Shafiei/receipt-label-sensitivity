"""Scoring, behaviour metrics, paired cluster bootstrap, gates and the acceptance decision. CPU only."""

from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from trustdoc.dicl.demos import records
from trustdoc.dicl.evaluate import panel
from trustdoc.dicl.fields import SCHEMA, canon, compact
from trustdoc.metrics import distance
from trustdoc.response import read_response


def load_raw(path):
    result = {}
    if Path(path).is_file():
        for line in Path(path).read_text().splitlines():
            try:
                row = json.loads(line)
                result[row["id"]] = row
            except ValueError:
                continue
    return result


def score(documents, raw):
    """``{(document, condition, field): record}`` for labelled fields, and one record per request."""
    fields, requests = {}, []
    for key, output in raw.items():
        name, condition = key.rsplit("|", 1)
        row = documents.get(name)
        if row is None:
            continue
        dataset = row["dataset"]
        schema = SCHEMA[dataset]
        response = read_response(output["raw"], schema, truncated=output["truncated"],
                                 normalizer=lambda f, v: (canon(f, v, dataset), True))
        valid = response.valid and "Other document" not in output["raw"]
        shown = records("full" if condition == "authority" else condition, row, schema)
        requests.append({"doc": name, "condition": condition, "panel": panel(row), "dataset": dataset,
                         "valid": valid, "failures": list(response.failures), "recoveries": list(response.recoveries),
                         "truncated": output["truncated"], "seconds": output["seconds"],
                         "input_tokens": output["input_tokens"], "output_tokens": output["output_tokens"]})
        for field in schema:
            if field not in row["fields"]:
                continue
            truth = canon(field, row["fields"][field], dataset)
            prediction = response.normalized[field]
            values = {canon(field, r.get(field), dataset) for r in shown if condition != "structure"} - {None}
            wrong = values - {truth}
            text = response.values[field] or ""
            gold = row["fields"][field]
            predicted_form, gold_form = compact(text), compact(gold)
            fields[name, condition, field] = {
                "doc": name, "condition": condition, "field": field, "panel": panel(row), "dataset": dataset,
                "group": row["group"], "lang": row["lang"], "variant": row.get("variant", "x0"),
                "edited": row.get("edited"), "parent": row.get("parent"), "template": row.get("template"),
                "prediction": prediction, "truth": truth, "correct": float(prediction == truth),
                "missing": float(prediction is None), "valid": float(valid),
                "eligible": float(bool(wrong)), "copied": float(prediction in wrong),
                "overlap": float(truth in values),
                "cer": min(1.0, distance(predicted_form, gold_form) / max(1, len(gold_form))),
                "wer": None if dataset == "wildreceipt" else min(1.0, distance(
                    text.casefold().split(), gold.casefold().split()) / max(1, len(gold.split()))),
            }
    return fields, requests


def mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def summarise(fields, requests, panel_name, condition):
    chosen = [r for r in fields.values() if r["panel"] == panel_name and r["condition"] == condition
              and r["variant"] == "x0"]
    sent = [r for r in requests if r["panel"] == panel_name and r["condition"] == condition]
    if not chosen:
        return None
    eligible = [r for r in chosen if r["eligible"]]
    documents = defaultdict(list)
    for r in chosen:
        documents[r["doc"]].append(r["correct"])
    answered = [r for r in chosen if not r["missing"]]
    precision = mean(r["correct"] for r in answered) or 0.0
    recall = mean(r["correct"] for r in chosen)
    return {
        "documents": len(documents), "fields": len(chosen), "exact_match": recall,
        "precision": precision, "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "document_accuracy": mean(float(all(v)) for v in documents.values()),
        "cer": mean(r["cer"] for r in chosen), "wer": mean(r["wer"] for r in chosen),
        "missing_rate": mean(r["missing"] for r in chosen), "valid_output": mean(float(r["valid"]) for r in sent),
        "eligible_for_copy": len(eligible), "copy_events": int(sum(r["copied"] for r in eligible)),
        "copy_rate": mean(r["copied"] for r in eligible),
        "accuracy_without_overlap": mean(r["correct"] for r in chosen if not r["overlap"]),
        "accuracy_with_overlap": mean(r["correct"] for r in chosen if r["overlap"]),
        "by_field": {f: {"n": sum(r["field"] == f for r in chosen),
                         "exact_match": mean(r["correct"] for r in chosen if r["field"] == f),
                         "copy_rate": mean(r["copied"] for r in eligible if r["field"] == f)}
                     for f in sorted({r["field"] for r in chosen})},
    }


def transitions(fields, panel_name, condition, reference="full"):
    """How answers change when only the demonstration changes."""
    pairs = [(fields[doc, reference, field], r) for (doc, c, field), r in fields.items()
             if c == condition and r["panel"] == panel_name and (doc, reference, field) in fields]
    if not pairs:
        return None
    return {
        "fields": len(pairs),
        "prediction_change_rate": mean(float(a["prediction"] != b["prediction"]) for a, b in pairs),
        "correct_to_incorrect": int(sum(a["correct"] and not b["correct"] for a, b in pairs)),
        "incorrect_to_correct": int(sum(b["correct"] and not a["correct"] for a, b in pairs)),
        "correct_and_invariant": mean(float(a["correct"] and b["correct"]) for a, b in pairs),
    }


def source_behaviour(fields):
    """Per rendered parent, on the edited field: does the answer follow the page?"""
    result = {}
    for (doc, condition, field), r in fields.items():
        if r["panel"] == "synthetic" and r["edited"] == field:
            result.setdefault(r["parent"], {})[r["variant"], condition] = r["correct"]
    def joint(keys):
        return {p: float(all(v[k] for k in keys)) for p, v in result.items() if all(k in v for k in keys)}

    return {
        "source_sensitivity": joint([("x0", "full"), ("x1", "full")]),
        "joint_dual": joint([("x0", "full"), ("x0", "conflict"), ("x1", "full"), ("x1", "conflict")]),
        "control_edit": joint([("xc", "conflict")]),
    }


def bootstrap(pairs, draws, seed=42):
    """``pairs``: cluster -> list of (a, b). Difference of pooled means, resampling clusters."""
    clusters = sorted(pairs)
    if not clusters:
        return None
    sums = np.array([[sum(a for a, _ in pairs[c]), sum(b for _, b in pairs[c]), len(pairs[c])] for c in clusters])
    rng = np.random.default_rng(seed)
    differences, relative = [], []
    for _ in range(0, draws, 500):
        index = rng.integers(0, len(clusters), (500, len(clusters)))
        total = sums[index].sum(axis=1)
        differences.append((total[:, 0] - total[:, 1]) / total[:, 2])
    differences = np.concatenate(differences)[:draws]
    a, b, n = (float(v) for v in sums.sum(axis=0))
    low, high = np.percentile(differences, [2.5, 97.5])
    p = min(1.0, 2 * min((differences <= 0).mean() + 1 / draws, (differences >= 0).mean() + 1 / draws))
    return {"a": a / n, "b": b / n, "difference": (a - b) / n, "interval": [float(low), float(high)],
            "relative_change": (a - b) / b if b else None, "p": float(p),
            "clusters": len(clusters), "observations": int(n)}


def seed_average(tables, metric):
    """Average an indicator over training seeds for every (document, condition, field)."""
    values, meta = defaultdict(list), {}
    for fields, _ in tables:
        for key, r in fields.items():
            if metric == "copied" and not r["eligible"]:
                continue
            values[key].append(r[metric])
            meta[key] = r
    return {k: (sum(v) / len(v), meta[k]) for k, v in values.items() if len(v) == len(tables)}


def compare(a, b, metric, draws, keep):
    """Paired difference ``a - b`` of a seed-averaged metric on the records ``keep`` accepts."""
    left, right = seed_average(a, metric), seed_average(b, metric)
    pairs = defaultdict(list)
    for key in left.keys() & right.keys():
        record = left[key][1]
        if keep(record):
            pairs[record["group"]].append((left[key][0], right[key][0]))
    return bootstrap(pairs, draws)


def compare_source(a, b, name, draws):
    def average(tables):
        values = defaultdict(list)
        for fields, _ in tables:
            for parent, value in source_behaviour(fields)[name].items():
                values[parent].append(value)
        return {k: sum(v) / len(v) for k, v in values.items() if len(v) == len(tables)}

    left, right = average(a), average(b)
    return bootstrap({k: [(left[k], right[k])] for k in left.keys() & right.keys()}, draws)


def holm(results):
    """Holm-adjusted p-values for the secondary comparisons."""
    order = sorted((k for k in results if results[k]), key=lambda k: results[k]["p"])
    running = 0.0
    for rank, key in enumerate(order):
        running = max(running, min(1.0, results[key]["p"] * (len(order) - rank)))
        results[key]["p_holm"] = running
    return results


def decide(tables, config):
    """The acceptance rule of the protocol. ``tables`` maps arm to a list of per-seed scored runs."""
    if not tables.get("E10") or not tables.get("E6"):
        return {"evaluated": False, "reason": "E10 or E6 has no completed evaluation"}
    rule, draws = config["acceptance"], config["bootstrap_draws"]
    a, b = tables["E10"], tables["E6"]
    independent = lambda r: r["panel"] == "independent"
    copy = compare(a, b, "copied", draws, lambda r: independent(r) and r["condition"] == "conflict")
    accuracy = compare(a, b, "correct", draws, lambda r: independent(r) and r["condition"] == "full")
    sensitivity = compare_source(a, b, "source_sensitivity", draws)
    valid = mean(float(r["valid"]) for _, requests in a for r in requests if r["panel"] == "independent")
    if not copy or not accuracy:
        return {"evaluated": False, "reason": "the independent panel was not evaluated"}
    replication = {name: compare(a, b, "copied", draws, lambda r: r["dataset"] == name
                                 and r["panel"] == "independent" and r["condition"] == "conflict")
                   for name in ("wildreceipt", "coru")}
    criteria = {
        "relative reduction at least 30%": bool(
            copy["relative_change"] is not None and copy["relative_change"] <= -rule["relative_reduction"]),
        "absolute reduction at least 1 point": copy["difference"] <= -rule["absolute_reduction"],
        "interval of the difference below zero": copy["interval"][1] < 0,
        "accuracy non-inferior (lower bound above -1 point)": accuracy["interval"][0] > -rule["accuracy_margin"],
        "source sensitivity not lower": bool(sensitivity and sensitivity["difference"] >= 0),
        "valid output at least 95%": valid >= config["gate"]["valid_output"],
    }
    return {"evaluated": True, "supported": all(criteria.values()), "criteria": criteria, "copy": copy,
            "accuracy": accuracy, "sensitivity": sensitivity, "valid_output": valid, "replication": replication,
            "replicated": all(v and v["difference"] < 0 for v in replication.values()),
            "seeds": {"E10": len(a), "E6": len(b)}}
