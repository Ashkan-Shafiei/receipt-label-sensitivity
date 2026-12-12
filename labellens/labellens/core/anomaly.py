"""Anomaly signals, classes and triage for fields with two labels and several model answers.

Pre-registered in docs/methodology/protocol-anomaly.md (A1). A flag is a candidate for human review, never a verified
label error. Established ideas applied here: model-ensemble disagreement with a label, and the model probability of
the given label (Confident Learning / area-under-margin analogues). Answers are clustered by character edit distance,
not by meaning, because receipt fields need character-level precision.
"""

from datetime import date as calendar_date
from decimal import Decimal, InvalidOperation
import math
import re
from statistics import median

import numpy as np

from labellens.core.normalise import agree, canon, compact

CLASSES = ("clean", "style conflict", "suspected label error", "hard or ambiguous")
TODAY = calendar_date(2026, 12, 10)


# ---------------------------------------------------------------- consensus (S1)

def clusters(item, models, tolerance=0.1):
    """Deterministic clustering of the normalised answers. Returns value clusters (largest first) and no-value models."""
    values = {m: item.norm(item.answers.get(m)) for m in models}
    counts = {}
    for v in values.values():
        if v is not None:
            counts[v] = counts.get(v, 0) + 1
    groups = []
    for v in sorted(counts, key=lambda x: (-counts[x], x)):
        for g in groups:
            if agree(g["representative"], v, tolerance):
                g["values"].append(v)
                break
        else:
            groups.append({"representative": v, "values": [v]})
    for g in groups:
        g["models"] = [m for m in models if values[m] in g["values"]]
    groups.sort(key=lambda g: -len(g["models"]))  # stable: ties keep creation order
    return groups, [m for m in models if values[m] is None]


def label_values(item, which):
    labels = [item.label_a, *item.alt_a] if which == "A" else [item.label_b, *item.alt_b]
    return [v for v in (item.norm(x) for x in labels if x is not None) if v is not None]


def matches(representative, item, which, tolerance=0.1):
    return any(agree(representative, v, tolerance) for v in label_values(item, which))


# ---------------------------------------------------------------- label-set disagreement type (S4)

def possible_dates(value):
    parsed = canon("date", value) if value else None
    if not parsed or parsed.startswith("text:"):
        return set()
    a, b, c = (int(p) for p in parsed.split("-"))
    options = [(a, b, c)] if a >= 1000 else [(c, b, a), (c, a, b)]
    out = set()
    for year, month, day in options:
        year += 2000 if year < 100 else 0
        try:
            out.add(calendar_date(year, month, day))
        except ValueError:
            continue
    return out


def disagreement_kind(item):
    a, b = item.label_a, item.label_b
    if a is None or b is None:
        return "one label empty"
    if item.labels_agree():
        return "identical"
    kind = item.field.lower()
    if kind == "date":
        return "same date, written differently" if possible_dates(a) & possible_dates(b) else "different date"
    if kind in ("total", "amount", "subtotal", "tax"):
        try:
            x, y = Decimal(canon(kind, a)), Decimal(canon(kind, b))
        except (InvalidOperation, TypeError):
            return "amount not comparable"
        return "amounts within 1%" if y and abs(x - y) <= abs(y) / 100 else "different amount"
    x, y = compact(a), compact(b)
    contains = bool(x and y and (x in y or y in x))
    if kind == "company":
        return "one name contains the other" if contains else "different name"
    return "one contains the other" if contains else "different value"


# ---------------------------------------------------------------- plausibility rules (S5)

def year_of(value):
    parsed = canon("date", value)
    if not parsed or parsed.startswith("text:"):
        return None
    groups = [int(p) for p in parsed.split("-")]
    four = [g for g in groups if g >= 1000]
    if four:
        return four[0]
    return 2000 + groups[-1] if groups[-1] < 100 else None


def rules_for_label(field, value):
    """Plausibility rules that fire for one label value (field-specific; no length rule here)."""
    if value is None:
        return []
    kind, fired = field.lower(), []
    if kind == "date":
        year = year_of(value)
        if year is None:
            fired.append("date not parsable")
        elif not 1990 <= year <= TODAY.year:
            fired.append(f"year {year} outside 1990-{TODAY.year}")
    if kind in ("total", "amount", "subtotal", "tax"):
        normal = canon(kind, value)
        if normal is None or normal.startswith("text:"):
            fired.append("total not numeric")
        elif re.match(r"^\s*(-|\()", str(value)):
            fired.append("total negative")
        elif Decimal(normal) == 0:
            fired.append("total is zero")
    return fired


def length_outliers(items, cutoff=3.5):
    """{(item key, which): robust z} for normalised label lengths, per group and field (median and MAD)."""
    pools = {}
    for i in items:
        for which, label in (("A", i.label_a), ("B", i.label_b)):
            v = i.norm(label)
            if v is not None:
                pools.setdefault((i.group, i.field), []).append((i.key, which, len(v)))
    out = {}
    for entries in pools.values():
        lengths = [n for _, _, n in entries]
        mid = median(lengths)
        mad = median(abs(n - mid) for n in lengths)
        if mad == 0:
            continue
        for key, which, n in entries:
            z = abs(n - mid) / (1.4826 * mad)
            if z > cutoff:
                out[(key, which)] = z
    return out


def string_features(value):
    text = value or ""
    letters = [c for c in text if c.isalpha()]
    return [len(text), sum(c.isdigit() for c in text) / max(len(text), 1),
            sum(c.isupper() for c in letters) / max(len(letters), 1), len(text.split())]


def isolation_scores(items):
    """{item key: max over its labels of the IsolationForest anomaly score}, or None without scikit-learn."""
    try:
        from sklearn.ensemble import IsolationForest
    except ImportError:
        return None
    out = {}
    for field in sorted({i.field for i in items}):
        chosen = [i for i in items if i.field == field]
        rows, owners = [], []
        for i in chosen:
            for label in (i.label_a, i.label_b):
                if label is not None:
                    rows.append(string_features(label))
                    owners.append(i.key)
        if len(rows) < 10:
            continue
        forest = IsolationForest(n_estimators=100, random_state=0).fit(np.array(rows, dtype=float))
        for key, score in zip(owners, -forest.score_samples(np.array(rows, dtype=float))):
            out[key] = max(out.get(key, -math.inf), float(score))
    return out


# ---------------------------------------------------------------- log-probability signals (S2, S3)

def _mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def confidence(item, cluster):
    return _mean([item.answer_lp.get(m) for m in cluster["models"]]) if cluster else None


def label_likelihood(item, models):
    """Self-confidence (mean log-prob) and margin (answer minus label log-prob) for each label set."""
    out = {}
    for which, lps in (("A", item.label_a_lp), ("B", item.label_b_lp)):
        self_conf = _mean([lps.get(m) for m in models])
        margins = [item.answer_lp[m] - lps[m] for m in models
                   if item.answer_lp.get(m) is not None and lps.get(m) is not None]
        out[which] = {"self-confidence": self_conf, "margin": _mean(margins)}
    return out


# ---------------------------------------------------------------- per-field signals, classes, score

def signals(table, k_min=4, tolerance=0.1):
    """One dict per field with every signal, the class and a plain-language reason (score added by ``score``)."""
    models, items = table.models, table.items
    lengths = length_outliers(items)
    forest = isolation_scores(items)
    out = []
    for item in items:
        groups, empty = clusters(item, models, tolerance)
        c = groups[0] if groups else None
        k = len(c["models"]) if c else 0
        match_a = bool(c) and matches(c["representative"], item, "A", tolerance)
        match_b = bool(c) and matches(c["representative"], item, "B", tolerance)
        if k < k_min:
            klass = "hard or ambiguous"
        elif not (match_a or match_b):
            klass = "suspected label error"
        elif item.labels_agree():
            klass = "clean"
        else:
            klass = "style conflict"
        s1 = k / len(models) if c and not (match_a or match_b) else 0.0
        likelihood = label_likelihood(item, models) if table.has_logprobs else None
        margins = [likelihood[w]["margin"] for w in "AB"] if likelihood else []
        selfs = [likelihood[w]["self-confidence"] for w in "AB"] if likelihood else []
        rules = {w: rules_for_label(item.field, label) for w, label in (("A", item.label_a), ("B", item.label_b))}
        for w in "AB":
            if (item.key, w) in lengths:
                rules[w].append(f"unusual length (robust z {lengths[(item.key, w)]:.1f})")
        record = {
            "item_id": item.item_id, "field": item.field, "group": item.group,
            "label_A": item.label_a, "label_B": item.label_b,
            "answers": {m: item.answers.get(m) for m in models},
            "consensus value": None if c is None else _display(item, c, models),
            "consensus size": k, "no answer": len(empty), "matches A": match_a, "matches B": match_b,
            "labels agree": item.labels_agree(), "kind": disagreement_kind(item),
            "models disagreeing with both labels": sum(
                1 for m in models if not item.right(m, "A") and not item.right(m, "B")),
            "S1": s1, "flag-eligible": k >= k_min and s1 > 0,
            "S2": confidence(item, c) if table.has_logprobs else None,
            "S3": max((m for m in margins if m is not None), default=None),
            "label self-confidence": min((s for s in selfs if s is not None), default=None),
            "likelihood": likelihood, "plausibility": rules, "S5": sum(len(r) for r in rules.values()),
            "isolation": None if forest is None else forest.get(item.key),
            "class": klass,
        }
        record["reason"] = reason(record, len(models))
        out.append(record)
    return out


def _display(item, cluster, models):
    """The first raw answer in the consensus cluster (readable form)."""
    for m in models:
        if m in cluster["models"]:
            return item.answers.get(m)
    return cluster["representative"]


def percentile_ranks(values):
    """Average-tie percentile ranks scaled to 0..1."""
    array = np.asarray(values, dtype=float)
    order = array.argsort(kind="mergesort")
    ranks = np.empty(len(array))
    sorted_values = array[order]
    i = 0
    while i < len(array):
        j = i
        while j + 1 < len(array) and sorted_values[j + 1] == sorted_values[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2
        i = j + 1
    return ranks / max(len(array) - 1, 1)


def oriented(records):
    """Oriented S1, S2 and S3 (higher = more suspect) as lists; S2/S3 None when log-probabilities are absent."""
    s1 = [r["S1"] for r in records]
    has_lp = any(r["S2"] is not None or r["S3"] is not None for r in records)
    if not has_lp:
        return s1, None, None
    s2_raw = [r["S2"] for r in records if r["S2"] is not None]
    s3_raw = [r["S3"] for r in records if r["S3"] is not None]
    low2 = min(s2_raw) if s2_raw else 0.0
    low3 = min(s3_raw) if s3_raw else 0.0
    s2 = [r["S2"] if (r["S1"] > 0 and r["S2"] is not None) else low2 for r in records]
    s3 = [r["S3"] if r["S3"] is not None else low3 for r in records]
    return s1, s2, s3


def score(records):
    """Add the combined score (rank mean of S1, S2, S3; S1 only without log-probabilities) and its mode."""
    s1, s2, s3 = oriented(records)
    parts = [percentile_ranks(s1)] + ([percentile_ranks(s2), percentile_ranks(s3)] if s2 is not None else [])
    combined = np.mean(parts, axis=0)
    mode = "consensus + confidence + label likelihood" if s2 is not None else "consensus only"
    for r, value in zip(records, combined):
        r["score"] = float(value)
        r["score mode"] = mode
    return records


def baselines(records, seed=20261210):
    """Scores of the pre-registered baselines, keyed by name, each a list aligned with ``records``."""
    rng = np.random.default_rng(seed)
    s1, s2, s3 = oriented(records)
    out = {"random": list(rng.random(len(records))),
           "any model disagrees": [r["models disagreeing with both labels"] for r in records],
           "majority only (S1)": s1,
           "plausibility rules (S5)": [r["S5"] for r in records]}
    if any(r["isolation"] is not None for r in records):
        out["IsolationForest"] = [r["isolation"] if r["isolation"] is not None else -math.inf for r in records]
    if s2 is not None:
        out["label likelihood only (S3)"] = s3
        out["consensus + confidence (S1+S2)"] = list(np.mean([percentile_ranks(s1), percentile_ranks(s2)], axis=0))
        out["combined (S1+S2+S3)"] = [r["score"] for r in records]
    else:
        out["combined (consensus only)"] = [r["score"] for r in records]
    return out


def reason(r, n_models):
    """One plain-language sentence for the review queue."""
    k = r["consensus size"]
    if r["class"] == "hard or ambiguous":
        if r["no answer"] >= n_models - k and r["no answer"] > k:
            text = f"{r['no answer']} of {n_models} models found no value"
        else:
            text = f"the models disagree with each other (largest group {k} of {n_models})"
    elif r["class"] == "suspected label error":
        text = (f"{k} of {n_models} models agree on “{r['consensus value']}”, which matches neither label")
    elif r["class"] == "style conflict":
        side = "A" if r["matches A"] else "B"
        text = f"the labels differ ({r['kind']}); {k} of {n_models} models match label {side}"
    else:
        text = f"both labels agree and {k} of {n_models} models match them"
    if r.get("S3") is not None and r["S3"] > 1.0:
        text += f"; the models find one label much less likely than their own answer (margin {r['S3']:.1f})"
    badges = [f"{w}: {rule}" for w in "AB" for rule in r["plausibility"][w]]
    if badges:
        text += "; plausibility: " + ", ".join(badges)
    return text


def class_counts(records):
    out = {}
    for r in records:
        out.setdefault(r["group"], {c: 0 for c in CLASSES})[r["class"]] += 1
    out["all"] = {c: sum(v[c] for g, v in out.items() if g != "all") for c in CLASSES}
    return out


def triage(table, *, k_min=4, threshold=None, tolerance=0.1):
    """Signals, class, combined score and the review queue (score order, highest first)."""
    records = score(signals(table, k_min=k_min, tolerance=tolerance))
    queue = sorted(records, key=lambda r: (-r["score"], r["item_id"], r["field"]))
    flagged = [r for r in queue if threshold is not None and r["score"] >= threshold]
    return {"records": records, "queue": queue, "flagged": flagged, "counts": class_counts(records),
            "mode": records[0]["score mode"] if records else "consensus only"}
