"""Human validation of anomaly flags: sampling, Wilson and Clopper-Pearson bounds, weighted AUROC/AUPRC, T4, threshold.

The reviewer is a person. Nothing here produces a review; it only scores reviews a person has entered.
"""

import math

import numpy as np

CONFIRMED = ("label error in set A", "label error in set B", "both wrong", "genuinely ambiguous")
ANSWERS = CONFIRMED + ("labels fine, model answers wrong", "unsure")


def wilson(successes, n, level=0.95):
    if n == 0:
        return None
    z = {0.95: 1.959963984540054, 0.99: 2.5758293035489004, 0.90: 1.6448536269514722}[level]
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [max(0.0, centre - half), min(1.0, centre + half)]


def binomial_tail(successes, n, p):
    """P(X >= successes) for X ~ Binomial(n, p)."""
    return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(successes, n + 1))


def clopper_pearson_lower(successes, n, alpha=0.05):
    """One-sided lower bound: the smallest p with P(X >= successes | p) >= alpha."""
    if successes == 0 or n == 0:
        return 0.0
    low, high = 0.0, 1.0
    for _ in range(60):
        mid = (low + high) / 2
        if binomial_tail(successes, n, mid) < alpha:
            low = mid
        else:
            high = mid
    return high


def quartile_sample(records, per_quartile=50, seed=20261210):
    """Stratified review sample: equal numbers from each score quartile, half calibration and half test per quartile."""
    rng = np.random.default_rng(seed)
    scores = np.array([r["score"] for r in records])
    order = np.argsort(scores, kind="mergesort")
    quarters = np.array_split(order, 4)
    sample = []
    for q, members in enumerate(quarters, 1):
        size = min(per_quartile, len(members))
        chosen = rng.choice(members, size=size, replace=False)
        halves = rng.permutation(size)
        for position, index in enumerate(chosen):
            sample.append({"record": records[int(index)], "quartile": q,
                           "probability": size / len(members),
                           "half": "calibration" if halves[position] < size // 2 else "test",
                           "score": float(scores[int(index)])})
    rng.shuffle(sample)
    return sample, [float(scores[q[0]]) if len(q) else None for q in quarters]


def weighted_auc(scores, positives, weights):
    """Weighted AUROC (pairs weighted by the product of inverse sampling probabilities; ties count half)."""
    s, y, w = map(np.asarray, (scores, positives, weights))
    pos, neg = y == 1, y == 0
    if not pos.any() or not neg.any():
        return None
    total = 0.0
    for score, weight in zip(s[pos], w[pos]):
        total += weight * (w[neg] * ((s[neg] < score) + 0.5 * (s[neg] == score))).sum()
    return float(total / (w[pos].sum() * w[neg].sum()))


def weighted_ap(scores, positives, weights):
    """Weighted average precision (area under the precision-recall curve, step form)."""
    s, y, w = map(np.asarray, (scores, positives, weights))
    if not (y == 1).any():
        return None
    order = np.argsort(-s, kind="mergesort")
    s, y, w = s[order], y[order], w[order]
    tp = np.cumsum(w * y)
    fp = np.cumsum(w * (1 - y))
    precision = tp / (tp + fp)
    total = (w * y).sum()
    ap, previous = 0.0, 0.0
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        recall = tp[j] / total
        ap += (recall - previous) * precision[j]
        previous = recall
        i = j + 1
    return float(ap)


def _bootstrap(fn, rows, draws, seed, level=0.95):
    """Percentile interval of fn over resamples within quartiles."""
    rng = np.random.default_rng(seed)
    by_q = {}
    for r in rows:
        by_q.setdefault(r["quartile"], []).append(r)
    values = []
    for _ in range(draws):
        sample = [b[i] for b in by_q.values() for i in rng.integers(0, len(b), len(b))]
        v = fn(sample)
        if v is not None:
            values.append(v)
    if not values:
        return None
    tail = 100 * (1 - level) / 2
    return [float(x) for x in np.percentile(values, [tail, 100 - tail])]


def evaluate(reviews, baselines=None, *, draws=2000, seed=20261210):
    """``reviews``: dicts with score, quartile, probability, half, answer (one of ANSWERS) and optional baseline scores.

    Returns precision per quartile, T4, the calibrated threshold and its test-half result, and weighted
    AUROC/AUPRC for the combined score and every baseline present in the rows (key ``baselines``).
    """
    decided = [r for r in reviews if r.get("answer") and r["answer"] != "unsure"]
    for r in decided:
        r["positive"] = int(r["answer"] in CONFIRMED)
    out = {"reviewed": sum(1 for r in reviews if r.get("answer")), "unsure": sum(
        1 for r in reviews if r.get("answer") == "unsure"), "decided": len(decided), "quartiles": {}}
    for q in (1, 2, 3, 4):
        rows = [r for r in decided if r["quartile"] == q]
        hits = sum(r["positive"] for r in rows)
        out["quartiles"][q] = {"decided": len(rows), "confirmed": hits,
                               "share": hits / len(rows) if rows else None, "wilson95": wilson(hits, len(rows))}
    top, bottom = out["quartiles"][4], out["quartiles"][1]
    out["T4"] = {"passed": bool(top["wilson95"] and bottom["wilson95"] and top["wilson95"][0] > 0.5
                                and top["wilson95"][0] > bottom["wilson95"][1]),
                 "rule": "top quartile Wilson 95% lower bound > 50% and above the bottom quartile's interval"}
    calibration = [r for r in decided if r["half"] == "calibration"]
    threshold = None
    for t in sorted({r["score"] for r in calibration}):
        flagged = [r for r in calibration if r["score"] >= t]
        hits = sum(r["positive"] for r in flagged)
        if flagged and clopper_pearson_lower(hits, len(flagged)) >= 0.70:
            threshold = {"threshold": t, "calibration flagged": len(flagged), "calibration confirmed": hits,
                         "calibration lower bound": clopper_pearson_lower(hits, len(flagged))}
            break
    out["threshold"] = threshold or {"threshold": None, "note": "no threshold reached a 70% lower bound"}
    if threshold:
        test = [r for r in decided if r["half"] == "test" and r["score"] >= threshold["threshold"]]
        hits = sum(r["positive"] for r in test)
        out["threshold"]["test flagged"] = len(test)
        out["threshold"]["test precision"] = hits / len(test) if test else None
        out["threshold"]["test wilson95"] = wilson(hits, len(test))
    names = ["score"] + sorted({k for r in decided for k in (r.get("baselines") or {})})
    out["discrimination"] = {}
    for name in names:
        def get(row, name=name):
            return row["score"] if name == "score" else row["baselines"][name]
        rows = [r for r in decided if name == "score" or name in (r.get("baselines") or {})]
        if not rows:
            continue
        args = ([get(r) for r in rows], [r["positive"] for r in rows], [1 / r["probability"] for r in rows])
        out["discrimination"][name] = {
            "AUROC": weighted_auc(*args), "AUPRC": weighted_ap(*args),
            "AUROC 95%": _bootstrap(lambda s: weighted_auc([get(r) for r in s], [r["positive"] for r in s],
                                                           [1 / r["probability"] for r in s]), rows, draws, seed),
            "AUPRC 95%": _bootstrap(lambda s: weighted_ap([get(r) for r in s], [r["positive"] for r in s],
                                                          [1 / r["probability"] for r in s]), rows, draws, seed)}
    return out


def coverage(records, threshold):
    if threshold is None or not records:
        return None
    return sum(1 for r in records if r["score"] >= threshold) / len(records)


def split_by(rows, group_of, level=0.95):
    """Post hoc: unweighted confirmed share and Wilson interval of the decided reviews, by any grouping.

    The review sample is stratified by score, so these shares describe the reviewed sample, not all fields.
    """
    groups = {}
    for r in rows:
        if r.get("answer") and r["answer"] != "unsure":
            groups.setdefault(group_of(r), []).append(int(r["answer"] in CONFIRMED))
    return {str(k): {"decided": len(v), "confirmed": sum(v), "share": sum(v) / len(v),
                     "wilson95": wilson(sum(v), len(v), level)} for k, v in sorted(groups.items(), key=lambda kv: str(kv[0]))}
