"""Scores under two label sets, bootstrap intervals over items, rank stability (numpy only).

Every statistic is a ratio of sums over items (documents), so a bootstrap draw resamples items with replacement.
Draws are generated one call per draw, exactly as the paper's analysis did, so seeds reproduce its intervals.
"""

from itertools import combinations

import numpy as np

STATS = ("n", "A", "B", "strict", "lenient", "flip")


def item_matrix(items, models):
    """Per item (document): sums of each statistic per model. Returns (item ids, {stat: array items x models})."""
    ids = sorted({i.item_id for i in items})
    index = {d: k for k, d in enumerate(ids)}
    sums = {s: np.zeros((len(ids), len(models))) for s in STATS}
    for item in items:
        row = index[item.item_id]
        for col, model in enumerate(models):
            a, b = item.right(model, "A"), item.right(model, "B")
            sums["n"][row, col] += 1
            sums["A"][row, col] += a
            sums["B"][row, col] += b
            sums["strict"][row, col] += a and b
            sums["lenient"][row, col] += a or b
            sums["flip"][row, col] += a != b
    return ids, sums


def draws_for(n, draws, seed):
    rng = np.random.default_rng(seed)
    return np.stack([rng.integers(0, n, n) for _ in range(draws)])


def _chunks(indices, size=500):
    for start in range(0, len(indices), size):
        yield indices[start:start + size]


def resampled(sums, indices, stats):
    """{stat: array draws x models} of resampled column sums."""
    out = {s: [] for s in stats}
    for chunk in _chunks(indices):
        for s in stats:
            out[s].append(sums[s][chunk].sum(axis=1))
    return {s: np.concatenate(v) for s, v in out.items()}


def interval(values, level):
    tail = 100 * (1 - level) / 2
    low, high = np.percentile(values, [tail, 100 - tail])
    return [float(low), float(high)]


def model_scores(items, models, *, draws=10000, seed=20261210, level=0.95):
    """Accuracy under A and B, strict, lenient and flip rate per model, with bootstrap intervals."""
    ids, sums = item_matrix(items, models)
    if not ids:
        return {}
    point = {s: sums[s].sum(axis=0) / sums["n"].sum(axis=0) for s in STATS if s != "n"}
    boot = resampled(sums, draws_for(len(ids), draws, seed), STATS)
    result = {}
    for col, model in enumerate(models):
        result[model] = {"fields": int(sums["n"][:, col].sum()), "items": len(ids)}
        for s in ("A", "B", "strict", "lenient", "flip"):
            values = boot[s][:, col] / boot["n"][:, col]
            result[model][s] = {"estimate": float(point[s][col]), "interval": interval(values, level)}
    return result


def pooled_flip(items, models, *, draws=10000, seed=11, level=0.99):
    """T1 quantity: share of answers right under one label set and wrong under the other, pooled over models."""
    ids, sums = item_matrix(items, models)
    total = {s: sums[s].sum(axis=1, keepdims=True) for s in ("n", "flip")}
    boot = resampled(total, draws_for(len(ids), draws, seed), ("n", "flip"))
    values = boot["flip"][:, 0] / boot["n"][:, 0]
    return {"estimate": float(total["flip"].sum() / total["n"].sum()), "interval": interval(values, level),
            "level": level, "items": len(ids)}


def tau_b(x, y):
    """Kendall tau-b of two score vectors (ties allowed); None if undefined."""
    concordant = discordant = ties_x = ties_y = 0
    for i, j in combinations(range(len(x)), 2):
        dx, dy = np.sign(x[i] - x[j]), np.sign(y[i] - y[j])
        if dx == 0 and dy == 0:
            continue
        if dx == 0:
            ties_x += 1
        elif dy == 0:
            ties_y += 1
        elif dx == dy:
            concordant += 1
        else:
            discordant += 1
    denominator = np.sqrt((concordant + discordant + ties_x) * (concordant + discordant + ties_y))
    return float((concordant - discordant) / denominator) if denominator else None  # None: undefined (one model)


def _tau_draws(a, b):
    """Vectorised tau-b for draws x models arrays."""
    m = a.shape[1]
    pairs = list(combinations(range(m), 2))
    if not pairs:                                   # one model: no ranking to compare
        return np.full(a.shape[0], np.nan)
    dx = np.stack([np.sign(a[:, i] - a[:, j]) for i, j in pairs], axis=1)
    dy = np.stack([np.sign(b[:, i] - b[:, j]) for i, j in pairs], axis=1)
    both = (dx != 0) & (dy != 0)
    concordant = ((dx == dy) & both).sum(axis=1)
    discordant = ((dx != dy) & both).sum(axis=1)
    ties_x = ((dx == 0) & (dy != 0)).sum(axis=1)
    ties_y = ((dy == 0) & (dx != 0)).sum(axis=1)
    denominator = np.sqrt((concordant + discordant + ties_x) * (concordant + discordant + ties_y))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(denominator > 0, (concordant - discordant) / denominator, np.nan)


def rank_stability(items, models, *, draws=10000, seed=20261210, level=0.95):
    """Unrounded scores under A and B, Kendall tau-b with its bootstrap, flip probability for every pair."""
    ids, sums = item_matrix(items, models)
    point_a = sums["A"].sum(axis=0) / sums["n"].sum(axis=0)
    point_b = sums["B"].sum(axis=0) / sums["n"].sum(axis=0)
    boot = resampled(sums, draws_for(len(ids), draws, seed), ("n", "A", "B"))
    acc_a, acc_b = boot["A"] / boot["n"], boot["B"] / boot["n"]
    taus = _tau_draws(acc_a, acc_b)
    pairs = []
    for i, j in combinations(range(len(models)), 2):
        da, db = point_a[i] - point_a[j], point_b[i] - point_b[j]
        sa, sb = np.sign(acc_a[:, i] - acc_a[:, j]), np.sign(acc_b[:, i] - acc_b[:, j])
        flip = np.where((sa == 0) | (sb == 0), np.where(sa == sb, 0.0, 0.5), (sa != sb).astype(float))
        pairs.append({"pair": [models[i], models[j]], "difference under A": float(da), "difference under B": float(db),
                      "order changes": bool(np.sign(da) != np.sign(db)), "tie": bool(da == 0 or db == 0),
                      "flip probability": float(flip.mean())})
    finite = taus[~np.isnan(taus)]
    return {"items": len(ids), "fields": int(sums["n"][:, 0].sum()),
            "scores under A": dict(zip(models, map(float, point_a))),
            "scores under B": dict(zip(models, map(float, point_b))),
            "Kendall tau-b": tau_b(point_a, point_b),
            "tau-b interval": interval(finite, level) if len(finite) else None,
            "share of draws with tau below 1": float((finite < 1 - 1e-12).mean()) if len(finite) else None,
            "pairs": pairs}


def reversals(items, models, *, draws=10000, seed=11, level=0.99833):
    """T2: pairs whose difference interval lies below 0 under one label set and above 0 under the other."""
    ids, sums = item_matrix(items, models)
    boot = resampled(sums, draws_for(len(ids), draws, seed), ("n", "A", "B"))
    result = []
    for i, j in combinations(range(len(models)), 2):
        under = {}
        for s in ("A", "B"):
            point = (sums[s][:, i].sum() - sums[s][:, j].sum()) / sums["n"][:, i].sum()
            values = (boot[s][:, i] - boot[s][:, j]) / boot["n"][:, i]
            under[s] = {"estimate": float(point), "interval": interval(values, level)}
        a, b = under["A"]["interval"], under["B"]["interval"]
        result.append({"pair": [models[i], models[j]], "under A": under["A"], "under B": under["B"],
                       "significant reversal": bool((a[1] < 0 < b[0]) or (b[1] < 0 < a[0]))})
    return result


def robust_pairs(items, models, *, draws=10000, seed=20261210, support=0.975):
    """Model X is robustly ranked above Y when X's strict score exceeds Y's lenient score."""
    ids, sums = item_matrix(items, models)
    point_strict = sums["strict"].sum(axis=0) / sums["n"].sum(axis=0)
    point_lenient = sums["lenient"].sum(axis=0) / sums["n"].sum(axis=0)
    boot = resampled(sums, draws_for(len(ids), draws, seed), ("n", "strict", "lenient"))
    strict, lenient = boot["strict"] / boot["n"], boot["lenient"] / boot["n"]
    out = []
    for i, j in combinations(range(len(models)), 2):
        for x, y in ((i, j), (j, i)):
            if point_strict[x] > point_lenient[y]:
                share = float((strict[:, x] > lenient[:, y]).mean())
                out.append({"above": models[x], "below": models[y], "strict": float(point_strict[x]),
                            "lenient": float(point_lenient[y]), "bootstrap support": share,
                            "robust with 95% support": share >= support})
    return {"pairs": len(models) * (len(models) - 1) // 2, "robustly ranked": out}


def consensus_split(items):
    consensus = [i for i in items if i.labels_agree()]
    contested = [i for i in items if not i.labels_agree()]
    return consensus, contested


def ranking(scores):
    return [m for m, _ in sorted(scores.items(), key=lambda kv: -kv[1])]
