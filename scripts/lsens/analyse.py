#!/usr/bin/env python3
"""LSENS analyses (protocol-lsens.md, protocol-anomaly.md). CPU only; run with .venv-ll (numpy, scikit-learn).

Writes docs/results/lsens-analysis.json (aggregate numbers only: no label or answer text) and
docs/results/lsens-analysis.md. Parts whose GPU job has not finished are reported as "not available yet".
"""

import argparse
from collections import Counter
from datetime import date
import io
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
from PIL import Image

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(PROJECT / "labellens"))
from labellens.core import anomaly, scoring, table  # noqa: E402
from labellens.core.normalise import canon  # noqa: E402
from labellens.core.table import Item  # noqa: E402

DRAWS = 10000
SEED = 20261210
MODELS = ["qwen3vl-2b", "internvl25-2b", "smolvlm2-2b", "qwen3vl-8b", "llava-ov-7b"]
RESULTS = PROJECT / "docs/results"
TABLE = PROJECT / "runs/lsens/tables/twins.csv"


def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def parsed_answers(raw_path, schema_of):
    """{doc id: {field: value}} from a raw answer file, parsed exactly as the STYLES scoring does."""
    from trustdoc.styles.score import value_of

    out = {}
    for row in jsonl(raw_path) if Path(raw_path).is_file() else []:
        doc, _, kind = row["id"].partition("|")
        out[(doc, kind)] = value_of(row, schema_of(doc))[1]
    return out


# ---------------------------------------------------------------- Part 1 (stored answers)

def part1(t):
    groups = {g: [i for i in t.items if i.group == g] for g in t.groups}
    groups["pooled"] = t.items
    out = {"2a rank stability": {}, "2b intervals": {}, "2b robust pairs": {}, "2c consensus": {}}
    changes = 0
    for name, items in groups.items():
        rs = scoring.rank_stability(items, t.models, draws=DRAWS, seed=SEED)
        out["2a rank stability"][name] = rs
        if name != "pooled":
            changes += sum(1 for p in rs["pairs"] if p["order changes"] or p["tie"])
        out["2b intervals"][name] = scoring.model_scores(items, t.models, draws=DRAWS, seed=SEED)
        out["2b robust pairs"][name] = scoring.robust_pairs(items, t.models, draws=DRAWS, seed=SEED)
        consensus, contested = scoring.consensus_split(items)
        entry = {"fields": len(items), "consensus fields": len(consensus), "contested fields": len(contested),
                 "consensus scores": scoring.model_scores(consensus, t.models, draws=DRAWS, seed=SEED),
                 "contested scores": scoring.model_scores(contested, t.models, draws=DRAWS, seed=SEED)}
        cons = {m: entry["consensus scores"][m]["A"]["estimate"] for m in t.models}
        entry["consensus ranking"] = scoring.ranking(cons)
        entry["tau-b consensus vs A"] = scoring.tau_b([cons[m] for m in t.models],
                                                      [rs["scores under A"][m] for m in t.models])
        entry["tau-b consensus vs B"] = scoring.tau_b([cons[m] for m in t.models],
                                                      [rs["scores under B"][m] for m in t.models])
        out["2c consensus"][name] = entry
    out["2a decision"] = {
        "pairs with a different order or a tie in the unrounded point estimates (per source)": changes,
        "abstract sentence": ("keep 'none of 30 model pairs changed order'" if changes == 0 else
                              "replace by 'no model pair showed a significant reversal (T2)'")}
    return out


def part2d(t):
    tr = anomaly.triage(t)
    records = tr["records"]
    kinds = Counter((r["group"], r["field"], r["kind"]) for r in records if r["kind"] != "identical")
    rules = Counter(rule.split(" (")[0] if "length" in rule else rule for r in records
                    for w in "AB" for rule in r["plausibility"][w])
    iso = [r["isolation"] for r in records if r["isolation"] is not None]
    top = sorted(records, key=lambda r: -(r["isolation"] or -1e9))[: max(1, len(records) // 20)]
    out = {"fields": len(records), "score mode": tr["mode"], "classes": tr["counts"],
           "classes by field": {f: dict(Counter(r["class"] for r in records if r["field"] == f))
                                for f in sorted({r["field"] for r in records})},
           "flag-eligible (k >= 4, consensus matches neither label)": sum(r["flag-eligible"] for r in records),
           "S4 kinds (labels differ)": {f"{g}/{f}/{k}": n for (g, f, k), n in sorted(kinds.items())},
           "S5 rules fired": dict(rules.most_common()),
           "fields with any plausibility rule": sum(1 for r in records if r["S5"] > 0),
           "IsolationForest": None if not iso else {
               "fields scored": len(iso),
               "top 5% classes": dict(Counter(r["class"] for r in top)),
               "top 5% with a plausibility rule": sum(1 for r in top if r["S5"] > 0)}}
    # Secondary, unvalidated: remove model-only "suspected label error" fields and re-test T1/T2.
    keep = {(r["item_id"], r["field"]) for r in records if r["class"] != "suspected label error"}
    kept = [i for i in t.items if i.key in keep]
    out["without suspected label errors (unvalidated)"] = {
        "fields removed": len(t.items) - len(kept),
        "T1": scoring.pooled_flip(kept, t.models, draws=DRAWS, seed=11),
        "T2 significant reversals": sum(sum(p["significant reversal"] for p in scoring.reversals(
            [i for i in kept if i.group == g], t.models, draws=DRAWS, seed=11)) for g in t.groups),
        "T2 pairs": sum(len(t.models) * (len(t.models) - 1) // 2 for _ in t.groups)}
    return out, tr


def cluster_check():
    """Selected twins: one ReceiptBench copy per source image? All twins: agreement with cluster bootstrap."""
    selected = jsonl(PROJECT / "runs/styles/data/twins.jsonl")
    out = {"selected twins": len(selected), "distinct source images among selected": len(
        {t["source_id"] for t in selected})}
    everything = jsonl(PROJECT / "runs/styles/twins/twins.jsonl")
    out["all twins"], out["distinct source images among all twins"] = len(everything), len(
        {t["source_id"] for t in everything})
    rows = []
    for t in everything:
        for f in t["shared"]:
            a, b = canon(f, t["source_fields"][f]), canon(f, t["rb_fields"][f])
            rows.append((t["rb_id"], t["source_id"], t["source"], f, float(a is not None and a == b)))
    agreement = {}
    for source in sorted({r[2] for r in rows}):
        for f in ("company", "date", "total"):
            chosen = [r for r in rows if r[2] == source and r[3] == f]
            if not chosen:
                continue
            entry = {"fields": len(chosen), "agree": float(np.mean([r[4] for r in chosen]))}
            for label, key in (("document", 0), ("source image", 1)):
                ids = sorted({r[key] for r in chosen})
                index = {d: k for k, d in enumerate(ids)}
                n, s = np.zeros(len(ids)), np.zeros(len(ids))
                for r in chosen:
                    n[index[r[key]]] += 1
                    s[index[r[key]]] += r[4]
                draws = scoring.draws_for(len(ids), DRAWS, SEED)
                values = s[draws].sum(axis=1) / n[draws].sum(axis=1)
                entry[f"{label} bootstrap 95%"] = scoring.interval(values, 0.95)
                entry[f"{label} clusters"] = len(ids)
            agreement[f"{source}/{f}"] = entry
    out["label agreement, all twins"] = agreement
    return out


# ---------------------------------------------------------------- B1

def text_lines(path):
    grey = Image.open(path).convert("L")
    height = 1000
    grey = grey.resize((max(1, round(grey.width * height / grey.height)), height))
    a = np.asarray(grey, dtype=np.uint8)
    hist = np.bincount(a.ravel(), minlength=256).astype(float)
    total, cumulative, mean_all = hist.sum(), np.cumsum(hist), np.cumsum(hist * np.arange(256))
    best, threshold = -1, 128
    for t_ in range(1, 255):
        w0, w1 = cumulative[t_], total - cumulative[t_]
        if w0 == 0 or w1 == 0:
            continue
        m0, m1 = mean_all[t_] / w0, (mean_all[-1] - mean_all[t_]) / w1
        between = w0 * w1 * (m0 - m1) ** 2
        if between > best:
            best, threshold = between, t_
    dark = ((a <= threshold).mean(axis=1) >= 0.01)
    bands, run = 0, 0
    for row in dark:
        run = run + 1 if row else 0
        if run == 3:
            bands += 1
    return bands


def original_pixels(rb_ids):
    images = zipfile.ZipFile(PROJECT / "runs/rb/downloads/ReceiptBench_image_v1.zip")
    names = {n.split("/")[-1].rsplit(".", 1)[0]: n for n in images.namelist() if not n.endswith("/")}
    out = {}
    for rb in rb_ids:
        with Image.open(io.BytesIO(images.read(names[rb.split("/")[-1]]))) as im:
            out[rb] = im.width * im.height
    return out


def terciles(values):
    cuts = np.quantile(np.asarray(values, dtype=float), [1 / 3, 2 / 3])
    return lambda v: int(np.searchsorted(cuts, v, side="right"))


def b1(raw_root=None):
    raw_root = Path(raw_root or PROJECT / "runs/lsens/b1/raw")
    nontwins = jsonl(PROJECT / "runs/lsens/data/nontwins.jsonl")
    from trustdoc.lsens import config as lsens_config

    rerun = bool(lsens_config().get("b1_rerun_twins"))
    expected = len(nontwins) + (529 if rerun else 0)
    present = [m for m in MODELS if (raw_root / f"{m}.jsonl").is_file()
               and len(jsonl(raw_root / f"{m}.jsonl")) >= expected]
    failed_dir = raw_root.parent / "failed"
    failed = sorted(p.stem for p in failed_dir.glob("*.json")) if failed_dir.is_dir() else []
    # Amendment 2: a model that failed its smoke test (e.g. out of memory on 11 GB) is skipped; B1 needs at least 4.
    if len(present) + len(failed) < len(MODELS) or len(present) < 4:
        return {"available": False, "models finished": present, "models failed": failed}
    models = present
    twins = [t for t in jsonl(PROJECT / "runs/styles/data/twins.jsonl") if t["shared"] == ["company", "date", "total"]]
    docs = [("twin", t) for t in twins] + [("non-twin", n) for n in nontwins]
    pixels = original_pixels([d["rb_id"] for _, d in docs])
    lines = {d["rb_id"]: text_lines(d["image"]) for _, d in docs}
    fields = ("company", "date", "total")
    rows = []  # (group, doc, field, model, right, proxies)
    answers = {}
    twin_source = raw_root if rerun else PROJECT / "runs/styles/raw"
    for m in models:
        answers[("twin", m)] = parsed_answers(twin_source / f"{m}.jsonl", lambda d: list(fields))
        answers[("non-twin", m)] = parsed_answers(raw_root / f"{m}.jsonl", lambda d: list(fields))
    for group, d in docs:
        for f in fields:
            labels = [d["rb_fields"][f]] + ([] if f == "date" else list(d["rb_alternatives"].get(f, [])))
            normal = {canon(f, x) for x in labels} - {None}
            length = len(canon(f, d["rb_fields"][f]) or "")
            for m in models:
                value = answers[(group, m)].get((d["rb_id"], "standard"), {}).get(f)
                right = float(canon(f, value) is not None and canon(f, value) in normal)
                rows.append((group, d["rb_id"], f, m, right, pixels[d["rb_id"]], lines[d["rb_id"]], length))
    px_t = terciles([pixels[d["rb_id"]] for _, d in docs])
    ln_t = terciles([lines[d["rb_id"]] for _, d in docs])
    len_t = {f: terciles([r[7] for r in rows if r[2] == f and r[3] == models[0]]) for f in fields}
    strata = sorted({(r[2], px_t(r[5]), ln_t(r[6]), len_t[r[2]](r[7])) for r in rows})
    s_index = {s: k for k, s in enumerate(strata)}
    matrices = {}
    for group in ("twin", "non-twin"):
        ids = sorted({r[1] for r in rows if r[0] == group})
        d_index = {d: k for k, d in enumerate(ids)}
        n = np.zeros((len(ids), len(strata), len(models)))
        s = np.zeros_like(n)
        for r in rows:
            if r[0] != group:
                continue
            k = s_index[(r[2], px_t(r[5]), ln_t(r[6]), len_t[r[2]](r[7]))]
            n[d_index[r[1]], k, models.index(r[3])] += 1
            s[d_index[r[1]], k, models.index(r[3])] += r[4]
        matrices[group] = (n, s)
    (nt, st), (nn, sn) = matrices["twin"], matrices["non-twin"]
    both = (nt.sum(axis=(0, 2)) > 0) & (nn.sum(axis=(0, 2)) > 0)
    weights = nt[:, :, 0].sum(axis=0)
    dropped_share = float(weights[~both].sum() / weights.sum())
    w = np.where(both, weights, 0) / weights[both].sum()

    def standardised(nt_, st_, nn_, sn_):
        with np.errstate(invalid="ignore", divide="ignore"):
            at, an = st_ / nt_, sn_ / nn_  # strata x models
        valid = both & ~np.isnan(at).any(axis=1) & ~np.isnan(an).any(axis=1)
        ww = np.where(valid, w, 0)
        ww = ww / ww.sum()
        return (np.nan_to_num(at - an) * ww[:, None]).sum(axis=0)

    point = standardised(nt.sum(0), st.sum(0), nn.sum(0), sn.sum(0))
    raw_diff = st.sum((0, 1)) / nt.sum((0, 1)) - sn.sum((0, 1)) / nn.sum((0, 1))
    rng = np.random.default_rng(SEED)
    boots = []
    for _ in range(DRAWS):
        it, in_ = rng.integers(0, len(nt), len(nt)), rng.integers(0, len(nn), len(nn))
        boots.append(standardised(nt[it].sum(0), st[it].sum(0), nn[in_].sum(0), sn[in_].sum(0)))
    boots = np.array(boots)
    pooled_boot = boots.mean(axis=1)
    pooled = {"estimate": float(point.mean()), "interval": scoring.interval(pooled_boot, 0.99)}
    positive = int((point > 0).sum())
    if pooled["interval"][0] > 0.02 and positive >= 4:
        verdict = "evidence consistent with contamination (weak detector; source confound remains)"
    elif pooled["interval"][1] < 0.02:
        verdict = "no evidence of contamination by this detector"
    else:
        verdict = "inconclusive"
    proxies = {g: {"documents": len({r[1] for r in rows if r[0] == g}),
                   "median pixels": float(np.median([pixels[d["rb_id"]] for gg, d in docs if gg == g])),
                   "median text lines": float(np.median([lines[d["rb_id"]] for gg, d in docs if gg == g]))}
               for g in ("twin", "non-twin")}
    return {"available": True, "verdict": verdict, "pooled standardised difference": pooled,
            "models with a positive difference": positive, "models": models, "models failed": failed,
            "twin answers": "re-answered in the B1 job (amendment 2)" if rerun else "stored STYLES answers",
            "per model": {m: {"standardised difference": float(point[k]),
                              "interval99": scoring.interval(boots[:, k], 0.99),
                              "raw difference": float(raw_diff[k]),
                              "twin accuracy": float(st[:, :, k].sum() / nt[:, :, k].sum()),
                              "non-twin accuracy": float(sn[:, :, k].sum() / nn[:, :, k].sum())}
                          for k, m in enumerate(models)},
            "strata": len(strata), "strata with both groups": int(both.sum()),
            "twin share in dropped strata": dropped_share, "groups": proxies,
            "unreadable non-twins skipped": len(json.loads(
                (PROJECT / "runs/lsens/data/nontwins-summary.json").read_text())["unreadable skipped"])}


# ---------------------------------------------------------------- D3

def d3(root=None):
    from trustdoc.lsens.data import d3_twins, selected_twins

    root = Path(root or PROJECT / "runs/lsens/d3/raw")
    twins = d3_twins(selected_twins(PROJECT))
    present = [m for m in MODELS if (root / f"{m}.jsonl").is_file() and len(jsonl(root / f"{m}.jsonl")) >= 2 * len(twins)]
    failed_dir = root.parent / "failed"
    failed = sorted(p.stem for p in failed_dir.glob("*.json")) if failed_dir.is_dir() else []
    # Amendment 2: models that failed their smoke test are skipped; pooled T3 is over the models that ran.
    if not present or len(present) + len(failed) < len(MODELS):
        return {"available": False, "models finished": present, "models failed": failed, "twins": len(twins)}
    models = present
    ids = [t["rb_id"] for t in twins]
    out = {"available": True, "twins": len(twins), "models": {}, "models failed": failed,
           "standard baseline": "stored STYLES answers (A100, BF16)"}
    per_doc = {}
    for m in models:
        got = parsed_answers(root / f"{m}.jsonl", lambda d: ["company"])
        standard = parsed_answers(PROJECT / "runs/styles/raw" / f"{m}.jsonl",
                                  lambda d: next(t["shared"] for t in twins if t["rb_id"] == d) if d in ids else [])
        entry = {}
        for prompt in ("shortest", "full", "standard"):
            source = standard if prompt == "standard" else got
            rows = []
            for t in twins:
                value = canon("company", (source.get((t["rb_id"], prompt)) or {}).get("company"))
                a, b = canon("company", t["source_fields"]["company"]), canon("company", t["rb_fields"]["company"])
                alts = {canon("company", x) for x in t["rb_alternatives"].get("company", [])}
                short = min((a, b), key=len)
                ra, rb = value is not None and value == a, value is not None and (value == b or value in alts)
                rows.append({"short": float(value is not None and value == short), "A": float(ra), "B": float(rb),
                             "strict": float(ra and rb), "lenient": float(ra or rb)})
            entry[prompt] = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
            per_doc[(m, prompt)] = np.array([r["short"] for r in rows])
        diff = per_doc[(m, "shortest")] - per_doc[(m, "full")]
        draws = scoring.draws_for(len(diff), DRAWS, SEED)
        lower = scoring.interval(diff[draws].mean(axis=1), 0.99)
        entry["T3"] = {"difference": float(diff.mean()), "interval99": lower, "passed": lower[0] > 0.02}
        out["models"][m] = entry
    pooled = np.mean([per_doc[(m, "shortest")] - per_doc[(m, "full")] for m in models], axis=0)
    draws = scoring.draws_for(len(pooled), DRAWS, SEED)
    iv = scoring.interval(pooled[draws].mean(axis=1), 0.99)
    out["T3 pooled"] = {"difference": float(pooled.mean()), "interval99": iv, "passed": iv[0] > 0.02}
    return out


# ---------------------------------------------------------------- B2 and teacher-forced status

def b2(t, root=None):
    from trustdoc.lsens import config as lsens_config

    if root is None and lsens_config().get("b2_dropped"):
        return {"available": False, "dropped": lsens_config()["b2_dropped"], "failed candidates": []}
    root = Path(root or PROJECT / "runs/lsens/b2")
    chosen = root / "chosen.json"
    if not chosen.is_file():
        failed = sorted(p.stem for p in (root / "failed").glob("*.json")) if (root / "failed").is_dir() else []
        return {"available": False, "failed candidates": failed}
    name = json.loads(chosen.read_text())["model"]
    twins = {d["rb_id"]: d for d in jsonl(PROJECT / "runs/styles/data/twins.jsonl")}
    answers = parsed_answers(root / "raw" / f"{name}.jsonl", lambda d: twins[d]["shared"])
    items = []
    for i in t.items:
        copy = Item(i.item_id, i.field, i.group, i.label_a, i.label_b, i.alt_a, i.alt_b, dict(i.answers))
        copy.answers[name] = (answers.get((i.item_id, "standard")) or {}).get(i.field)
        items.append(copy)
    models = t.models + [name]
    reversals = {g: scoring.reversals([i for i in items if i.group == g], models, draws=DRAWS, seed=11)
                 for g in t.groups}
    return {"available": True, "model": name,
            "T1 (six models)": scoring.pooled_flip(items, models, draws=DRAWS, seed=11),
            "T2 (six models)": {"pairs": sum(len(v) for v in reversals.values()),
                                "significant reversals": sum(p["significant reversal"] for v in reversals.values()
                                                             for p in v)},
            "rank stability": {g: scoring.rank_stability([i for i in items if i.group == g], models, draws=DRAWS,
                                                         seed=SEED) for g in t.groups},
            "scores": scoring.model_scores(items, models, draws=DRAWS, seed=SEED)}


def tf_status():
    root = PROJECT / "runs/lsens/tf"
    out = {}
    for m in MODELS:
        check = root / f"{m}.check.json"
        done = len(jsonl(root / f"{m}.jsonl")) if (root / f"{m}.jsonl").is_file() else 0
        failed = root / "failed" / f"{m}.json"
        out[m] = {"documents scored": done, "complete": done >= 1005,
                  "argmax check": json.loads(check.read_text()) if check.is_file() else None,
                  "failed": json.loads(failed.read_text()).get("error", "")[:120] if failed.is_file() else None}
    return out


# ---------------------------------------------------------------- report

def pct(x, digits=1):
    return "–" if x is None else f"{100 * x:.{digits}f}"


def iv(v):
    return f"[{pct(v[0])}, {pct(v[1])}]"


def markdown(r):
    L = ["# Label sensitivity follow-ups (LSENS): results\n",
         "Pre-set rules: [protocol-lsens.md](../methodology/protocol-lsens.md) and "
         "[protocol-anomaly.md](../methodology/protocol-anomaly.md). Generated by `scripts/lsens/analyse.py` from the "
         f"stored answers and the LSENS job outputs on {r['date']}. Set A = source dataset labels, set B = ReceiptBench "
         "labels; the two sets were produced separately (whether ReceiptBench's annotators saw the source labels is "
         "not stated). No person has reviewed any anomaly flag.\n"]
    p1 = r["part1"]
    st = r["styles recomputed"]
    L += ["## STYLES criteria recomputed with the LabelLens core\n",
          f"T1: {pct(st['T1']['estimate'])} points, 99% interval {iv(st['T1']['interval'])}, {st['T1']['items']} twins, "
          f"{st['fields']} fields. T2: {st['T2']['significant reversals']} significant reversals among {st['T2']['pairs']} "
          "model pairs.\n"]
    L.append("## 2a Rank stability\n")
    L.append(f"Decision for the abstract: {p1['2a decision']['abstract sentence']} "
             f"({p1['2a decision']['pairs with a different order or a tie in the unrounded point estimates (per source)']}"
             " of 30 source-pairs have a different order or a tie in the unrounded point estimates).\n")
    L += ["| Source | Kendall tau-b | 95% interval | Draws with tau < 1 | Pairs with order change or tie | Largest flip probability |",
          "|---|---|---|---|---|---|"]
    for g, rs in p1["2a rank stability"].items():
        changed = [p for p in rs["pairs"] if p["order changes"] or p["tie"]]
        worst = max(rs["pairs"], key=lambda p: p["flip probability"])
        L.append(f"| {g} | {rs['Kendall tau-b']:.2f} | [{rs['tau-b interval'][0]:.2f}, {rs['tau-b interval'][1]:.2f}] | "
                 f"{pct(rs['share of draws with tau below 1'])}% | {len(changed)} | "
                 f"{worst['flip probability']:.2f} ({' vs '.join(worst['pair'])}) |")
    for g, rs in p1["2a rank stability"].items():
        for p in rs["pairs"]:
            if p["order changes"] or p["tie"]:
                L.append(f"- {g}: {p['pair'][0]} minus {p['pair'][1]}: {pct(p['difference under A'], 2)} points under A, "
                         f"{pct(p['difference under B'], 2)} under B; flip probability {p['flip probability']:.2f}")
    L += ["\n## 2b Label-sensitivity interval [strict, lenient]\n",
          "| Source | Model | Strict % [95%] | Lenient % [95%] | Width (flip rate) % | Under A % | Under B % |",
          "|---|---|---|---|---|---|---|"]
    for g, ms in p1["2b intervals"].items():
        for m, s in ms.items():
            L.append(f"| {g} | {m} | {pct(s['strict']['estimate'])} {iv(s['strict']['interval'])} | "
                     f"{pct(s['lenient']['estimate'])} {iv(s['lenient']['interval'])} | {pct(s['flip']['estimate'])} | "
                     f"{pct(s['A']['estimate'])} | {pct(s['B']['estimate'])} |")
    L.append("")
    for g, rp in p1["2b robust pairs"].items():
        robust = [x for x in rp["robustly ranked"] if x["robust with 95% support"]]
        L.append(f"- Robustly ranked pairs, {g}: {len(rp['robustly ranked'])} of {rp['pairs']} by point estimate, "
                 f"{len(robust)} with 95% support.")
    L += ["\n## 2c Consensus subset\n",
          "| Source | Fields | Consensus | Contested | Consensus ranking | tau-b vs A | tau-b vs B |", "|---|---|---|---|---|---|---|"]
    for g, c in p1["2c consensus"].items():
        L.append(f"| {g} | {c['fields']} | {c['consensus fields']} | {c['contested fields']} | "
                 f"{' > '.join(c['consensus ranking'])} | {c['tau-b consensus vs A']:.2f} | {c['tau-b consensus vs B']:.2f} |")
    L += ["\n| Model | Consensus fields % [95%] | Contested, under A % | Contested, under B % | Contested strict % | Contested lenient % |",
          "|---|---|---|---|---|---|"]
    pc = p1["2c consensus"]["pooled"]
    for m, s in pc["consensus scores"].items():
        c = pc["contested scores"][m]
        L.append(f"| {m} | {pct(s['A']['estimate'])} {iv(s['A']['interval'])} | {pct(c['A']['estimate'])} | "
                 f"{pct(c['B']['estimate'])} | {pct(c['strict']['estimate'])} | {pct(c['lenient']['estimate'])} |")
    a = r["anomaly"]
    L += ["\n## 2d Anomaly classes (A1; candidates, not verified errors)\n",
          f"Score mode: {a['score mode']}. Fields: {a['fields']}. Flag-eligible fields (at least 4 of 5 models agree on a "
          f"value that matches neither label): {a['flag-eligible (k >= 4, consensus matches neither label)']}. "
          f"Fields with any plausibility rule: {a['fields with any plausibility rule']}.\n",
          "| Source | Clean | Style conflict | Suspected label error | Hard or ambiguous |", "|---|---|---|---|---|"]
    for g, c in a["classes"].items():
        L.append(f"| {g} | {c['clean']} | {c['style conflict']} | {c['suspected label error']} | {c['hard or ambiguous']} |")
    w = a["without suspected label errors (unvalidated)"]
    L.append(f"\nWithout the {w['fields removed']} model-only suspected label errors (unvalidated, secondary): T1 "
             f"{pct(w['T1']['estimate'])} points, 99% {iv(w['T1']['interval'])}; T2 {w['T2 significant reversals']} "
             f"significant reversals among {w['T2 pairs']} pairs.")
    if a["IsolationForest"]:
        L.append(f"IsolationForest baseline: the top 5% of fields by label-string outlier score are "
                 f"{a['IsolationForest']['top 5% classes']}.")
    cc = r["cluster check"]
    L += ["\n## Cluster bootstrap by source image\n",
          f"The {cc['selected twins']} selected twins come from {cc['distinct source images among selected']} distinct "
          "source images, so for them the cluster bootstrap equals the document bootstrap. All twins: "
          f"{cc['all twins']} from {cc['distinct source images among all twins']} source images.\n",
          "| Source / field | Fields | Agree % | Document bootstrap 95% | Source-image bootstrap 95% |", "|---|---|---|---|---|"]
    for k, e in cc["label agreement, all twins"].items():
        L.append(f"| {k} | {e['fields']} | {pct(e['agree'])} | {iv(e['document bootstrap 95%'])} | "
                 f"{iv(e['source image bootstrap 95%'])} |")
    b = r["B1"]
    L.append("\n## B1 Contamination (weak detector)\n")
    if not b["available"]:
        L.append(f"Not available yet (models finished: {', '.join(b['models finished']) or 'none'}).")
    else:
        L += [f"**Verdict: {b['verdict']}.** Pooled standardised difference (twins minus non-twins, ReceiptBench labels): "
              f"{pct(b['pooled standardised difference']['estimate'])} points, 99% "
              f"{iv(b['pooled standardised difference']['interval'])}; {b['models with a positive difference']} of {len(b['per model'])} "
              f"models positive. Strata: {b['strata with both groups']} of {b['strata']} hold both groups; "
              f"{pct(b['twin share in dropped strata'])}% of twin fields fall in dropped strata.\n",
              "| Model | Twins % | Non-twins % | Raw difference | Standardised difference [99%] |", "|---|---|---|---|---|"]
        for m, e in b["per model"].items():
            L.append(f"| {m} | {pct(e['twin accuracy'])} | {pct(e['non-twin accuracy'])} | {pct(e['raw difference'])} | "
                     f"{pct(e['standardised difference'])} {iv(e['interval99'])} |")
        L.append("\nConfound: twins and non-twins may come from different sources (crawled public sets vs crowdsourced "
                 "photos); strata on resolution, text lines, label length and field reduce but do not remove it.")
    d = r["D3"]
    L.append("\n## D3 Steering the shop-name style\n")
    if not d["available"]:
        L.append(f"Not available yet (models finished: {', '.join(d['models finished']) or 'none'}; {d['twins']} twins).")
    else:
        t3 = d["T3 pooled"]
        L += [f"**T3 (pooled over {len(d['models'])} models; skipped as not fitting: "
              f"{', '.join(d.get('models failed') or []) or 'none'}): {'passed' if t3['passed'] else 'not passed'}.** "
              "match-short under "
              f"'shortest' minus under 'full': {pct(t3['difference'])} points, 99% {iv(t3['interval99'])}, "
              f"{d['twins']} twins.\n",
              "| Model | Prompt | Match-short % | Under A % | Under B % | Strict % | Lenient % | T3 |", "|---|---|---|---|---|---|---|---|"]
        for m, e in d["models"].items():
            for prompt in ("standard", "shortest", "full"):
                x = e[prompt]
                t3m = (f"{pct(e['T3']['difference'])} {iv(e['T3']['interval99'])} "
                       f"{'passed' if e['T3']['passed'] else 'not passed'}") if prompt == "shortest" else ""
                L.append(f"| {m} | {prompt} | {pct(x['short'])} | {pct(x['A'])} | {pct(x['B'])} | {pct(x['strict'])} | "
                         f"{pct(x['lenient'])} | {t3m} |")
    e = r["B2"]
    L.append("\n## B2 Stronger model (secondary)\n")
    if not e["available"] and e.get("dropped"):
        L.append(f"Dropped: {e['dropped']}.")
    elif not e["available"]:
        L.append(f"Not available yet (failed candidates: {', '.join(e['failed candidates']) or 'none'}).")
    else:
        L.append(f"Model: {e['model']}. Six models: T1 {pct(e['T1 (six models)']['estimate'])} points, 99% "
                 f"{iv(e['T1 (six models)']['interval'])}; T2 {e['T2 (six models)']['significant reversals']} significant "
                 f"reversals among {e['T2 (six models)']['pairs']} pairs.")
        for g, rs in e["rank stability"].items():
            L.append(f"- {g}: Kendall tau-b {rs['Kendall tau-b']:.2f}; {e['model']} under A "
                     f"{pct(rs['scores under A'][e['model']])}%, under B {pct(rs['scores under B'][e['model']])}%")
    L.append("\n## Teacher-forced scoring (S2, S3)\n")
    for m, s in r["teacher-forced"].items():
        chk = s["argmax check"]
        if s.get("failed") and not s["documents scored"]:
            reason = "out of memory" if "OutOfMemory" in s["failed"] else "failed"
            L.append(f"- {m}: did not fit on the GPU ({reason}); skipped, no log-probabilities")
            continue
        L.append(f"- {m}: {s['documents scored']} of 1005 documents scored"
                 f"{'' if s['complete'] or not s['documents scored'] else ' (incomplete: not used)'}; argmax check "
                 f"{'not run yet' if chk is None else ('%.3f' % chk['argmax share']) + (' passed' if chk['passed'] else ' FAILED')}")
    L.append("")
    return "\n".join(L)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    t = table.read(TABLE.read_text())
    result = {"date": date.today().isoformat(), "table warnings": t.warnings, "part1": part1(t)}
    reversals = {g: scoring.reversals([i for i in t.items if i.group == g], t.models, draws=DRAWS, seed=11)
                 for g in t.groups}
    result["styles recomputed"] = {
        "T1": scoring.pooled_flip(t.items, t.models, draws=DRAWS, seed=11),
        "T2": {"pairs": sum(len(v) for v in reversals.values()),
               "significant reversals": sum(p["significant reversal"] for v in reversals.values() for p in v)},
        "models": t.models, "fields": len(t.items)}
    result["anomaly"], _ = part2d(t)
    result["cluster check"] = cluster_check()
    result["B1"] = b1()
    result["D3"] = d3()
    result["B2"] = b2(t)
    result["teacher-forced"] = tf_status()
    (RESULTS / "lsens-analysis.json").write_text(json.dumps(result, indent=1, default=float))
    (RESULTS / "lsens-analysis.md").write_text(markdown(result))
    print("written docs/results/lsens-analysis.json and lsens-analysis.md")


if __name__ == "__main__":
    main()
