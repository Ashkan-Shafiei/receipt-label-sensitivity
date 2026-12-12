"""Headline numbers of the paper, read from the saved result file and formatted exactly as the report prints them.

The app, the README and the drift tests use these strings; the digest (docs/results/DIGEST.md) must contain them.
"""

import json
from pathlib import Path


def pct(x, digits=1):
    return "–" if x is None else f"{100 * x:.{digits}f}"


def iv(v):
    return f"[{pct(v[0])}, {pct(v[1])}]"


def load(results_dir):
    path = Path(results_dir) / "lsens-analysis.json"
    return json.loads(path.read_text()) if path.is_file() else None


def headline(results_dir):
    """{name: string or list of strings}, each a fragment of a line in DIGEST.md."""
    r = load(results_dir)
    if r is None:
        return {}
    st = r["styles recomputed"]
    out = {"T1": f"{pct(st['T1']['estimate'])} points, 99% interval {iv(st['T1']['interval'])}",
           "T2": f"{st['T2']['significant reversals']} significant reversals among {st['T2']['pairs']} model pairs"}
    out["intervals"] = [f"| pooled | {m} | {pct(s['strict']['estimate'])} {iv(s['strict']['interval'])} | "
                        f"{pct(s['lenient']['estimate'])} {iv(s['lenient']['interval'])} | {pct(s['flip']['estimate'])} |"
                        for m, s in r["part1"]["2b intervals"]["pooled"].items()]
    out["tau"] = [f"| {g} | {rs['Kendall tau-b']:.2f} |" for g, rs in r["part1"]["2a rank stability"].items()]
    c = r["anomaly"]["classes"]["all"]
    out["classes"] = f"| all | {c['clean']} | {c['style conflict']} | {c['suspected label error']} | {c['hard or ambiguous']} |"
    if r["B1"].get("available"):
        out["B1"] = f"**Verdict: {r['B1']['verdict']}.**"
    if r["D3"].get("available"):
        t3 = r["D3"]["T3 pooled"]
        out["D3"] = f"{pct(t3['difference'])} points, 99% {iv(t3['interval99'])}"
    return out


def model_table(results_dir, group="pooled"):
    """Rows for the README and the app: model, under A, under B, strict [95%], lenient [95%], width."""
    r = load(results_dir)
    if r is None:
        return []
    rows = []
    for m, s in r["part1"]["2b intervals"][group].items():
        rows.append({"model": m, "A": s["A"]["estimate"], "B": s["B"]["estimate"],
                     "strict": s["strict"]["estimate"], "strict95": s["strict"]["interval"],
                     "lenient": s["lenient"]["estimate"], "lenient95": s["lenient"]["interval"],
                     "width": s["flip"]["estimate"]})
    return rows
