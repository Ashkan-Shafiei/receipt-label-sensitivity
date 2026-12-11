#!/usr/bin/env python3
"""Human review of anomaly candidates (protocol-anomaly.md, T4). CPU only; run with .venv-ll.

``make``   draws 200 fields (50 per quartile of the combined score, seed 20261210), writes a self-contained,
           shuffled, blind HTML sheet to docs/report/anomaly-review/ (git-ignored: it embeds receipt images) and the
           key to runs/lsens/review/key.json (kept apart from the reviewer).
``score``  reads the CSV the sheet downloads and writes docs/results/lsens-anomaly-review.md and .json: precision per
           quartile with Wilson intervals, T4, the calibrated threshold and its single test-half evaluation, weighted
           AUROC/AUPRC for the score and every baseline, and the re-scored T1/T2 without the flagged fields.

The reviewer is the author. No answer is ever written by a program or an AI.
"""

import base64
import csv
import html
import io
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "labellens"))
from labellens.core import anomaly, scoring, table, validation  # noqa: E402

OUT = PROJECT / "docs/report/anomaly-review"
KEY = PROJECT / "runs/lsens/review/key.json"
TABLE = PROJECT / "runs/lsens/tables/twins.csv"
SEED = 20261210
BUTTONS = validation.ANSWERS


def images():
    return {json.loads(l)["rb_id"]: json.loads(l)["image"]
            for l in (PROJECT / "runs/styles/data/twins.jsonl").read_text().splitlines()}


def jpeg_b64(path, height=900):
    image = Image.open(path).convert("RGB")
    if image.height > height:
        image = image.resize((max(1, int(image.width * height / image.height)), height))
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=82)
    return base64.b64encode(buffer.getvalue()).decode()


def make():
    t = table.read(TABLE.read_text())
    tr = anomaly.triage(t)
    records = tr["records"]
    base = anomaly.baselines(records)
    position = {id(r): k for k, r in enumerate(records)}
    sample, cuts = validation.quartile_sample(records, 50, SEED)
    rng = np.random.default_rng(SEED + 1)
    paths = images()
    cards, key = [], []
    for number, s in enumerate(sample, 1):
        r = s["record"]
        case = f"F{number:03d}"
        swap = bool(rng.integers(0, 2))
        shown = [r["label_B"], r["label_A"]] if swap else [r["label_A"], r["label_B"]]
        answers = [r["answers"][m] for m in t.models]
        answers = [answers[i] for i in rng.permutation(len(answers))]
        listing = "".join(f"<li>{html.escape(a) if a else '<i>no value</i>'}</li>" for a in answers)
        buttons = "".join(f'<label><input type="radio" name="{case}" value="{b}"> {b}</label>' for b in BUTTONS)
        cards.append(
            f'<section class="card" id="{case}"><h3>{case} - field: {html.escape(r["field"])}</h3><div class="row">'
            f'<img alt="receipt {case}" src="data:image/jpeg;base64,{jpeg_b64(paths[r["item_id"]])}">'
            f'<div><p><b>Label in set A:</b> {html.escape(shown[0] or "(empty)")}<br>'
            f'<b>Label in set B:</b> {html.escape(shown[1] or "(empty)")}</p>'
            f'<p>Five model answers (random order):</p><ol>{listing}</ol>'
            f'<fieldset><legend>Your judgement</legend>{buttons}</fieldset></div></div></section>')
        key.append({"case": case, "item_id": r["item_id"], "field": r["field"], "group": r["group"],
                    "quartile": s["quartile"], "probability": s["probability"], "half": s["half"],
                    "score": s["score"], "shown A is set": "B" if swap else "A", "class": r["class"],
                    "baselines": {name: float(values[position[id(r)]]) for name, values in base.items()}})
    OUT.mkdir(parents=True, exist_ok=True)
    KEY.parent.mkdir(parents=True, exist_ok=True)
    KEY.write_text(json.dumps({"score mode": tr["mode"], "quartile lower edges": cuts, "cases": key}, indent=1))
    (OUT / "anomaly-review.html").write_text(PAGE.replace("@@CARDS@@", "\n".join(cards)).replace("@@N@@", str(len(cards))))
    print(f"{len(cards)} fields ({tr['mode']}) -> {OUT / 'anomaly-review.html'}; key {KEY}")


def score(path):
    keyed = json.loads(KEY.read_text())
    answers = {r["case"]: r["answer"].strip() for r in csv.DictReader(open(path, encoding="utf-8"))}
    unknown = {v for v in answers.values() if v and v not in BUTTONS}
    if unknown:
        raise SystemExit(f"unknown answers: {sorted(unknown)}")
    rows = []
    for k in keyed["cases"]:
        answer = answers.get(k["case"], "")
        if k["shown A is set"] == "B" and answer in ("label error in set A", "label error in set B"):
            answer = "label error in set B" if answer.endswith("A") else "label error in set A"
        rows.append({**k, "answer": answer})
    missing = [r["case"] for r in rows if not r["answer"]]
    result = validation.evaluate(rows)
    result["unanswered"] = len(missing)
    t = table.read(TABLE.read_text())
    records = anomaly.triage(t)["records"]
    chosen = result["threshold"].get("threshold")
    result["threshold"]["coverage"] = validation.coverage(records, chosen)
    if chosen is not None:
        flagged = {(r["item_id"], r["field"]) for r in records if r["score"] >= chosen}
        kept = [i for i in t.items if i.key not in flagged]
        result["consequences"] = {
            "fields removed": len(t.items) - len(kept),
            "T1": scoring.pooled_flip(kept, t.models),
            "T2 significant reversals": sum(sum(p["significant reversal"] for p in scoring.reversals(
                [i for i in kept if i.group == g], t.models)) for g in t.groups),
            "rankings": {g: scoring.rank_stability([i for i in kept if i.group == g], t.models)["Kendall tau-b"]
                         for g in t.groups}}
    # Post hoc (not pre-registered): do the confirmed problems sit mostly where the two label sets differ anyway?
    by_key = {(r["item_id"], r["field"]): r for r in records}
    for r in rows:
        info = by_key[(r["item_id"], r["field"])]
        r["labels agree"], r["class_now"] = info["labels agree"], info["class"]
    decided = [r for r in rows if r["answer"] and r["answer"] != "unsure"]
    weights = [1 / r["probability"] for r in decided]
    positives = [int(r["answer"] in validation.CONFIRMED) for r in decided]
    result["posthoc"] = {
        "note": "post hoc, not pre-registered; unweighted shares of the reviewed sample",
        "by whether the two labels agree": validation.split_by(rows, lambda r: "labels agree" if r["labels agree"]
                                                               else "labels differ"),
        "by class": validation.split_by(rows, lambda r: r["class_now"]),
        "answers when labels agree": dict(sorted(__import__("collections").Counter(
            r["answer"] for r in rows if r["labels agree"] and r["answer"]).items())),
        "answers when labels differ": dict(sorted(__import__("collections").Counter(
            r["answer"] for r in rows if not r["labels agree"] and r["answer"]).items())),
        "AUROC of 'the two labels differ' alone": validation.weighted_auc(
            [0 if r["labels agree"] else 1 for r in decided], positives, weights)}
    agree_rows = [(r, p, w) for r, p, w in zip(decided, positives, weights) if r["labels agree"]]
    result["posthoc"]["AUROC of the score among fields whose labels agree"] = validation.weighted_auc(
        [r["score"] for r, _, _ in agree_rows], [p for _, p, _ in agree_rows], [w for _, _, w in agree_rows])
    if chosen is not None:
        flagged_differ = sum(1 for x in records if x["score"] >= chosen and not x["labels agree"])
        result["posthoc"]["fields whose labels differ and are flagged"] = [flagged_differ, sum(
            1 for x in records if not x["labels agree"])]
    out = PROJECT / "docs/results/lsens-anomaly-review.json"
    out.write_text(json.dumps(result, indent=1, default=float))
    (PROJECT / "docs/results/lsens-anomaly-review.md").write_text(markdown(result, keyed["score mode"]))
    print(f"written {out} ({result['reviewed']} reviewed, {len(missing)} unanswered)")


def markdown(r, mode):
    def pct(x):
        return "–" if x is None else f"{100 * x:.1f}"
    L = ["# Human review of anomaly candidates (A1, T4)\n",
         f"Reviewer: the author. Score mode: {mode}. Reviewed {r['reviewed']}, unsure {r['unsure']}, unanswered "
         f"{r['unanswered']}. 100 items per half give wide intervals.\n", "## Precision per score quartile\n",
         "| Quartile | Decided | Confirmed | Share % | Wilson 95% |", "|---|---|---|---|---|"]
    for q, e in r["quartiles"].items():
        w = e["wilson95"]
        L.append(f"| {q} | {e['decided']} | {e['confirmed']} | {pct(e['share'])} | "
                 f"{'–' if not w else f'[{pct(w[0])}, {pct(w[1])}]'} |")
    L.append(f"\n**T4: {'passed' if r['T4']['passed'] else 'not passed'}** ({r['T4']['rule']}).\n")
    th = r["threshold"]
    L.append("## Calibrated threshold\n")
    if th.get("threshold") is None:
        L.append(th.get("note", "no threshold"))
    else:
        tw = th.get("test wilson95")
        L.append(f"Threshold {th['threshold']:.3f} (calibration: {th['calibration confirmed']} of {th['calibration flagged']}, "
                 f"one-sided 95% lower bound {pct(th['calibration lower bound'])}%). Test half: precision "
                 f"{pct(th.get('test precision'))}% {'' if not tw else f'[{pct(tw[0])}, {pct(tw[1])}]'} on "
                 f"{th['test flagged']} flagged; coverage {pct(th['coverage'])}% of all fields.")
    L += ["\n## Discrimination (inverse-probability weighted)\n", "| Ranking | AUROC [95%] | AUPRC [95%] |", "|---|---|---|"]
    def cell(value, bounds):
        text = "–" if value is None else f"{value:.2f}"
        return text + ("" if not bounds else f" [{bounds[0]:.2f}, {bounds[1]:.2f}]")

    for name, d in r["discrimination"].items():
        L.append(f"| {name} | {cell(d['AUROC'], d['AUROC 95%'])} | {cell(d['AUPRC'], d['AUPRC 95%'])} |")
    ph = r.get("posthoc")
    if ph:
        L.append("\n## Post hoc: where the confirmed problems are (not pre-registered)\n")
        L.append(ph["note"] + ".\n")
        L += ["| Group | Decided | Confirmed | Share % | Wilson 95% |", "|---|---|---|---|---|"]
        for title in ("by whether the two labels agree", "by class"):
            for name, e in ph[title].items():
                L.append(f"| {name} | {e['decided']} | {e['confirmed']} | {pct(e['share'])} | "
                         f"[{pct(e['wilson95'][0])}, {pct(e['wilson95'][1])}] |")
        L.append(f"\nAnswers when the labels agree: {ph['answers when labels agree']}.")
        L.append(f"Answers when the labels differ: {ph['answers when labels differ']}.")
        L.append(f"AUROC of 'the two labels differ' alone: {ph[chr(65)+'UROC of '+chr(39)+'the two labels differ'+chr(39)+' alone']:.2f}.")
        L.append(f"AUROC of the score among fields whose labels agree: "
                 f"{ph['AUROC of the score among fields whose labels agree']:.2f}.")
        if "fields whose labels differ and are flagged" in ph:
            a, b = ph["fields whose labels differ and are flagged"]
            L.append(f"Of the {b} fields whose two labels differ, {a} are at or above the threshold.")
        L.append("When the two labels are identical, \"label error in set A\" and \"label error in set B\" mean the same "
                 "thing (the shared label is wrong); \"both wrong\" is the matching answer. Both count as confirmed "
                 "problems in T4, but no per-set error rate is reported.")
    if "consequences" in r:
        c = r["consequences"]
        L.append(f"\n## Consequences\n\nWithout the {c['fields removed']} flagged fields: T1 {pct(c['T1']['estimate'])} "
                 f"points [{pct(c['T1']['interval'][0])}, {pct(c['T1']['interval'][1])}]; T2 {c['T2 significant reversals']} "
                 f"significant reversals; Kendall tau-b per source "
                 + ", ".join(f"{k} {v:.2f}" for k, v in c["rankings"].items()) + ". Primary STYLES results unchanged.")
    return "\n".join(L) + "\n"


PAGE = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Anomaly review</title><style>body{font:15px/1.45 system-ui,sans-serif;max-width:1180px;margin:1.5rem auto;padding:0 1rem;color:#1f2933}
.card{border:1px solid #cbd2d9;border-radius:8px;padding:.7rem 1rem;margin:1rem 0}.row{display:flex;gap:1.2rem;flex-wrap:wrap}
img{max-height:720px;max-width:100%;border:1px solid #e4e7eb}fieldset{border:1px solid #cbd2d9;border-radius:6px}
label{display:block;padding:.15rem 0;cursor:pointer}.top{position:sticky;top:0;background:#f5f7fa;padding:.6rem 1rem;border-bottom:1px solid #cbd2d9;z-index:2}
button{font:inherit;padding:.3rem .8rem}</style>
<div class="top"><b>Anomaly review</b> - <span id="done">0</span> of @@N@@ answered. <button onclick="dl()">Download CSV</button>
<div>Judge from the image only. "Genuinely ambiguous" = the receipt supports both labels or neither clearly. Use "unsure" freely.</div></div>
@@CARDS@@
<script>
const N=@@N@@;
function state(){const r=[];for(let i=1;i<=N;i++){const c='F'+String(i).padStart(3,'0');const s=document.querySelector('input[name="'+c+'"]:checked');r.push([c,s?s.value:''])}return r}
function save(){const s=state();localStorage.setItem('anomaly-review',JSON.stringify(s));document.getElementById('done').textContent=s.filter(x=>x[1]).length}
document.querySelectorAll('input').forEach(e=>e.addEventListener('change',save));
try{(JSON.parse(localStorage.getItem('anomaly-review')||'[]')).forEach(([c,v])=>{if(v){const e=document.querySelector('input[name="'+c+'"][value="'+v+'"]');if(e)e.checked=true}});save()}catch(e){}
function q(v){return '"'+String(v).replace(/"/g,'""')+'"'}
function dl(){const s=state();const t='case,answer\\n'+s.map(x=>x[0]+','+q(x[1])).join('\\n')+'\\n';const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([t],{type:'text/csv'}));a.download='anomaly-review.csv';a.click()}
</script></html>"""


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "make":
        make()
    elif len(sys.argv) == 3 and sys.argv[1] == "score":
        score(sys.argv[2])
    else:
        raise SystemExit(__doc__)
