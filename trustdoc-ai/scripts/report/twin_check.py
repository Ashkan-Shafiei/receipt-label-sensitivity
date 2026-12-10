"""Human check of the twin matches (CPU only, no model).

``make``  draws a fixed random sample of the twins the models were scored on, plus the twins with the lowest image
          correlation, and writes a self-contained HTML sheet: each case shows the ReceiptBench image next to the
          source image, and a person answers "same receipt", "different receipt" or "unsure". The sheet downloads a CSV.
``score`` reads that CSV and prints the share judged "same" with a Wilson 95% interval, ready for the paper.

The rule is in docs/methodology/protocol-styles.md, Amendment 3. No AI judgement is written into the CSV.

Run with the project interpreter:
    PYTHONPATH=src .venv/bin/python scripts/report/twin_check.py make
    PYTHONPATH=src .venv/bin/python scripts/report/twin_check.py score docs/report/twin-check/twin-check.csv
"""
from __future__ import annotations

import base64
import csv
import hashlib
import io
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
OUT = PROJECT / "docs/report/twin-check"
SEED = 20261210
RANDOM_SAMPLE = {"wildreceipt": 60, "coru": 30, "sroie": 10}  # in proportion to 600 / 300 / 105 selected twins
BORDERLINE = 15  # the twins with the lowest correlation, all of them shown (these are the least certain matches)
HEIGHT = 520


def load_twins() -> list[dict]:
    return [json.loads(line) for line in (PROJECT / "runs/styles/data/twins.jsonl").read_text().splitlines()]


def pick(twins: list[dict]) -> list[dict]:
    rng = random.Random(SEED)
    chosen: list[dict] = []
    for source, n in RANDOM_SAMPLE.items():
        pool = sorted((t for t in twins if t["source"] == source), key=lambda t: t["rb_id"])
        chosen += [dict(t, stratum="random") for t in rng.sample(pool, n)]
    taken = {t["rb_id"] for t in chosen}
    rest = sorted((t for t in twins if t["rb_id"] not in taken), key=lambda t: (t["correlation"], t["rb_id"]))
    chosen += [dict(t, stratum="borderline") for t in rest[:BORDERLINE]]
    rng.shuffle(chosen)  # the person must not see the stratum or the source in an order that reveals it
    return chosen


def jpeg_b64(image) -> str:
    image = image.convert("RGB")
    scale = HEIGHT / image.height
    image = image.resize((max(1, int(image.width * scale)), HEIGHT))
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=80)
    return base64.b64encode(buffer.getvalue()).decode()


def source_images(twins: list[dict]):
    from trustdoc.styles.twins import Sources

    sources = Sources(PROJECT)
    index: dict[str, tuple[str, int]] = {}
    for dataset, size in (("wildreceipt", len(sources.wild)), ("coru", len(sources.coru)), ("sroie", len(sources.sroie))):
        wanted = {t["source_id"] for t in twins if t["source"] == dataset}
        for i in range(size):
            identifier = sources.labels(dataset, i)[0]
            if identifier in wanted:
                index[identifier] = (dataset, i)
    return sources, index


def make() -> None:
    from PIL import Image

    twins = pick(load_twins())
    sources, index = source_images(twins)
    OUT.mkdir(parents=True, exist_ok=True)
    cards, key = [], []
    for number, twin in enumerate(twins, 1):
        case = f"C{number:03d}"
        left = Image.open(twin["image"])
        dataset, i = index[twin["source_id"]]
        right = sources.image(dataset, i)
        cards.append(
            f'<section class="card" id="{case}"><h3>{case}</h3><div class="pair">'
            f'<figure><img src="data:image/jpeg;base64,{jpeg_b64(left)}"><figcaption>Image A</figcaption></figure>'
            f'<figure><img src="data:image/jpeg;base64,{jpeg_b64(right)}"><figcaption>Image B</figcaption></figure></div>'
            f'<div class="ask">Are A and B the same receipt (same print, same transaction)? '
            f'<label><input type="radio" name="{case}" value="same"> same</label> '
            f'<label><input type="radio" name="{case}" value="different"> different</label> '
            f'<label><input type="radio" name="{case}" value="unsure"> unsure</label></div></section>')
        key.append({"case": case, "rb_id": twin["rb_id"], "source_id": twin["source_id"], "source": twin["source"],
                    "stratum": twin["stratum"], "correlation": twin["correlation"], "hash_distance": twin["hash_distance"]})
    (OUT / "twin-check-key.csv").write_text(_csv(key, list(key[0])))
    page = HTML.replace("@@CARDS@@", "\n".join(cards)).replace("@@N@@", str(len(cards)))
    (OUT / "twin-check.html").write_text(page)
    digest = hashlib.sha256(json.dumps([k["rb_id"] for k in key]).encode()).hexdigest()[:12]
    print(f"{len(cards)} cases -> {OUT/'twin-check.html'} (case order digest {digest})")
    print("Open the HTML in a browser, answer every case, press 'Download CSV', and save it as", OUT / "twin-check.csv")


def _csv(rows: list[dict], fields: list[str]) -> str:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def score(path: str) -> None:
    key = {r["case"]: r for r in csv.DictReader((OUT / "twin-check-key.csv").open())}
    answers = {r["case"]: r["verdict"].strip().lower() for r in csv.DictReader(open(path))}
    missing = sorted(set(key) - {c for c, v in answers.items() if v in ("same", "different", "unsure")})
    if missing:
        raise SystemExit(f"{len(missing)} cases have no answer yet, for example {missing[:5]}")
    for stratum in ("random", "borderline", "all"):
        cases = [c for c in key if stratum == "all" or key[c]["stratum"] == stratum]
        count = Counter(answers[c] for c in cases)
        decided = count["same"] + count["different"]
        low, high = wilson(count["same"], decided) if decided else (float("nan"),) * 2
        print(f"{stratum:10s} n={len(cases):3d} same={count['same']} different={count['different']} unsure={count['unsure']} "
              f"same share of decided = {100*count['same']/max(decided,1):.1f}% [95% Wilson {100*low:.1f}, {100*high:.1f}]")


HTML = """<!doctype html><html lang="en"><meta charset="utf-8"><title>Twin check</title>
<style>body{font:15px/1.4 system-ui,sans-serif;max-width:1180px;margin:1.5rem auto;padding:0 1rem;color:#1f2933}
.card{border:1px solid #cbd2d9;border-radius:8px;padding:.7rem 1rem;margin:1rem 0;background:#fff}
.pair{display:flex;gap:1rem;justify-content:center;flex-wrap:wrap}figure{margin:0;text-align:center}
img{max-height:520px;max-width:100%;border:1px solid #e4e7eb}.ask{margin-top:.5rem}
label{margin-right:1rem;cursor:pointer}.top{position:sticky;top:0;background:#f5f7fa;padding:.6rem 1rem;border-bottom:1px solid #cbd2d9;z-index:2}
button{font:inherit;padding:.3rem .8rem}</style>
<div class="top"><b>Twin check</b> - <span id="done">0</span> of @@N@@ answered.
<button onclick="dl()">Download CSV</button>
<span style="margin-left:1rem">Same receipt = same print and same transaction, even if one photo is darker, cropped or smaller. Judge only the two images.</span></div>
@@CARDS@@
<script>
const N=@@N@@;
function state(){const r=[];for(let i=1;i<=N;i++){const c='C'+String(i).padStart(3,'0');const s=document.querySelector('input[name='+c+']:checked');r.push([c,s?s.value:''])}return r}
function save(){const s=state();localStorage.setItem('twin-check',JSON.stringify(s));document.getElementById('done').textContent=s.filter(x=>x[1]).length}
document.querySelectorAll('input').forEach(e=>e.addEventListener('change',save));
try{(JSON.parse(localStorage.getItem('twin-check')||'[]')).forEach(([c,v])=>{if(v){const e=document.querySelector('input[name='+c+'][value='+v+']');if(e)e.checked=true}});save()}catch(e){}
function dl(){const s=state();const t='case,verdict\\n'+s.map(x=>x.join(',')).join('\\n')+'\\n';const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([t],{type:'text/csv'}));a.download='twin-check.csv';a.click()}
</script></html>"""


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "make":
        make()
    elif len(sys.argv) == 3 and sys.argv[1] == "score":
        score(sys.argv[2])
    else:
        raise SystemExit(__doc__)
