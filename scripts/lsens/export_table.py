#!/usr/bin/env python3
"""Export the STYLES twin answers as a LabelLens table (runs/lsens/tables/twins.csv; never committed: it holds
dataset labels). Adds teacher-forced log-probabilities when the td-l-tf job has written them.

Set A = the source dataset's label, set B = ReceiptBench's label (alternatives as in trustdoc.styles.score).
"""

import argparse
import json
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(PROJECT / "labellens"))
from labellens.core.table import Item, write  # noqa: E402
from trustdoc.dicl.analyze import load_raw  # noqa: E402
from trustdoc.styles import config as styles_config  # noqa: E402
from trustdoc.styles.score import value_of  # noqa: E402


def logprobs(project, model, documents):
    """{(rb_id, field, value): mean log-probability} from the teacher-forced job, only if its argmax check passed
    and it scored every document (a partial file would mix scored and unscored fields, so it is not used)."""
    root = Path(project) / "runs/lsens/tf"
    check = root / f"{model}.check.json"
    if not check.is_file() or not json.loads(check.read_text()).get("passed"):
        return {}
    rows = [json.loads(line) for line in (root / f"{model}.jsonl").read_text().splitlines() if line.strip()]
    scored = {row["id"] for row in rows}
    if not documents <= scored:
        print(f"{model}: teacher-forced scores cover {len(scored & documents)} of {len(documents)} documents; "
              "not used (resubmit td-l-tf to finish)")
        return {}
    out = {}
    for row in rows:
        for field, candidates in row["fields"].items():
            for c in candidates:
                out[(row["id"], field, c["value"])] = c["logprob"]
    return out


def build(project):
    twins = [json.loads(line) for line in (Path(project) / "runs/styles/data/twins.jsonl").read_text().splitlines()]
    models = [m["name"] for m in styles_config()["models"]]
    raws = {m: load_raw(Path(project) / "runs/styles/raw" / f"{m}.jsonl") for m in models}
    lps = {m: logprobs(project, m, {t["rb_id"] for t in twins}) for m in models}
    items = []
    for t in twins:
        answers = {}
        for m in models:
            output = raws[m].get(f"{t['rb_id']}|standard")
            answers[m] = value_of(output, t["shared"])[1] if output else {f: None for f in t["shared"]}
        for f in t["shared"]:
            a, b = t["source_fields"][f], t["rb_fields"][f]
            item = Item(t["rb_id"], f, t["source"], a, b, [],
                        [] if f == "date" else list(t["rb_alternatives"].get(f, [])))
            for m in models:
                value = answers[m][f]
                item.answers[m] = value
                if lps[m]:
                    item.answer_lp[m] = lps[m].get((t["rb_id"], f, value)) if value is not None else None
                    item.label_a_lp[m] = lps[m].get((t["rb_id"], f, a))
                    item.label_b_lp[m] = lps[m].get((t["rb_id"], f, b))
            items.append(item)
    return items, models, {m: bool(lps[m]) for m in models}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=PROJECT / "runs/lsens/tables/twins.csv")
    args = parser.parse_args()
    items, models, with_lp = build(PROJECT)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as stream:
        write(items, models, stream)
    print(f"{len(items)} fields, {len(models)} models, log-probabilities: {with_lp} -> {args.out}")


if __name__ == "__main__":
    main()
