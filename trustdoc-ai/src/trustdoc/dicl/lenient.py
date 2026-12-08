"""Secondary score: ANLS for names and addresses, exact for dates and amounts (protocol-guided.md, rule 3)."""

from collections import defaultdict
from pathlib import Path

from trustdoc.dicl import analyze
from trustdoc.metrics import distance

THRESHOLD = 0.5
TEXT_FIELDS = ("company", "address")


def score(field, prediction, truth):
    """Both values already normalised with ``fields.canon``."""
    if prediction is None or truth is None or field not in TEXT_FIELDS:
        return float(prediction == truth)
    similarity = 1 - distance(prediction, truth) / max(len(prediction), len(truth), 1)
    return similarity if similarity >= THRESHOLD else 0.0


def rescore(raw_dir, documents):
    """Markdown table: exact and secondary score of every main-study model, without and with examples."""
    lines = ["# Main study: exact match and the secondary score\n",
             "Written by the second follow-up ([rules](../methodology/protocol-guided.md), rule 3). Exact match "
             "stays the primary score. The secondary score gives company and address partial credit (ANLS, 0 below "
             "0.5); dates and totals stay exact. Fields of all documents in each panel, in percent.\n",
             "| Model | Panel | Examples | Fields | Exact | Secondary | Company exact / secondary | "
             "Address exact / secondary |", "|---|---|---|---|---|---|---|---|"]
    for path in sorted(Path(raw_dir).glob("*.jsonl")):
        if path.stem == "diagnosis":
            continue
        fields, _ = analyze.score(documents, analyze.load_raw(path))
        cells = defaultdict(list)
        for record in fields.values():
            if record["panel"] in ("independent", "replication") and record["condition"] in ("none", "full"):
                cells[record["panel"], record["condition"]].append(record)
        for (panel, condition), records in sorted(cells.items()):
            def pair(chosen):
                if not chosen:
                    return "–"
                return (f"{100 * analyze.mean(r['correct'] for r in chosen):.1f} / "
                        f"{100 * analyze.mean(score(r['field'], r['prediction'], r['truth']) for r in chosen):.1f}")

            lines.append(
                f"| {path.stem} | {panel} | {'none' if condition == 'none' else 'two retrieved'} | {len(records)} | "
                + " | ".join(pair(records).split(" / ")) + " | "
                + " | ".join(pair([r for r in records if r["field"] == f]) for f in TEXT_FIELDS) + " |")
    lines.append("\nThe labels themselves have not been audited; see `runs/dicl/review/label-audit.csv`.\n")
    return "\n".join(lines)
