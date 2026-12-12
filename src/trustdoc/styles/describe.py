"""Findings that need no model: ReceiptBench overlap with public datasets and agreement of two human label sets."""

from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path

from trustdoc.dicl.fields import canon, compact
from trustdoc.vex.signals import calendar


def kind(field, source_label, rb_label, source):
    """Sort a disagreement automatically; no judgement of which label is right."""
    if field == "date":
        if calendar(source_label) & calendar(rb_label):
            return "same date, written differently"
        return "different date"
    if field == "company":
        a, b = compact(source_label), compact(rb_label)
        return "one name contains the other" if a and b and (a in b or b in a) else "different name"
    try:
        x, y = Decimal(canon("total", source_label, source)), Decimal(canon("total", rb_label, "receiptbench"))
    except (InvalidOperation, TypeError):
        return "amount not comparable"
    return "amounts within 1%" if y and abs(x - y) <= abs(y) / 100 else "different amount"


def describe(found_dir):
    found = [json.loads(line) for line in (Path(found_dir) / "twins.jsonl").read_text().splitlines()]
    summary = json.loads((Path(found_dir) / "twins-summary.json").read_text())
    table, kinds = defaultdict(Counter), defaultdict(Counter)
    for twin in found:
        for field in twin["shared"]:
            a, b = twin["source_fields"][field], twin["rb_fields"][field]
            agree = canon(field, a, twin["source"]) == canon(field, b, "receiptbench")
            table[(twin["source"], field)]["agree" if agree else "differ"] += 1
            if not agree:
                kinds[(twin["source"], field)][kind(field, a, b, twin["source"])] += 1
    counts = summary["counts"]
    lines = ["# ReceiptBench overlap and two human label sets of the same receipts\n",
             "No model is involved. Rule: difference hash within 6 bits and 48×64 grey-thumbnail correlation ≥ 0.95 "
             "([protocol-styles.md](../methodology/protocol-styles.md), amendment 1). ReceiptBench is "
             "`T0rl/ReceiptBench` revision `2e20fb6c`; only shop and restaurant receipts were checked.\n",
             "## Overlap\n", f"Of {counts['receipts']} ReceiptBench shop and restaurant receipts, "
             f"{counts.get('twin of wildreceipt', 0)} are images of WildReceipt, {counts.get('twin of coru', 0)} of "
             f"CORU and {counts.get('twin of sroie', 0)} of SROIE; {counts.get('no twin', 0)} matched none of them, "
             f"{counts.get('unreadable image', 0)} could not be read. The matched receipts come from "
             f"{summary.get('distinct source images among all twins', '?')} distinct source images, so ReceiptBench "
             "also repeats some images.\n",
             "## Agreement of the two human label sets\n",
             "| Source | Field | Twins | Agree % | Kinds of disagreement |", "|---|---|---|---|---|"]
    for (source, field), c in sorted(table.items()):
        total = c["agree"] + c["differ"]
        detail = ", ".join(f"{k} {n}" for k, n in kinds[(source, field)].most_common())
        lines.append(f"| {source} | {field} | {total} | {100 * c['agree'] / total:.1f} | {detail or '–'} |")
    lines += ["\nAgreement uses the earlier normalisation (case, spacing and punctuation ignored; amounts as numbers; "
              "dates by their printed number groups). Disagreements include labelling choices and annotation mistakes "
              "in either set; the kinds are assigned by rule, not judged.\n"]
    return "\n".join(lines)
