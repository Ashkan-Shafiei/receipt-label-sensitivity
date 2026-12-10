"""Exports: JSON of the summary and disagreements, a one-page PDF, the review queue as CSV."""

import csv
import io
import json
import tempfile
from pathlib import Path


EXPORTS = Path(tempfile.gettempdir()) / "labellens-exports"
KEEP_SECONDS = 3600


def _prune():
    """Exports are one-off downloads: files older than an hour are removed so a long-running server does not fill
    its disk."""
    import time

    now = time.time()
    for path in EXPORTS.glob("labellens-*"):
        try:
            if now - path.stat().st_mtime > KEEP_SECONDS:
                path.unlink()
        except OSError:
            continue


def _file(suffix, data, mode="w"):
    EXPORTS.mkdir(parents=True, exist_ok=True)
    _prune()
    handle = tempfile.NamedTemporaryFile("wb" if "b" in mode else "w", suffix=suffix, delete=False, dir=EXPORTS,
                                         prefix="labellens-", **({} if "b" in mode else {"encoding": "utf-8"}))
    handle.write(data)
    handle.close()
    return handle.name


def cell(value):
    """A CSV cell that a spreadsheet will not run as a formula (OWASP CSV injection guidance)."""
    text = "" if value is None else str(value)
    return "'" + text if text[:1] in ("=", "+", "-", "@", "\t", "\r") and not _number(text) else text


def _number(text):
    try:
        float(text)
        return True
    except ValueError:
        return False


def json_file(summary, disagreements):
    payload = {"summary": {k: v for k, v in summary.items() if k != "warnings"}, "warnings": summary.get("warnings"),
               "disagreements": disagreements,
               "note": "Exact match after normalisation. A label-set difference is not a verdict on which set is right."}
    return _file(".json", json.dumps(payload, indent=1, default=float))


def queue_csv(records):
    buffer = io.StringIO()
    fields = ["item_id", "field", "group", "score", "class", "consensus size", "consensus value", "S2", "S3",
              "S5", "label_A", "label_B", "reason"]
    writer = csv.DictWriter(buffer, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    writer.writerows({k: cell(r.get(k)) for k in fields} for r in records)
    return _file(".csv", buffer.getvalue())


def pdf_file(summary, disagreements, takeaways):
    """One A4 page: headline numbers, the interval per model, and the first disagreements."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    path = Path(_file(".pdf", b"", "wb"))
    fig = plt.figure(figsize=(8.27, 11.69))
    y = 0.96

    def line(text, size=10, weight="normal", colour="#191919", step=0.022):
        nonlocal y
        fig.text(0.06, y, text, fontsize=size, weight=weight, color=colour, family="DejaVu Sans")
        y -= step

    line("LabelLens audit", 16, "bold", step=0.03)
    line(f"{summary['items']} items · {summary['fields']} fields · {len(summary['models'])} models · "
         f"{summary['contested fields']} fields whose two labels differ"
         + (" · consensus subset only" if summary["consensus only"] else ""), 10, colour="#5c6166", step=0.03)
    f = summary["flip"]
    line(f"Answers that flip between right and wrong with the label set: {100 * f['estimate']:.1f}% "
         f"[{100 * f['interval'][0]:.1f}, {100 * f['interval'][1]:.1f}] (95%)", 11, step=0.03)
    line(takeaways.get("forest", ""), 10)
    line(takeaways.get("slope", ""), 10, step=0.035)
    line("Model              strict [95%]            lenient [95%]           under A   under B", 9, "bold", step=0.018)
    for m, v in summary["scores"].items():
        s, l = v["strict"], v["lenient"]
        line(f"{m[:18]:<18} {100 * s['estimate']:5.1f} [{100 * s['interval'][0]:.1f}, {100 * s['interval'][1]:.1f}]"
             f"     {100 * l['estimate']:5.1f} [{100 * l['interval'][0]:.1f}, {100 * l['interval'][1]:.1f}]"
             f"     {100 * v['A']['estimate']:5.1f}    {100 * v['B']['estimate']:5.1f}", 9, step=0.018)
    y -= 0.015
    line("Disagreements (first 25): item · field · label A | label B · models matching A/B/neither", 9, "bold",
         step=0.018)
    for r in disagreements[:25]:
        line(f"{r['item'][:22]} · {r['field']} · {r['label A'][:28]} | {r['label B'][:28]} · "
             f"{r['models matching A']}/{r['models matching B']}/{r['models matching neither']}", 8, step=0.016)
    y = 0.04
    line("Measures label sensitivity; it does not decide which label set is correct.", 8, colour="#5c6166")
    with PdfPages(path) as pdf:
        pdf.savefig(fig)
    plt.close(fig)
    return str(path)
