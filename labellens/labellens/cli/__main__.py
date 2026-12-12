"""LabelLens command line.

    python -m labellens.cli audit answers.csv [--out report.json] [--queue queue.csv] [--k 4] [--consensus]

Prints the headline numbers; writes the full summary (JSON) and the anomaly review queue (CSV) when asked.
"""

import argparse
import csv
import json
import sys

from labellens.core import anomaly, report, table


def main(argv=None):
    parser = argparse.ArgumentParser(prog="labellens", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    audit = sub.add_parser("audit", help="score answers against two label sets and triage anomalies")
    audit.add_argument("csv")
    audit.add_argument("--out", help="write the full summary as JSON")
    audit.add_argument("--queue", help="write the anomaly review queue as CSV")
    audit.add_argument("--k", type=int, help="models that must agree for a consensus (default 80%% of the models)")
    audit.add_argument("--consensus", action="store_true", help="score only fields whose two labels agree")
    audit.add_argument("--draws", type=int, default=2000, help="bootstrap draws (default 2000)")
    args = parser.parse_args(argv)
    try:
        t = table.read(open(args.csv, encoding="utf-8-sig").read())
    except (OSError, UnicodeDecodeError, table.TableError) as error:
        print(f"error: {error if not isinstance(error, UnicodeDecodeError) else 'the file is not UTF-8 text'}",
              file=sys.stderr)
        return 2
    for warning in t.warnings:
        print(f"note: {warning}")
    s = report.summary(t, consensus_only=args.consensus, draws=args.draws)
    if s.get("empty"):
        print(s["reason"])
        return 1
    tr = anomaly.triage(t, k_min=args.k or report.default_k(t.models))
    f = s["flip"]
    print(f"{s['items']} items, {s['fields']} fields, {len(s['models'])} models; "
          f"{s['contested fields']} fields have two different labels")
    print(f"answers that flip with the label set: {100 * f['estimate']:.1f}% "
          f"[{100 * f['interval'][0]:.1f}, {100 * f['interval'][1]:.1f}] (95%)")
    for line in report.takeaways(s).values():
        print("- " + line)
    print(f"{'model':<22}{'strict':>9}{'lenient':>9}{'under A':>9}{'under B':>9}")
    for m, v in s["scores"].items():
        print(f"{m:<22}{100 * v['strict']['estimate']:>9.1f}{100 * v['lenient']['estimate']:>9.1f}"
              f"{100 * v['A']['estimate']:>9.1f}{100 * v['B']['estimate']:>9.1f}")
    print("anomaly classes (candidates, not verified errors; " + tr["mode"] + "): "
          + ", ".join(f"{k} {v}" for k, v in tr["counts"]["all"].items()))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as stream:
            json.dump({"summary": s, "classes": tr["counts"], "disagreements": report.disagreements(t)}, stream,
                      indent=1, default=float)
    if args.queue:
        fields = ["item_id", "field", "group", "score", "class", "consensus size", "S2", "S3", "S5", "reason"]
        with open(args.queue, "w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(tr["queue"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
