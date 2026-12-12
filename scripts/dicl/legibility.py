#!/usr/bin/env python3
"""Run the legibility follow-up inside one GPU job. Resumable; exit 5 if the time budget ends."""

import argparse
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from trustdoc.dicl import config, data, legibility


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--budget", type=float)
    parser.add_argument("--limit", type=int, help="first N documents of each source (checks only)")
    args = parser.parse_args()
    deadline = time.monotonic() + args.budget if args.budget else None
    rows = data.load(args.project)
    out = data.run_root(args.project) / ("legibility-check" if args.limit else "legibility")
    out.mkdir(parents=True, exist_ok=True)
    tasks = legibility.plan(args.project, rows, out, limit=args.limit)
    if not legibility.generate(config(), tasks, out, deadline):
        raise SystemExit(5)
    legibility.report(args.project, config(), rows, out,
                      out / "report" if args.limit else args.project / "docs", commit=not args.limit)


if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    main()
