#!/usr/bin/env python3
"""Run the second follow-up inside one GPU job. Resumable; exit 5 if the time budget ends."""

import argparse
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from trustdoc.dicl import config, data, guided


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--budget", type=float)
    parser.add_argument("--limit", type=int, help="first N documents of each source and role (checks only)")
    args = parser.parse_args()
    deadline = time.monotonic() + args.budget if args.budget else None
    rows = data.load(args.project)
    out = data.run_root(args.project) / ("guided-check" if args.limit else "guided")
    out.mkdir(parents=True, exist_ok=True)
    finished = guided.generate(config(), guided.plan(rows, args.limit), out / "raw.jsonl", deadline)
    # A cut-short run still reports what it has; rerunning resumes.
    guided.report(args.project, config(), rows, out, out / "report" if args.limit else args.project / "docs",
                  commit=not args.limit)
    if not finished:
        raise SystemExit(5)


if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    main()
