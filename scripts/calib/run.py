#!/usr/bin/env python3
"""The calibration study in one Slurm job: prepare, then per model calibrate and test, then the report.

Exit codes: 0 finished, 4 correctness failure, 5 time budget reached (submit again to resume), 1 technical failure.
The report is always written from whatever finished.
"""

import argparse
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from trustdoc.calib import config, data, method, study
from trustdoc.dicl.analyze import load_raw
from trustdoc.pipeline import correctness, now
from trustdoc.storage import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--budget", type=float)
    parser.add_argument("--limit", type=int, help="tiny run: this many calibration and test documents")
    args = parser.parse_args()
    if args.limit:
        os.environ["TD_CALIB_RUN"] = "calib-smoke"
    settings = config()
    root = data.run_root(args.project)
    deadline = time.monotonic() + args.budget - settings["report_reserve_seconds"] if args.budget else None
    status = root / "status.json"
    write_json(status, {"job_id": os.environ.get("SLURM_JOB_ID"), "started": now(), "state": "running"})
    code = 1
    try:
        if not data.manifest_path(args.project).is_file():
            _, summary = data.prepare(args.project, args.limit or settings["calibration_documents"],
                                      args.limit or settings["test_documents"])
            print(json.dumps(summary))
        rows = data.load(args.project)
        for name in settings["models"]:
            model = {**settings, **settings["reference"]} if name == "reference" else settings
            adapter = None
            if name not in ("frozen", "reference"):
                adapter = Path(args.project) / settings["adapters_from"] / name / "adapter"
                correctness(adapter.is_dir(), f"{name}: adapter missing")
            out = root / "raw" / f"{name}.jsonl"
            try:
                if not study.generate(model, study.first_phase(rows), out, adapter=adapter, deadline=deadline):
                    raise SystemExit(5)
                card_path = root / "cards" / f"{name}.json"
                if not card_path.is_file():
                    choice = method.choose(method.field_scores(method.records(rows, load_raw(out))))
                    write_json(card_path, choice)
                    print(f"{name}: chosen lines {choice}", flush=True)
                choice = json.loads(card_path.read_text())
                if not study.generate(model, study.second_phase(rows, choice), out, adapter=adapter,
                                      deadline=deadline):
                    raise SystemExit(5)
            except SystemExit:
                raise
            except Exception as error:  # noqa: BLE001 - only the reference may fail without stopping the study
                if name != "reference":
                    raise
                write_json(root / "reference-failed.json", {"error": repr(error), "at": now()})
                print(f"reference model failed: {error!r}")
        code = 0
    except SystemExit as stop:
        code = stop.code if isinstance(stop.code, int) else 1
        raise
    finally:
        if data.manifest_path(args.project).is_file():
            destination = root / "report" if args.limit else Path(args.project) / "docs/results"
            study.report(data.load(args.project), root, settings, destination)
        states = {0: "passed", 4: "failed_correctness", 5: "incomplete"}
        write_json(status, {"job_id": os.environ.get("SLURM_JOB_ID"), "finished": now(),
                            "state": states.get(code, "failed_technical"), "exit": code})


if __name__ == "__main__":
    main()
