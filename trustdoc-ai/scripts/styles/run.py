#!/usr/bin/env python3
"""STYLES in one GPU job: for each model a smoke test, then twins (primary), then the variant sets; then the report.

A model that fails its smoke test is recorded and skipped. Exit 5 if time ran out (resubmit to resume).
"""

import argparse
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from trustdoc.dicl.evaluate import done
from trustdoc.pipeline import now
from trustdoc.storage import write_json
from trustdoc.styles import config, data, runner, score


def tasks_for(rows, twins):
    tasks = [{"id": f"{t['rb_id']}|standard", "image": t["image"], "schema": t["shared"], "card": None} for t in twins]
    # The variant sets are not run (protocol amendment 1: GPU budget goes to the twins).
    return tasks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--budget", type=float)
    args = parser.parse_args()
    settings = config()
    root = data.run_root(args.project)
    deadline = time.monotonic() + args.budget - settings["report_reserve_seconds"] if args.budget else None
    rows = data.load(args.project)
    twins = [json.loads(l) for l in (root / "data/twins.jsonl").read_text().splitlines()]
    tasks = tasks_for(rows, twins)
    write_json(root / "status.json", {"job_id": os.environ.get("SLURM_JOB_ID"), "started": now(), "state": "running"})
    code = 0
    try:
        for spec in settings["models"]:
            failed = root / "failed" / f"{spec['name']}.json"
            retried = False
            if failed.is_file():
                info = json.loads(failed.read_text())
                # A missing package is a technical failure, retried once with unchanged settings (amendment 2).
                if info.get("retried") or not info["error"].startswith(("ImportError", "ModuleNotFoundError")):
                    print(f"{spec['name']}: failed before; skipped")
                    continue
                failed.rename(failed.with_name(f"{spec['name']}.first-attempt.json"))
                retried = True
            if not [t for t in tasks if f"{t['id']}" not in done(root / "raw" / f"{spec['name']}.jsonl")]:
                print(f"{spec['name']}: all answers cached")
                continue
            try:
                model = runner.Model(spec, settings["max_new_tokens"])
                runner.run(model, tasks[:settings["smoke_documents"]], root / "smoke" / f"{spec['name']}.jsonl",
                           settings["max_pixels"])
            except Exception as error:  # noqa: BLE001 - recorded; the protocol skips a model that cannot answer
                write_json(failed, {"error": repr(error), "at": now(), "retried": retried})
                print(f"{spec['name']}: smoke test failed: {error!r}", flush=True)
                continue
            finished = runner.run(model, tasks, root / "raw" / f"{spec['name']}.jsonl", settings["max_pixels"],
                                  deadline=deadline)
            del model
            import torch

            torch.cuda.empty_cache()
            if not finished:
                code = 5
                break
    finally:
        try:
            result = score.analyse(twins, rows, root, settings)
            (root / "report.json").write_text(json.dumps(result, indent=1, default=str))
            summary = json.loads((root / "data/summary.json").read_text())
            summary["twins"] = json.loads((root / "data/twins-summary.json").read_text())
            (Path(args.project) / "docs/results/styles-study.md").write_text(score.markdown(result, summary))
            print(f"verdict: {result['verdict']}")
        except Exception:  # noqa: BLE001 - the job's exit code must survive a report failure
            import traceback

            traceback.print_exc()
        write_json(root / "status.json", {"job_id": os.environ.get("SLURM_JOB_ID"), "finished": now(),
                                          "state": {0: "passed", 5: "incomplete"}.get(code, "failed"), "exit": code})
    raise SystemExit(code)


if __name__ == "__main__":
    main()
