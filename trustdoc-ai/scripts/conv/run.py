#!/usr/bin/env python3
"""The conventions study inside one Slurm job: prepare, gate, train, evaluate, report, or all of them.

Exit codes: 0 finished, 4 correctness failure (never retried), 5 time budget reached (submit again to resume),
1 technical failure. ``all`` always writes the report from whatever finished.
"""

import argparse
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from trustdoc.conv import SOURCE, build, config, infer, score
from trustdoc.dicl.analyze import load_raw
from trustdoc.pipeline import now
from trustdoc.storage import write_json


class Study:
    def __init__(self, project, smoke, budget):
        self.project, self.smoke = Path(project), smoke
        self.config = config()
        self.root = build.run_root(project)
        self.began = time.monotonic()
        self.deadline = self.began + budget - self.config["report_reserve_seconds"] if budget else None

    def rows(self):
        return build.load(self.project)

    def generate(self, tasks, name, adapter=None, settings=None):
        if not infer.run(settings or self.config, tasks, self.root / "raw" / f"{name}.jsonl", adapter=adapter,
                         deadline=self.deadline):
            raise SystemExit(5)

    def prepare(self):
        if build.manifest_path(self.project).is_file():
            print("manifest exists; not rebuilt")
            return
        _, summary = build.prepare(self.project, self.config["counts"], limit=self.smoke and 6)
        print(json.dumps(summary, indent=1))

    def gate(self):
        path = self.root / "gate.json"
        if path.is_file():
            return json.loads(path.read_text())
        rows = self.rows()
        self.generate(infer.plan(rows, "gate", limit=self.smoke), "gate")
        decision = score.gate(score.records(rows, load_raw(self.root / "raw/gate.jsonl")),
                              self.config["gate_headroom"])
        decision["train"] = decision["train"] or bool(self.smoke)
        write_json(path, decision)
        print(f"gate: {decision}")
        return decision

    def train(self):
        if not self.gate()["train"]:
            print("gate: the frozen model already follows the rules; no training")
            return
        from trustdoc.conv.train import train

        rows = self.rows()
        for name in self.config["arms"]:
            out = self.root / "train" / name
            if not train(self.config, rows, name, out, limit=self.smoke and 4, deadline=self.deadline):
                raise SystemExit(5)

    def evaluate(self):
        rows = self.rows()
        for name in self.config["evaluation_order"]:
            if name == "reference":
                # Reference only: a failure here must not cost the study its report.
                settings = {**self.config, **self.config["reference"]}
                try:
                    self.generate(infer.plan(rows, "reference", limit=self.smoke), name, settings=settings)
                except SystemExit:
                    raise
                except Exception as error:  # noqa: BLE001 - recorded and reported
                    write_json(self.root / "reference-failed.json", {"error": repr(error), "at": now()})
                    print(f"reference model failed: {error!r}")
                continue
            adapter = None
            if name != "frozen":
                done = self.root / "train" / name / "done.json"
                if not done.is_file():
                    print(f"{name}: not trained, not evaluated")
                    continue
                adapter = done.parent / "adapter"
            self.generate(infer.plan(rows, name, limit=self.smoke), name, adapter=adapter)

    def report(self):
        destination = self.root / "report" if self.smoke else self.project / "docs/results"
        score.report(self.project, self.rows(), self.root, self.config, destination)

    def all(self):
        try:
            for stage in (self.prepare, self.gate, self.train, self.evaluate):
                stage()
        finally:
            if build.manifest_path(self.project).is_file():
                self.report()


STAGES = {"prepare": Study.prepare, "gate": Study.gate, "train": Study.train, "evaluate": Study.evaluate,
          "report": Study.report, "all": Study.all}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--budget", type=float, help="stop cleanly after this many seconds")
    parser.add_argument("--smoke", type=int, help="tiny run with this many documents per set")
    args = parser.parse_args()
    if args.smoke:
        os.environ["TD_CONV_RUN"] = "conv-smoke"
    study = Study(args.project, args.smoke, args.budget)
    status = study.root / "status" / f"{args.stage}.json"
    commit_file = SOURCE.parent / "commit.txt"
    base = {"stage": args.stage, "job_id": os.environ.get("SLURM_JOB_ID"), "started": now(),
            "commit": commit_file.read_text().strip() if commit_file.is_file() else None}
    write_json(status, {**base, "state": "running"})
    code = 1
    try:
        STAGES[args.stage](study)
        code = 0
    except SystemExit as stop:
        code = stop.code if isinstance(stop.code, int) else 1
        raise
    finally:
        states = {0: "passed", 4: "failed_correctness", 5: "incomplete"}
        write_json(status, {**base, "state": states.get(code, "failed_technical"), "exit": code, "finished": now()})


if __name__ == "__main__":
    main()
