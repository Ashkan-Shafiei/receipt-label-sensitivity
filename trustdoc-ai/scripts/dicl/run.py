#!/usr/bin/env python3
"""One stage of the study inside a Slurm job: prepare, diagnose, train, evaluate or report.

Exit codes: 0 finished, 4 correctness failure (never retried), 5 time budget reached
(submit again to resume), 1 technical failure.
"""

import argparse
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from trustdoc.dicl import SOURCE, analyze, config, data, evaluate
from trustdoc.pipeline import correctness, now
from trustdoc.storage import atomic_bytes, read_json, write_json

WITH_GATE = ("E6-s1", "pilot", "E10-s1", "E6-s2", "E10-s2", "E4-s1", "E5-s1", "E7-s1", "E8-s1", "E9-s1",
             "E6C-s1", "E6-s3", "E10-s3")
WITHOUT_GATE = ("E6-s1", "E4-s1", "E5-s1", "E6-s2", "E6-s3")
EVALUATION_ORDER = ("frozen", "E6-s1", "E10-s1", "E6-s2", "E10-s2", "E6-s3", "E10-s3", "E4-s1", "E5-s1",
                    "E7-s1", "E8-s1", "E9-s1", "E6C-s1")
REPLICATED = ("frozen", "E4-s1", "E5-s1", "E6-s1", "E10-s1")


class Study:
    def __init__(self, project, smoke, budget):
        self.project, self.smoke = Path(project), smoke
        self.config = config()
        self.root = data.run_root(project)
        self.deadline = time.monotonic() + budget if budget else None

    def rows(self):
        return data.load(self.project)

    def documents(self):
        return {r["id"]: r for r in self.rows()}

    def raw(self, name):
        return self.root / "raw" / f"{name}.jsonl"

    def scored(self, name, documents):
        return analyze.score(documents, analyze.load_raw(self.raw(name)))

    def generate(self, tasks, name, adapter=None):
        if not evaluate.run(self.config, tasks, self.raw(name), adapter=adapter, deadline=self.deadline):
            raise SystemExit(5)

    def train(self, name, arm, seed, weight=1.0, fraction=1.0):
        from trustdoc.dicl.train import train

        out = self.root / "train" / name
        if not train(self.config, self.rows(), arm, seed, out, weight=weight, fraction=fraction,
                     limit=self.smoke, deadline=self.deadline):
            raise SystemExit(5)
        return out / "adapter"

    # Stages.

    def prepare(self):
        rows, summary = data.prepare(self.project, self.config["counts"], limit=self.smoke and 12)
        atomic_bytes(data.manifest_path(self.project),
                     "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode())
        write_json(self.root / "data/summary.json", summary)
        print(json.dumps(summary["documents"], indent=1))
        print(json.dumps(summary["skipped"], indent=1))

    def diagnose(self):
        """Frozen model on development documents under every condition, then the problem gate."""
        self.generate(evaluate.plan(self.rows(), "diagnose", limit=self.smoke), "diagnosis")
        fields, requests = self.scored("diagnosis", self.documents())
        summary = analyze.summarise(fields, requests, "development", "conflict")
        rule = self.config["gate"]
        passed = summary["copy_rate"] >= rule["copy_rate"] and summary["copy_events"] >= rule["copy_events"]
        # A smoke run exercises every arm whatever it measures.
        write_json(self.root / "gate.json", {
            "passed": bool(passed or self.smoke), "copy_rate": summary["copy_rate"],
            "copy_events": summary["copy_events"], "eligible": summary["eligible_for_copy"],
            "valid_output": summary["valid_output"], "rule": rule, "smoke": bool(self.smoke)})
        print(f"copy gate: rate {summary['copy_rate']:.4f}, events {summary['copy_events']}, passed {passed}")

    def weight(self):
        """Choose lambda from two short pilots on development data."""
        path = self.root / "lambda.json"
        if path.is_file():
            return read_json(path)["chosen"]
        pilots = {}
        for value in self.config["lambdas"]:
            name = f"pilot-{value}"
            adapter = self.train(name, "E10", 1, weight=value, fraction=self.config["pilot_fraction"])
            self.generate(evaluate.plan(self.rows(), "pilot", limit=self.smoke), name, adapter=adapter)
            fields, requests = self.scored(name, self.documents())
            full = analyze.summarise(fields, requests, "development", "full")
            conflict = analyze.summarise(fields, requests, "development", "conflict")
            pilots[str(value)] = {"accuracy": full["exact_match"], "copy_rate": conflict["copy_rate"],
                                  "valid_output": conflict["valid_output"]}
        best = max(p["accuracy"] for p in pilots.values())
        close = {k: v for k, v in pilots.items() if v["accuracy"] >= best - 0.01}
        chosen = float(min(close, key=lambda k: (close[k]["copy_rate"], float(k))))
        write_json(path, {"chosen": chosen, "pilots": pilots})
        return chosen

    def train_all(self):
        gate = read_json(self.root / "gate.json")
        names = WITH_GATE if gate["passed"] else WITHOUT_GATE
        for name in names:
            if name == "pilot":
                self.weight()
                continue
            arm, seed = name.split("-s")
            needs_weight = arm in ("E7", "E8", "E9", "E10")
            self.train(name, arm, int(seed), weight=self.weight() if needs_weight else 1.0)
            if self.smoke and name in ("E6-s1", "E10-s1"):
                done = read_json(self.root / "train" / name / "done.json")
                correctness(done["adapter_bytes"] > 0, "no adapter written")

    def evaluate_all(self):
        rows = self.rows()
        for name in EVALUATION_ORDER:
            adapter = None
            if name != "frozen":
                if not (self.root / "train" / name / "done.json").is_file():
                    print(f"{name}: not trained, not evaluated")
                    continue
                adapter = self.root / "train" / name / "adapter"
            model = "frozen" if name == "frozen" else name.split("-s")[0]
            tasks = evaluate.plan(rows, "final", model=model, replicate=name in REPLICATED,
                                  limit=self.smoke and 2)
            self.generate(tasks, name, adapter=adapter)

    def report(self):
        from trustdoc.dicl.report import write

        write(self.project, SOURCE, self.root, self.config, smoke=bool(self.smoke))


STAGES = {"prepare": Study.prepare, "diagnose": Study.diagnose, "train": Study.train_all,
          "evaluate": Study.evaluate_all, "report": Study.report}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--budget", type=float, help="stop cleanly after this many seconds")
    parser.add_argument("--smoke", type=int, help="tiny end-to-end run with this many groups and documents")
    args = parser.parse_args()
    if args.smoke:
        os.environ["TD_DICL_RUN"] = "dicl-smoke"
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
