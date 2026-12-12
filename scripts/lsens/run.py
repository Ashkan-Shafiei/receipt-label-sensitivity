#!/usr/bin/env python3
"""One LSENS GPU stage (protocol-lsens.md, protocol-anomaly.md). Resumable; exit 5 if the time budget ran out.

b1: the five STYLES models answer the B1 non-twin sample (company, date, total).
tf: teacher-forced log-probabilities of each model's stored twin answer and both labels.
d3: company only, two fixed descriptions ("shortest", "full"), on twins whose labels contain one another.
b2: the first stronger candidate that passes the smoke test answers the 1,005 twins.
"""

import argparse
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from trustdoc.dicl.analyze import load_raw
from trustdoc.dicl.data import load_image
from trustdoc.dicl.evaluate import done
from trustdoc.lsens import config, data, teacher
from trustdoc.pipeline import now
from trustdoc.storage import write_json
from trustdoc.styles import config as styles_config, runner
from trustdoc.styles.score import value_of


def free(model):
    import torch

    del model
    torch.cuda.empty_cache()


def smoke_then_run(spec, tasks, root, settings, deadline, turn=None):
    """Smoke test (4 documents), then all tasks. Returns 'done', 'failed' or 'time'."""
    failed = root / "failed" / f"{spec['name']}.json"
    if not [t for t in tasks if t["id"] not in done(root / "raw" / f"{spec['name']}.jsonl")]:
        print(f"{spec['name']}: all answers cached", flush=True)
        return "done"
    try:
        model = runner.Model(spec, settings["max_new_tokens"])
        runner.run(model, tasks[:settings["smoke_documents"]], root / "smoke" / f"{spec['name']}.jsonl",
                   settings["max_pixels"])
    except Exception as error:  # noqa: BLE001 - recorded; a model that cannot answer is skipped
        write_json(failed, {"error": repr(error), "at": now()})
        print(f"{spec['name']}: smoke test failed: {error!r}", flush=True)
        return "failed"
    raw = root / "raw" / f"{spec['name']}.jsonl"
    try:
        finished = runner.run(model, tasks, raw, settings["max_pixels"], deadline=deadline)
    except model.torch.cuda.OutOfMemoryError as error:
        # Amendment 3: a model with a request that does not fit even alone is recorded and skipped; its partial file is
        # moved aside so no model contributes a partial set of answers.
        write_json(failed, {"error": repr(error)[:300], "at": now(), "during": "answering"})
        if raw.is_file():
            raw.rename(raw.with_name(f"{spec['name']}.partial-oom.jsonl"))
        print(f"{spec['name']}: a request does not fit in memory even alone; skipped", flush=True)
        free(model)
        return "failed"
    free(model)
    return "done" if finished else "time"


def with_turn(run_tasks):
    """runner.run builds the user turn from schema and card; D3 tasks carry their own text instead."""
    original = runner.user_turn

    def turn(schema, card):
        return card["text"] if isinstance(card, dict) and "text" in card else original(schema, card)

    runner.user_turn = turn
    try:
        return run_tasks()
    finally:
        runner.user_turn = original


def stage_b1(project, settings, deadline):
    root = data.run_root(project) / "b1"
    rows = [json.loads(line) for line in (data.run_root(project) / "data/nontwins.jsonl").read_text().splitlines()]
    if settings.get("b1_rerun_twins"):
        # Amendment 2: the twins are answered again on the same GPU and precision as the non-twins.
        rows += [{**t, "schema": t["shared"]} for t in data.selected_twins(project)
                 if t["shared"] == ["company", "date", "total"]]
    tasks = [{"id": f"{r['rb_id']}|standard", "image": r["image"], "schema": r["schema"], "card": None} for r in rows]
    for spec in styles_config()["models"]:
        if smoke_then_run(spec, tasks, root, settings, deadline) == "time":
            return 5
    return 0


def stage_d3(project, settings, deadline):
    root = data.run_root(project) / "d3"
    twins = data.d3_twins(data.selected_twins(project))
    tasks = [{"id": f"{t['rb_id']}|{name}", "image": t["image"], "schema": ["company"],
              "card": {"text": data.d3_turn(description)}}
             for t in twins for name, description in settings["d3_prompts"].items()]
    for spec in styles_config()["models"]:
        if with_turn(lambda: smoke_then_run(spec, tasks, root, settings, deadline)) == "time":
            return 5
    return 0


def stage_b2(project, settings, deadline):
    root = data.run_root(project) / "b2"
    twins = data.selected_twins(project)
    tasks = [{"id": f"{t['rb_id']}|standard", "image": t["image"], "schema": t["shared"], "card": None} for t in twins]
    for spec in settings["b2_candidates"]:
        if (root / "failed" / f"{spec['name']}.json").is_file():
            continue
        try:
            runner.snapshot(spec)
        except Exception as error:  # noqa: BLE001 - a candidate not in the cache is recorded and skipped
            write_json(root / "failed" / f"{spec['name']}.json", {"error": repr(error), "at": now()})
            continue
        outcome = smoke_then_run(spec, tasks, root, settings, deadline)
        if outcome == "time":
            return 5
        if outcome == "done":
            write_json(root / "chosen.json", {"model": spec["name"], "at": now()})
            return 0
    return 3


def stage_tf(project, settings, deadline):
    root = data.run_root(project) / "tf"
    root.mkdir(parents=True, exist_ok=True)
    twins = data.selected_twins(project)
    for spec in styles_config()["models"]:
        out = root / f"{spec['name']}.jsonl"
        finished = done(out)
        pending = [t for t in twins if t["rb_id"] not in finished]
        if not pending:
            print(f"{spec['name']}: all scores cached", flush=True)
            continue
        raw = load_raw(Path(project) / "runs/styles/raw" / f"{spec['name']}.jsonl")
        try:
            model = runner.Model(spec, settings["max_new_tokens"])
            scorer = teacher.Scorer(model)
        except Exception as error:  # noqa: BLE001
            write_json(root / "failed" / f"{spec['name']}.json", {"error": repr(error), "at": now()})
            print(f"{spec['name']}: failed to load: {error!r}", flush=True)
            continue
        import torch

        try:
            run_check(scorer, spec, twins, raw, root, settings)
            status = score_documents(scorer, spec, pending, raw, out, settings, deadline)
        except torch.cuda.OutOfMemoryError as error:
            # Amendment 3 (protocol-anomaly.md): a model that does not fit is recorded and skipped; a partial file is
            # moved aside so no model mixes scored and unscored documents.
            write_json(root / "failed" / f"{spec['name']}.json", {"error": repr(error)[:300], "at": now()})
            if out.is_file():
                out.rename(out.with_name(f"{spec['name']}.partial-oom.jsonl"))
            print(f"{spec['name']}: out of memory; skipped", flush=True)
            status = 0
        free(model)
        if status:
            return status
    return 0


def run_check(scorer, spec, twins, raw, root, settings):
    """Argmax check on the smoke documents (protocol-anomaly.md), once per model and hardware."""
    check = root / f"{spec['name']}.check.json"
    if check.is_file():
        return
    shares = []
    for t in twins[:settings["smoke_documents"]]:
        output = raw[f"{t['rb_id']}|standard"]
        state = scorer.prefix(runner.capped(load_image(t["image"]), settings["max_pixels"]),
                              runner.user_turn(t["shared"], None))
        shares.append(scorer.argmax_share(state, output["raw"]))
    valid = [x for x in shares if x is not None]
    share = sum(valid) / len(valid) if valid else None
    write_json(check, {"argmax share": share, "per document": shares, "dtype": str(getattr(scorer, "dtype", "")),
                       "passed": share is not None and share >= settings["tf_argmax_check"]})
    print(f"{spec['name']}: argmax check {share}", flush=True)


def score_documents(scorer, spec, pending, raw, out, settings, deadline):
    """Teacher-forced scores of one model, one JSON line per document. Returns 5 if the time budget ran out."""
    with out.open("a", encoding="utf-8") as sink:
        for number, t in enumerate(pending):
            if deadline and time.monotonic() > deadline:
                print(f"time budget reached in {spec['name']} after {number}/{len(pending)}", flush=True)
                return 5
            began = time.monotonic()
            output = raw.get(f"{t['rb_id']}|standard")
            _, values = value_of(output, t["shared"]) if output else (None, {f: None for f in t["shared"]})
            state = scorer.prefix(runner.capped(load_image(t["image"]), settings["max_pixels"]),
                                  runner.user_turn(t["shared"], None))
            fields = {}
            for f in t["shared"]:
                candidates = {"answer": values[f], "A": t["source_fields"][f], "B": t["rb_fields"][f]}
                scored = {}
                for role, value in candidates.items():
                    if value is None:
                        continue
                    if value not in scored:
                        scored[value] = scorer.candidate(state, f, value) | {"roles": []}
                    scored[value]["roles"].append(role)
                fields[f] = [{"value": v, **s} for v, s in scored.items()]
            del state
            sink.write(json.dumps({"id": t["rb_id"], "model": spec["name"], "fields": fields,
                                   "seconds": round(time.monotonic() - began, 3)}, ensure_ascii=False) + "\n")
            sink.flush()
            if number % 100 == 0:
                print(f"  {spec['name']}: {number + 1}/{len(pending)}", flush=True)
    return 0




def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["b1", "tf", "d3", "b2"])
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--budget", type=float)
    args = parser.parse_args()
    settings = config()
    deadline = time.monotonic() + args.budget - settings["report_reserve_seconds"] if args.budget else None
    status = data.run_root(args.project) / args.stage / "status.json"
    write_json(status, {"job_id": os.environ.get("SLURM_JOB_ID"), "started": now(), "state": "running"})
    code = 1
    try:
        code = {"b1": stage_b1, "tf": stage_tf, "d3": stage_d3, "b2": stage_b2}[args.stage](
            args.project, settings, deadline)
    finally:
        write_json(status, {"job_id": os.environ.get("SLURM_JOB_ID"), "finished": now(), "exit": code,
                            "state": {0: "passed", 5: "incomplete", 3: "no candidate"}.get(code, "failed")})
    raise SystemExit(code)


if __name__ == "__main__":
    main()
