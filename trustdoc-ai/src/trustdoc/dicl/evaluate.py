"""Evaluation panels and cached, resumable batched generation."""

import json
from pathlib import Path
import time

from trustdoc.dicl.demos import CONDITIONS, records
from trustdoc.dicl.fields import SCHEMA

TRAINED = ("none", "full", "conflict")


def panel(row):
    if row["split"] == "development":
        return "development"
    if row["split"] == "replication":
        return "replication"
    if row["split"] != "evaluation":
        return None
    return {"wildreceipt": "independent", "coru": "independent", "fatura": "templates",
            "synth": "synthetic"}[row["dataset"]]


def conditions(row, name, model, replicate):
    """Which conditions one model is shown for one document."""
    where, variant = panel(row), row.get("variant", "x0")
    if name == "diagnose":
        return CONDITIONS if where == "development" and variant == "x0" else ()
    if name == "pilot":
        return ("full", "conflict") if where == "development" else ()
    if where == "development":
        # Frozen development outputs already exist from the diagnosis.
        return () if model == "frozen" else ("none", "full", "conflict")
    if where == "independent":
        return ("none", "full", "structure", "random", "conflict", "authority") if model == "frozen" else (
            "none", "full", "random", "conflict")
    if where == "synthetic":
        return {"x0": TRAINED, "x1": ("full", "conflict"), "xc": ("conflict",)}[variant]
    if where == "templates":
        return TRAINED
    if where == "replication":
        return TRAINED if replicate else ()
    return ()


def plan(rows, name, model="frozen", replicate=True, limit=None):
    tasks, taken = [], {}
    for row in rows:
        chosen = conditions(row, name, model, replicate)
        if not chosen:
            continue
        if limit:
            key = (panel(row), row["dataset"])
            taken[key] = taken.get(key, 0) + 1
            if taken[key] > limit:
                continue
        tasks += [(row, condition) for condition in chosen]
    return tasks


def done(path):
    result = set()
    if Path(path).is_file():
        for line in Path(path).read_text().splitlines():
            try:
                result.add(json.loads(line)["id"])
            except ValueError:
                continue
    return result


def run(config, tasks, out, *, adapter=None, deadline=None):
    """Generate every missing answer. Returns False if the time budget ended it early."""
    finished = done(out)
    pending = [(row, c) for row, c in tasks if f"{row['id']}|{c}" not in finished]
    print(f"{Path(out).stem}: {len(tasks)} requests, {len(tasks) - len(pending)} cached", flush=True)
    if not pending:
        return True
    from trustdoc.dicl.model import Qwen

    qwen = Qwen(config, adapter=adapter)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    size = config["batch"]
    with open(out, "a", encoding="utf-8") as sink:
        for start in range(0, len(pending), size):
            if deadline and time.monotonic() > deadline:
                print(f"time budget reached after {start}/{len(pending)}; rerun to resume", flush=True)
                return False
            batch = pending[start:start + size]
            messages = []
            for row, condition in batch:
                schema = SCHEMA[row["dataset"]]
                shown = records("full" if condition == "authority" else condition, row, schema)
                messages.append(qwen.prompt(schema, shown, row["image"], authority=condition == "authority"))
            began = time.monotonic()
            results = qwen.generate(messages)
            seconds = (time.monotonic() - began) / len(batch)
            for (row, condition), result in zip(batch, results, strict=True):
                sink.write(json.dumps({"id": f"{row['id']}|{condition}", "seconds": round(seconds, 4),
                                       **result}, ensure_ascii=False) + "\n")
            sink.flush()
            if (start // size) % 50 == 0:
                print(f"  {start + len(batch)}/{len(pending)} ({seconds:.2f} s per request)", flush=True)
    peak = qwen.torch.cuda.max_memory_allocated()
    print(f"{Path(out).stem}: peak memory {peak / 2**30:.1f} GiB", flush=True)
    del qwen
    import torch

    torch.cuda.empty_cache()
    return True
