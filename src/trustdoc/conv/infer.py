"""Evaluation requests and cached, resumable batched generation."""

import json
from pathlib import Path
import time

from trustdoc.conv import rules
from trustdoc.dicl.data import load_image
from trustdoc.dicl.evaluate import done
from trustdoc.dicl.fields import FIELDS

KINDS = {"synth-dev": ("trained", "novel"), "synth-eval": ("standard", "trained", "novel"),
         "fresh": ("standard", "card"), "choosing": ("standard", "card"), "regression": ("standard", "card")}
REFERENCE_KINDS = {"synth-eval": ("trained", "novel"), "fresh": ("card",)}


def request_rules(row, kind):
    if kind == "standard":
        return None
    if kind == "card":
        return {f: rules.CARDS[row["dataset"]][f] for f in row["schema"]}
    return row["requests"][kind]["rules"]


def schema(row, kind):
    return list(FIELDS) if kind in ("trained", "novel") else row["schema"]


def plan(rows, model, limit=None):
    """Tasks in run order: the sets needed by the primary criteria first."""
    if model == "gate":
        kinds, roles = {"synth-dev": KINDS["synth-dev"]}, ("synth-dev",)
    elif model == "reference":
        kinds, roles = REFERENCE_KINDS, ("synth-eval", "fresh")
    else:
        kinds, roles = KINDS, ("synth-eval", "fresh", "choosing", "regression")
    tasks, taken = [], {}
    for role in roles:
        for row in rows:
            if row["role"] != role:
                continue
            key = (role, row["dataset"])
            taken[key] = taken.get(key, 0) + 1
            if limit and taken[key] > limit:
                continue
            tasks += [{"id": f"{row['id']}|{kind}", "row": row, "kind": kind} for kind in kinds[role]]
    return tasks


def run(config, tasks, out, *, adapter=None, deadline=None):
    """Generate every missing answer. Returns False if the time budget ended it early."""
    finished = done(out)
    pending = [t for t in tasks if t["id"] not in finished]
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
            for task in batch:
                chat = rules.messages(schema(task["row"], task["kind"]), request_rules(task["row"], task["kind"]))
                chat[1]["content"][0]["image"] = load_image(task["row"]["image"])
                messages.append(chat)
            began = time.monotonic()
            results = qwen.generate(messages)
            seconds = (time.monotonic() - began) / len(batch)
            for task, result in zip(batch, results, strict=True):
                sink.write(json.dumps({"id": task["id"], "seconds": round(seconds, 4), **result},
                                      ensure_ascii=False) + "\n")
            sink.flush()
            if (start // size) % 50 == 0:
                print(f"  {start + len(batch)}/{len(pending)} ({seconds:.2f} s per request)", flush=True)
    print(f"{Path(out).stem}: peak memory {qwen.torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
    del qwen
    import torch

    torch.cuda.empty_cache()
    return True
