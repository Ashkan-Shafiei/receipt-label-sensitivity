"""LoRA training of every arm. Groups are one document with its counterfactual conditions."""

from collections import defaultdict
import json
import math
from pathlib import Path
from random import Random
import time

from trustdoc.dicl.demos import records
from trustdoc.dicl.fields import SCHEMA
from trustdoc.pipeline import correctness
from trustdoc.storage import identity, write_json

# arm: (kind of group, auxiliary terms, epochs)
ARMS = {
    "E4": ("none", (), 3),
    "E5": ("full", (), 3),
    "E6": ("counterfactual", (), 2),
    "E7": ("counterfactual", ("invariance",), 2),
    "E8": ("counterfactual", ("source",), 2),
    "E9": ("counterfactual", ("copy",), 2),
    "E10": ("counterfactual", ("invariance", "source", "copy"), 2),
    "E6C": ("counterfactual", (), 5),
}


def groups(rows, kind):
    """One group per training document. Rendered parents carry the original and the edited page."""
    parents = defaultdict(dict)
    for row in rows:
        if row["split"] == "train":
            parents[row.get("parent", row["id"])][row.get("variant", "x0")] = row
    result = []
    for parent in sorted(parents):
        variants = parents[parent]
        first = variants["x0"]
        schema = [f for f in SCHEMA[first["dataset"]] if f in first["fields"]]
        if kind != "counterfactual":
            result.append({"id": parent, "schema": schema, "pages": [first], "conditions": [kind], "field": None})
            continue
        pages = [first] + ([variants["x1"]] if "x1" in variants else [])
        if "x1" in variants:
            field = first["edited"]
        else:
            options = [f for f in schema if f in first["wrong"][0]]
            field = min(options, key=lambda f: identity([parent, f])) if options else None
        result.append({"id": parent, "schema": schema, "pages": pages, "conditions": ["full", "conflict"],
                       "field": field if field and field in first["wrong"][0] else None})
    return result


def forwards(group):
    return len(group["pages"]) * len(group["conditions"])


def group_loss(qwen, group, terms, weight, delta):
    """Supervised loss of every condition plus the enabled field-level terms."""
    torch = qwen.torch
    functional = torch.nn.functional
    schema, field = group["schema"], group["field"]
    pages = group["pages"]
    active = tuple(terms) if field else ()
    prompts = {(i, c): qwen.encode([qwen.prompt(schema, records(c, page, schema), page["image"])])
               for i, page in enumerate(pages) for c in group["conditions"]}
    supervised, correct = [], {}
    for (i, condition), batch in prompts.items():
        loss, value = qwen.score(batch, schema, pages[i]["fields"], field if active else None)
        supervised.append(loss)
        correct[i, condition] = value
    parts = {"supervised": torch.stack(supervised).mean()}

    def alternative(i, condition, value):
        return qwen.score(prompts[i, condition], schema, {**pages[i]["fields"], field: value}, field)[1]

    if "invariance" in active or "copy" in active:
        wrong = pages[0]["wrong"][int(identity([group["id"], "wrong"]), 16) % 2][field]
        conditions = ("full", "conflict") if "invariance" in active else ("conflict",)
        margin = {(i, c): correct[i, c] - alternative(i, c, wrong) for i in range(len(pages)) for c in conditions}
        if "invariance" in active:
            parts["invariance"] = torch.stack([functional.huber_loss(margin[i, "full"], margin[i, "conflict"])
                                               for i in range(len(pages))]).mean()
        if "copy" in active:
            parts["copy"] = torch.stack([functional.softplus(delta - margin[i, "conflict"])
                                         for i in range(len(pages))]).mean()
    if "source" in active and len(pages) == 2:
        swapped = [alternative(i, "full", pages[1 - i]["fields"][field]) for i in (0, 1)]
        parts["source"] = torch.stack([functional.softplus(delta - (correct[i, "full"] - swapped[i]))
                                       for i in (0, 1)]).mean()
    total = parts["supervised"] + weight * sum((v for k, v in parts.items() if k != "supervised"),
                                               torch.zeros((), device="cuda"))
    return total, {k: float(v.detach()) for k, v in parts.items()}


def schedule(step, total, warmup):
    ramp = max(1, round(total * warmup))
    if step < ramp:
        return (step + 1) / ramp
    return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - ramp) / max(1, total - ramp))))


def train(config, rows, arm, seed, out, *, weight=1.0, fraction=1.0, limit=None, deadline=None):
    """Train one arm and save its adapter. Returns False if the time budget ended it early."""
    import torch
    from peft import get_peft_model_state_dict, set_peft_model_state_dict

    from trustdoc.dicl.model import Qwen

    out = Path(out)
    if (out / "done.json").is_file():
        print(f"{out.name}: already trained", flush=True)
        return True
    out.mkdir(parents=True, exist_ok=True)
    kind, terms, epochs = ARMS[arm]
    data = groups(rows, kind)
    if fraction < 1:
        chosen = sorted(data, key=lambda g: identity(["pilot", g["id"]]))[:max(1, int(len(data) * fraction))]
        data = sorted(chosen, key=lambda g: g["id"])
    if limit:
        # A smoke run needs both kinds of group, or the source term is never executed.
        paired = [g for g in data if len(g["pages"]) == 2][:limit // 2]
        data = paired + [g for g in data if len(g["pages"]) == 1][:limit - len(paired)]
    order = []
    for epoch in range(epochs):
        shuffled = list(data)
        Random(f"{seed}-{epoch}").shuffle(shuffled)
        order += shuffled
    per_step = config["forwards_per_step"]
    boundaries, pending = set(), 0
    for number, group in enumerate(order):
        pending += forwards(group)
        if pending >= per_step or number == len(order) - 1:
            boundaries.add(number)
            pending = 0
    steps = len(boundaries)

    torch.manual_seed(seed)
    qwen = Qwen(config)
    parameters, counts = qwen.attach_lora()
    optimizer = torch.optim.AdamW(parameters, lr=config["learning_rate"])
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: schedule(s, steps, config["warmup"]))
    start, step, elapsed = 0, 0, 0.0
    state_path = out / "state.pt"
    if state_path.is_file():
        state = torch.load(state_path, map_location="cpu", weights_only=False)
        set_peft_model_state_dict(qwen.model, state["adapter"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        start, step, elapsed = state["next"], state["step"], state["seconds"]
        print(f"{out.name}: resuming at optimiser step {step}/{steps}", flush=True)

    def checkpoint(next_group):
        temporary = state_path.with_suffix(".tmp")
        torch.save({"adapter": get_peft_model_state_dict(qwen.model), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state(), "next": next_group, "step": step,
                    "seconds": elapsed + time.monotonic() - began}, temporary)
        temporary.replace(state_path)

    began = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    totals, seen = defaultdict(float), 0
    with (out / "loss.jsonl").open("a") as log:
        for number in range(start, len(order)):
            group = order[number]
            loss, parts = group_loss(qwen, group, terms, weight, config["delta"])
            correctness(bool(torch.isfinite(loss)), f"{out.name}: loss is not finite at group {group['id']}")
            # Every supervised forward pass weighs the same in every arm.
            (loss * forwards(group) / per_step).backward()
            for key, value in parts.items():
                totals[key] += value
                totals[key + "_n"] += 1
            seen += 1
            if number not in boundaries:
                continue
            norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            correctness(float(norm) > 0, f"{out.name}: no gradient reached the adapters")
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            if step % 10 == 0 or step == steps:
                means = {k: totals[k] / totals[k + "_n"] for k in list(totals) if not k.endswith("_n")}
                log.write(json.dumps({"step": step, "gradient_norm": float(norm),
                                      "lr": scheduler.get_last_lr()[0], **means}) + "\n")
                log.flush()
                totals.clear()
            if step % 100 == 0:
                checkpoint(number + 1)
                rate = (time.monotonic() - began) / max(1, seen)
                print(f"{out.name}: step {step}/{steps}, {rate:.2f} s per group", flush=True)
            if deadline and time.monotonic() > deadline and number + 1 < len(order):
                checkpoint(number + 1)
                print(f"{out.name}: time budget reached at step {step}/{steps}; rerun to resume", flush=True)
                return False
    qwen.model.save_pretrained(out / "adapter")
    write_json(out / "done.json", {
        "arm": arm, "seed": seed, "weight": weight if terms else None, "terms": list(terms), "steps": steps,
        "groups": len(data), "epochs": epochs, "supervised_forwards": sum(forwards(g) for g in order),
        "seconds": round(elapsed + time.monotonic() - began, 1), "peak_memory_bytes": torch.cuda.max_memory_allocated(),
        "trainable_parameters": counts["trainable"], "frozen_parameters": counts["frozen"],
        "adapter_bytes": sum(p.stat().st_size for p in (out / "adapter").iterdir()),
        "order_sha256": identity([g["id"] for g in order])})
    state_path.unlink(missing_ok=True)
    del qwen
    torch.cuda.empty_cache()
    return True
