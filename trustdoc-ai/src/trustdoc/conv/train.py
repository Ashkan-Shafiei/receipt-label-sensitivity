"""LoRA training of arms R (convention pairs), U (unpaired conventions) and S (standard)."""

from collections import defaultdict
import json
from pathlib import Path
from random import Random
import time

from trustdoc.conv import rules
from trustdoc.dicl.data import load_image
from trustdoc.dicl.train import schedule
from trustdoc.pipeline import correctness
from trustdoc.storage import identity, write_json


def item(row, convention=None, rule_texts=None):
    """One supervised answer: the page, the request's rules (None = standard request) and the target."""
    if convention is None:
        return {"image": row["image"], "schema": row["schema"], "rules": rule_texts, "values": row["fields"],
                "convention": None}
    return {"image": row["image"], "schema": row["schema"], "rules": rule_texts,
            "values": {f: row["values"][f][convention[f]] for f in row["schema"]}, "convention": convention}


def groups(rows, arm, epoch, counts):
    """The groups of one epoch. Every arm makes the same number of answers."""
    real = sorted((r for r in rows if r["role"] == "train" and r["dataset"] != "synth"), key=lambda r: r["id"])
    synth = sorted((r for r in rows if r["role"] == "train" and r["dataset"] == "synth"), key=lambda r: r["seed"])
    result = []
    for row in real:
        card = None if arm == "S" else {f: rules.CARDS[row["dataset"]][f] for f in row["schema"]}
        result.append({"id": row["id"], "items": [item(row, rule_texts=card)]})
    if arm == "R":
        for row in synth[:counts["pair_pages"]]:
            rng = rules.seeded("pair", row["id"], epoch)
            first, second = rules.pair(row["values"], rng)
            result.append({"id": row["id"], "items": [item(row, c, rules.texts(c, rng)) for c in (first, second)]})
    elif arm == "U":
        for row in synth[:counts["single_pages"]]:
            rng = rules.seeded("single", row["id"], epoch)
            convention = rules.sample(rng)
            result.append({"id": row["id"], "items": [item(row, convention, rules.texts(convention, rng))]})
    elif arm == "S":
        for row in synth[:counts["single_pages"]]:
            result.append({"id": row["id"], "items": [item(row)]})
    else:
        raise ValueError(arm)
    return result


def order(rows, arm, seed, counts, epochs):
    sequence = []
    for epoch in range(epochs):
        shuffled = groups(rows, arm, epoch, counts)
        Random(f"conv-{arm}-{seed}-{epoch}").shuffle(shuffled)
        sequence += shuffled
    return sequence


def group_loss(qwen, group):
    losses = []
    for entry in group["items"]:
        chat = rules.messages(entry["schema"], entry["rules"])
        chat[1]["content"][0]["image"] = load_image(entry["image"])
        losses.append(qwen.score(qwen.encode([chat]), entry["schema"], entry["values"])[0])
    return qwen.torch.stack(losses).mean()


def train(config, rows, name, out, *, limit=None, deadline=None):
    """Train one arm, e.g. ``R-s1``. Returns False if the time budget ended it early (resumable)."""
    import torch
    from peft import get_peft_model_state_dict, set_peft_model_state_dict

    from trustdoc.dicl.model import Qwen

    out = Path(out)
    if (out / "done.json").is_file():
        print(f"{name}: already trained", flush=True)
        return True
    out.mkdir(parents=True, exist_ok=True)
    arm, seed = name.split("-s")
    seed = int(seed)
    sequence = order(rows, arm, seed, config["counts"], config["epochs"])
    if limit:
        sequence = sequence[:limit]
    per_step = config["forwards_per_step"]
    boundaries, pending = set(), 0
    for number, group in enumerate(sequence):
        pending += len(group["items"])
        if pending >= per_step or number == len(sequence) - 1:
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
        print(f"{name}: resuming at optimiser step {step}/{steps}", flush=True)

    def checkpoint(next_group):
        temporary = state_path.with_suffix(".tmp")
        torch.save({"adapter": get_peft_model_state_dict(qwen.model), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state(), "next": next_group, "step": step,
                    "seconds": elapsed + time.monotonic() - began}, temporary)
        temporary.replace(state_path)

    began = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    total, seen = 0.0, 0
    with (out / "loss.jsonl").open("a") as log:
        for number in range(start, len(sequence)):
            group = sequence[number]
            loss = group_loss(qwen, group)
            correctness(bool(torch.isfinite(loss)), f"{name}: loss is not finite at {group['id']}")
            # Every answer weighs the same in every arm.
            (loss * len(group["items"]) / per_step).backward()
            total, seen = total + float(loss.detach()), seen + 1
            if number not in boundaries:
                continue
            norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            correctness(float(norm) > 0, f"{name}: no gradient reached the adapters")
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            if step % 10 == 0 or step == steps:
                log.write(json.dumps({"step": step, "loss": total / max(1, seen), "gradient_norm": float(norm),
                                      "lr": scheduler.get_last_lr()[0]}) + "\n")
                log.flush()
                total, seen = 0.0, 0
            if step % 100 == 0:
                checkpoint(number + 1)
                rate = (time.monotonic() - began) / max(1, number + 1 - start)
                print(f"{name}: step {step}/{steps}, {rate:.2f} s per group", flush=True)
            if deadline and time.monotonic() > deadline and number + 1 < len(sequence):
                checkpoint(number + 1)
                print(f"{name}: time budget reached at step {step}/{steps}; rerun to resume", flush=True)
                return False
    qwen.model.save_pretrained(out / "adapter")
    answers = sum(len(g["items"]) for g in sequence)
    write_json(out / "done.json", {
        "arm": arm, "seed": seed, "steps": steps, "groups": len(sequence), "answers": answers,
        "seconds": round(elapsed + time.monotonic() - began, 1), "peak_memory_bytes": torch.cuda.max_memory_allocated(),
        "trainable_parameters": counts["trainable"], "order_sha256": identity([g["id"] for g in sequence]),
        "novel_options_seen": sum(1 for g in sequence for e in g["items"] if e["convention"]
                                  and any(e["convention"][f] == rules.NOVEL[f] for f in e["convention"]))})
    state_path.unlink(missing_ok=True)
    del qwen
    torch.cuda.empty_cache()
    return True


def answers_per_epoch(rows, counts):
    """Answers each arm makes in epoch 0; the protocol requires them to be equal."""
    return {arm: sum(len(g["items"]) for g in groups(rows, arm, 0, counts)) for arm in ("R", "U", "S")}


def options_used(rows, counts, epochs):
    used = defaultdict(set)
    for arm in ("R", "U"):
        for epoch in range(epochs):
            for group in groups(rows, arm, epoch, counts):
                for entry in group["items"]:
                    for field, option in (entry["convention"] or {}).items():
                        used[field].add(option)
    return used
