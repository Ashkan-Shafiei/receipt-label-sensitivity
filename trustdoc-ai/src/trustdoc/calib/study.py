"""Generation, calibration and the report of the calibration study."""

import json
from pathlib import Path
import time

from trustdoc.calib import method
from trustdoc.conv import rules
from trustdoc.conv.score import choose_processor, compare, percent, with_processor
from trustdoc.dicl.analyze import load_raw, mean
from trustdoc.dicl.data import load_image
from trustdoc.dicl.evaluate import done


def generate(config, tasks, out, *, adapter=None, deadline=None):
    """``tasks``: dicts with id, image, schema and rules (None = standard request). Resumable."""
    finished = done(out)
    pending = [t for t in tasks if t["id"] not in finished]
    print(f"{Path(out).stem}: {len(tasks)} requests, {len(tasks) - len(pending)} cached", flush=True)
    if not pending:
        return True
    from trustdoc.dicl.model import Qwen

    qwen = Qwen(config, adapter=adapter)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "a", encoding="utf-8") as sink:
        for start in range(0, len(pending), config["batch"]):
            if deadline and time.monotonic() > deadline:
                print(f"time budget reached after {start}/{len(pending)}; rerun to resume", flush=True)
                return False
            batch = pending[start:start + config["batch"]]
            messages = []
            for task in batch:
                chat = rules.messages(task["schema"], task["rules"])
                chat[1]["content"][0]["image"] = load_image(task["image"])
                messages.append(chat)
            began = time.monotonic()
            results = qwen.generate(messages)
            seconds = (time.monotonic() - began) / len(batch)
            for task, result in zip(batch, results, strict=True):
                sink.write(json.dumps({"id": task["id"], "seconds": round(seconds, 4), **result},
                                      ensure_ascii=False) + "\n")
            sink.flush()
            if (start // config["batch"]) % 50 == 0:
                print(f"  {start + len(batch)}/{len(pending)} ({seconds:.2f} s per request)", flush=True)
    del qwen
    import torch

    torch.cuda.empty_cache()
    return True


def task(row, kind, card):
    return {"id": f"{row['id']}|{kind}", "image": row["image"], "schema": row["schema"], "rules": card}


def first_phase(rows):
    return [task(r, kind, card) for r in rows if r["role"] == "calibration"
            for kind, card in method.calibration_requests(r)]


def second_phase(rows, choice):
    """Calibrated card on calibration documents, then every test request."""
    tasks = [task(r, "calibrated", method.card_for(choice, r["schema"])) for r in rows if r["role"] == "calibration"]
    for r in rows:
        if r["role"] == "test":
            tasks += [task(r, "standard", None), task(r, "base", method.base_card(r["schema"])),
                      task(r, "calibrated", method.card_for(choice, r["schema"]))]
    return tasks


def where(chosen, **conditions):
    return [r for r in chosen if all(r.get(k) == v for k, v in conditions.items())]


def configurations(chosen, role, processors):
    standard = where(chosen, role=role, kind="standard")
    return {"standard": standard, "standard+pp": with_processor([{**r, "dataset": method.DATASET} for r in standard],
                                                                  processors),
            "calibrated": where(chosen, role=role, kind="calibrated")}


def analyse(rows, root, config):
    draws, level = config["bootstrap_draws"], config["interval_level"]
    models, cards = {}, {}
    for name in config["models"]:
        path = root / "raw" / f"{name}.jsonl"
        if path.is_file():
            models[name] = method.records(rows, load_raw(path))
        card = root / "cards" / f"{name}.json"
        if card.is_file():
            cards[name] = json.loads(card.read_text())
    test = lambda name, kind: where(models.get(name, []), role="test", kind=kind)
    key = ("doc", "field")
    result = {"models": sorted(models), "cards": cards, "criteria": {}, "secondary": {}}
    chosen_config = {}
    for name in models:
        calibration = where(models[name], role="calibration")
        processors = choose_processor([{**r, "dataset": method.DATASET} for r in calibration if r["kind"] == "standard"])
        options = configurations(models[name], "calibration", processors)
        scores = {k: mean(r["correct"] for r in v) for k, v in options.items()}
        best = max(scores, key=lambda k: (scores[k] or 0, k == "standard"))
        chosen_config[name] = {"scores": scores, "best": best, "processors": {f: p for (_, f), p in processors.items()},
                               "test": configurations(models[name], "test", processors)[best]}
    complete = lambda *names: all(n in models and test(n, "calibrated") for n in names)
    criteria = result["criteria"]
    if complete("R-s1"):
        h1 = compare(test("R-s1", "calibrated"), test("R-s1", "base"), draws, level, key=key)
        criteria["H1"] = {"R-s1 calibrated vs R-s1 base": h1, "passed": bool(h1 and h1["interval"][0] > 0)}
    if complete("R-s1", "S-s1"):
        h2 = compare(test("R-s1", "calibrated"), chosen_config["S-s1"]["test"], draws, level, key=key)
        seed2 = (compare(test("R-s2", "calibrated"), chosen_config["S-s2"]["test"], draws, level, key=key)
                 if complete("R-s2", "S-s2") else None)
        criteria["H2"] = {"S-s1 configuration chosen on the calibration set": chosen_config["S-s1"]["best"],
                          "R-s1 calibrated vs S-s1 chosen": h2, "R-s2 calibrated vs S-s2 chosen": seed2,
                          "passed": bool(h2 and h2["interval"][0] > 0 and seed2 and seed2["difference"] > 0)}
    if "H1" not in criteria or "H2" not in criteria or criteria["H2"]["R-s2 calibrated vs S-s2 chosen"] is None:
        verdict = "incomplete: a model needed for H1 or H2 was not evaluated"
    elif criteria["H1"]["passed"] and criteria["H2"]["passed"]:
        verdict = "supported"
    elif criteria["H1"]["passed"]:
        verdict = "calibration helps, rule training adds nothing"
    else:
        verdict = "not supported"
    result["verdict"] = verdict

    secondary = result["secondary"]
    for name, chosen in models.items():
        per_field = {}
        for field in sorted({r["field"] for r in chosen}):
            per_field[field] = {k: mean(r["correct"] for r in where(chosen, role="test", kind=k, field=field))
                                for k in ("standard", "base", "calibrated")}
        scores = method.field_scores(chosen)
        choice = cards.get(name)
        calibrated_calibration = mean(r["correct"] for r in where(chosen, role="calibration", kind="calibrated"))
        estimate = None
        if choice:
            fields = [r for r in where(chosen, role="calibration", kind="base")]
            weights = {f: sum(1 for r in fields if r["field"] == f) for f in scores}
            estimate = sum(scores[f][choice[f]] * weights[f] for f in scores) / max(1, sum(weights.values()))
        secondary[name] = {
            "test": {k: mean(r["correct"] for r in test(name, k)) for k in ("standard", "base", "calibrated")},
            "by field": per_field, "candidate accuracy on calibration set": scores, "chosen lines": choice,
            "calibrated card on calibration set": calibrated_calibration, "per-field estimate": estimate,
            "configuration chosen": chosen_config.get(name, {}).get("best"),
            "configuration scores": chosen_config.get(name, {}).get("scores"),
            "agreement with smaller calibration sets": method.agreement(chosen, choice) if choice else None,
            "valid output": mean(r["valid"] for r in chosen)}
    comparisons = {}
    for a, kind_a, b, kind_b in (("frozen", "calibrated", "frozen", "standard"), ("frozen", "calibrated", "frozen", "base"),
                                 ("reference", "calibrated", "reference", "standard"),
                                 ("reference", "calibrated", "reference", "base"),
                                 ("reference", "calibrated", "R-s1", "calibrated"),
                                 ("U-s1", "calibrated", "R-s1", "calibrated"),
                                 ("R-s1", "calibrated", "frozen", "calibrated")):
        if test(a, kind_a) and test(b, kind_b):
            comparisons[f"{a} {kind_a} vs {b} {kind_b}"] = compare(test(a, kind_a), test(b, kind_b), draws, 0.95, key=key)
    secondary["comparisons"] = comparisons
    return result


def described(c):
    if not c:
        return "not available"
    low, high = c["interval"]
    return (f"{percent(c['a'])} vs {percent(c['b'])}, difference {percent(c['difference'])} points, "
            f"{100 * c['level']:.1f}% interval [{percent(low)}, {percent(high)}], {c['documents']} documents")


def markdown(result, summary):
    lines = ["# Calibrating written labelling rules: results\n",
             "Pre-set rules: [protocol-calibration.md](../methodology/protocol-calibration.md). Exact match after "
             "normalisation, WildReceipt only. Candidate wordings were written by an AI assistant; no human label check.\n",
             f"**Verdict: {result['verdict']}.**\n", "## Primary criteria\n"]
    for key, item in result["criteria"].items():
        lines.append(f"- **{key}: {'passed' if item['passed'] else 'not passed'}.**")
        for label, value in item.items():
            if isinstance(value, dict):
                lines.append(f"  - {label}: {described(value)}")
            elif label != "passed":
                lines.append(f"  - {label}: {value}")
    lines += ["\n## Test accuracy (exact %)\n", "| Model | Standard | Original card | Calibrated card | Configuration chosen "
              "on calibration set | Lines chosen (company, address, date, total) | Valid |", "|---|---|---|---|---|---|---|"]
    for name, s in result["secondary"].items():
        if name == "comparisons":
            continue
        chosen = s["chosen lines"] or {}
        lines.append(f"| {name} | {percent(s['test']['standard'])} | {percent(s['test']['base'])} | "
                     f"{percent(s['test']['calibrated'])} | {s['configuration chosen']} | "
                     + ", ".join(str(chosen.get(f, '–')) for f in ("company", "address", "date", "total"))
                     + f" | {percent(s['valid output'])} |")
    lines += ["\nLine 0 is the original card line; the wordings are in `src/trustdoc/calib/method.py`.\n",
              "## Secondary comparisons (95% intervals, no claim)\n"]
    lines += [f"- {k}: {described(v)}" for k, v in result["secondary"]["comparisons"].items()]
    lines.append("\n## Per field on the test set (standard / original card / calibrated card)\n")
    for name, s in result["secondary"].items():
        if name == "comparisons":
            continue
        cells = [f"{f} {percent(v['standard'])} / {percent(v['base'])} / {percent(v['calibrated'])}"
                 for f, v in s["by field"].items()]
        lines.append(f"- {name}: " + "; ".join(cells))
    lines.append("\n## Calibration checks\n")
    for name, s in result["secondary"].items():
        if name == "comparisons" or not s["chosen lines"]:
            continue
        agreement = s["agreement with smaller calibration sets"] or {}
        lines.append(f"- {name}: calibrated card {percent(s['calibrated card on calibration set'])}% on the calibration "
                     f"set against a per-field estimate of {percent(s['per-field estimate'])}%; same card chosen with "
                     + ", ".join(f"{n} documents {percent(v['same card'])}%" for n, v in agreement.items()) + ".")
    lines += ["\n## Data\n", "```", json.dumps(summary, indent=1), "```",
              "\nLimitations: one source whose conventions were inspected before; candidates written after seeing "
              "earlier errors; no human label check; one trained model family.\n"]
    return "\n".join(lines)


def report(rows, root, config, destination):
    result = analyse(rows, root, config)
    summary_path = root / "data/summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.is_file() else {}
    (root / "report.json").write_text(json.dumps(result, indent=1, default=str))
    Path(destination).mkdir(parents=True, exist_ok=True)
    target = Path(destination) / "calib-study.md"
    target.write_text(markdown(result, summary))
    print(f"verdict: {result['verdict']}; written {target}")
    return result
