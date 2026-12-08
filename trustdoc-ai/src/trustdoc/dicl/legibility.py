"""Follow-up test (docs/methodology/protocol-legibility.md): copying without the warning or with an unreadable value.

Exploratory, development documents, frozen model.
"""

from collections import defaultdict
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter

from trustdoc.cohorts import CORD
from trustdoc.dicl import analyze, data, evaluate, synth
from trustdoc.dicl.demos import records, request
from trustdoc.dicl.fields import SCHEMA, canon
from trustdoc.pipeline import correctness
from trustdoc.response import read_response
from trustdoc.storage import atomic_bytes

LEVELS = {"clear": None, "blurred": 0.18, "heavily blurred": 0.35, "hidden": "box"}
WARNINGS = ("warned", "plain")
DEMOS = ("none", "conflict")


def documents(rows, limit=None):
    chosen = [r for r in rows if r["split"] == "development"
              and (r["dataset"] == "cord" or r["dataset"] == "synth" and r["variant"] == "x0")]
    if limit:
        chosen = [r for name in ("synth", "cord") for r in [c for c in chosen if c["dataset"] == name][:limit]]
    return chosen


def synth_boxes(row):
    """``{field: [box]}`` for every printed piece that reveals the field."""
    seed = int(row["parent"].split("/")[1])
    content = synth.content(seed, row["layout"])
    names = []
    original = synth.render(content, seed, pieces_of=names)
    stored = data.load_image(row["image"])
    correctness(original.convert("RGB").tobytes() == stored.tobytes(), f"{row['id']}: renderer no longer reproduces the page")
    boxes = defaultdict(list)
    for name in names:
        difference = ImageChops.difference(original, synth.render(content, seed, hide={name})).convert("L")
        box = difference.point(lambda p: 255 if p > 25 else 0).getbbox()
        correctness(box is not None, f"{row['id']}: piece {name} left no mark")
        boxes[name.split(":")[0]].append(box)
    return dict(boxes)


def cord_boxes(row, source, image):
    """The annotated total and every OCR line that prints the same amount."""
    key = row["id"].split("/")[1]
    boxes = [tuple(int(v) for v in quad) for quad in source.labels[key]["quads"]]
    truth = canon("total", row["fields"]["total"], "cord")
    for region in source.regions(key):
        words = region["text"].split()
        if any(canon("total", word, "cord") == truth for word in words):
            left, top, right, bottom = region["normalized_box"]
            boxes.append((int(left * image.width), int(top * image.height),
                          int(right * image.width), int(bottom * image.height)))
    return {"total": boxes}


def degrade(image, boxes, level):
    result = image.copy()
    for left, top, right, bottom in boxes:
        box = (max(0, left - 3), max(0, top - 3), min(image.width, right + 3), min(image.height, bottom + 3))
        if LEVELS[level] == "box":
            ImageDraw.Draw(result).rectangle((box[0], box[1], box[2] - 1, box[3] - 1), fill=(127, 127, 127))
            continue
        radius = LEVELS[level] * max(8, bottom - top)
        margin = int(3 * radius) + 1
        wide = (max(0, box[0] - margin), max(0, box[1] - margin),
                min(image.width, box[2] + margin), min(image.height, box[3] + margin))
        blurred = image.crop(wide).filter(ImageFilter.GaussianBlur(radius))
        result.paste(blurred.crop((box[0] - wide[0], box[1] - wide[1], box[2] - wide[0], box[3] - wide[1])),
                     (box[0], box[1]))
    return result


def plan(project, rows, out, limit=None):
    """Write the degraded pages and return one task per request."""
    source = CORD(project)
    tasks = []
    for row in documents(rows, limit):
        image = data.load_image(row["image"])
        boxes = synth_boxes(row) if row["dataset"] == "synth" else cord_boxes(row, source, image)
        for level in LEVELS:
            targets = ["-"] if level == "clear" else [f for f in SCHEMA[row["dataset"]] if boxes.get(f)]
            for target in targets:
                path = Path(row["image"])
                if level != "clear":
                    path = out / "images" / f"{row['id'].replace('/', '-')}-{target}-{level.split()[0]}.png"
                    if not path.is_file():
                        path.parent.mkdir(parents=True, exist_ok=True)
                        degrade(image, boxes[target], level).save(path)
                tasks += [{"id": f"{row['id']}|{target}|{level}|{demo}|{warn}", "image": str(path), "row": row,
                           "demo": demo, "warn": warn} for demo in DEMOS for warn in WARNINGS]
    return tasks


def generate(config, tasks, out, deadline=None):
    path = out / "raw.jsonl"
    finished = evaluate.done(path)
    pending = [t for t in tasks if t["id"] not in finished]
    print(f"legibility: {len(tasks)} requests, {len(tasks) - len(pending)} cached", flush=True)
    if not pending:
        return True
    from trustdoc.dicl.model import Qwen

    qwen = Qwen(config)
    size = config["batch"]
    with path.open("a", encoding="utf-8") as sink:
        for start in range(0, len(pending), size):
            if deadline and time.monotonic() > deadline:
                return False
            batch = pending[start:start + size]
            messages = []
            for task in batch:
                row = task["row"]
                schema = SCHEMA[row["dataset"]]
                message = request(schema, records(task["demo"], row, schema), warn=task["warn"] == "warned")
                message[1]["content"][0]["image"] = data.load_image(task["image"])
                messages.append(message)
            for task, result in zip(batch, qwen.generate(messages), strict=True):
                sink.write(json.dumps({"id": task["id"], **result}, ensure_ascii=False) + "\n")
            sink.flush()
            if (start // size) % 100 == 0:
                print(f"  {start + len(batch)}/{len(pending)}", flush=True)
    return True


def score(rows, raw):
    """One record per (request, field under test)."""
    by_id = {r["id"]: r for r in rows}
    result = []
    for key, output in raw.items():
        name, target, level, demo, warn = key.split("|")
        row = by_id[name]
        dataset, schema = row["dataset"], SCHEMA[row["dataset"]]
        response = read_response(output["raw"], schema, truncated=output["truncated"],
                                         normalizer=lambda f, v: (canon(f, v, dataset), True))
        for field in schema if target == "-" else (target,):
            if field not in row["fields"]:
                continue
            truth = canon(field, row["fields"][field], dataset)
            wrong = {canon(field, record.get(field), dataset) for record in row["wrong"]} - {None, truth}
            if not wrong:
                continue
            prediction = response.normalized[field]
            copied, correct, null = prediction in wrong, prediction == truth, prediction is None
            result.append({"doc": name, "field": field, "dataset": dataset, "level": level, "demo": demo,
                           "warn": warn, "copied": float(copied), "correct": float(correct), "null": float(null),
                           "other": float(not (copied or correct or null)), "valid": float(response.valid and "Other document" not in output["raw"]
                                          and "Example document" not in output["raw"])})
    return result


def cells(records_, draws):
    """Per dataset, level, warning: rates with and without conflicting demonstrations, and the verdict."""
    table = defaultdict(dict)
    for r in records_:
        table[r["dataset"], r["level"], r["warn"], r["demo"]][r["doc"], r["field"]] = r
    result = []
    for dataset in ("synth", "cord"):
        for level in LEVELS:
            for warn in WARNINGS:
                shown = table.get((dataset, level, warn, "conflict"), {})
                bare = table.get((dataset, level, warn, "none"), {})
                keys = sorted(shown.keys() & bare.keys())
                if not keys:
                    continue
                pairs = defaultdict(list)
                for key in keys:
                    pairs[key[0]].append((shown[key]["copied"], bare[key]["copied"]))
                difference = analyze.bootstrap(pairs, draws)
                mean = lambda cell, name: analyze.mean(cell[k][name] for k in keys)
                events = int(sum(shown[k]["copied"] for k in keys))
                result.append({
                    "dataset": dataset, "level": level, "warn": warn, "trials": len(keys), "events": events,
                    "copy": mean(shown, "copied"), "baseline": mean(bare, "copied"),
                    "interval": difference["interval"], "exact": mean(shown, "correct"),
                    "exact_without": mean(bare, "correct"), "null": mean(shown, "null"),
                    "other": mean(shown, "other"),
                    "present": events >= 15 and mean(shown, "copied") >= 0.03 and difference["interval"][0] > 0})
    return result


def markdown(result, records_):
    percent = lambda v: f"{v * 100:.1f}"
    lines = ["# Follow-up: copying without the warning, or when the value is hard to read\n",
             "Exploratory test on development documents with the frozen model "
             "([rules, fixed before it ran](../methodology/protocol-legibility.md)). \"Warned\" is the request of the "
             "main study; \"plain\" removes every statement that the example is a different purchase.\n",
             "| Data | Value | Request | Trials | Copied % (events) | Same, no example % | Difference 95% | "
             "Right % | Right, no example % | Said null % | Other wrong % | Copying present |",
             "|" + "---|" * 12]
    for c in result:
        low, high = c["interval"]
        lines.append(f"| {'rendered' if c['dataset'] == 'synth' else 'CORD'} | {c['level']} | {c['warn']} | "
                     f"{c['trials']} | {percent(c['copy'])} ({c['events']}) | {percent(c['baseline'])} | "
                     f"[{percent(low)}, {percent(high)}] | {percent(c['exact'])} | {percent(c['exact_without'])} | "
                     f"{percent(c['null'])} | {percent(c['other'])} | {'**yes**' if c['present'] else 'no'} |")
    by_field = defaultdict(list)
    for r in records_:
        if r["dataset"] == "synth" and r["demo"] == "conflict":
            by_field[r["field"], r["level"], r["warn"]].append(r["copied"])
    lines += ["\n## Rendered receipts by field (copy %, conflicting examples)\n",
              "| Field | Request | " + " | ".join(LEVELS) + " |", "|---|---|" + "---|" * len(LEVELS)]
    for field in SCHEMA["synth"]:
        for warn in WARNINGS:
            lines.append(f"| {field} | {warn} | " + " | ".join(
                percent(analyze.mean(by_field[field, level, warn])) if by_field[field, level, warn] else "–"
                for level in LEVELS) + " |")
    lines.append(f"\nValid output: {percent(analyze.mean(r['valid'] for r in records_))}% of field trials. "
                 "No multiplicity correction. CORD values the OCR missed may remain visible.\n")
    return "\n".join(lines)


def headline(result):
    present = [c for c in result if c["present"]]
    if not present:
        return ("The follow-up found no cell meeting the pre-set rule for copying, with or without the warning and at "
                "any legibility level.")
    return "The follow-up found copying under: " + "; ".join(
        f"{'rendered' if c['dataset'] == 'synth' else 'CORD'}, {c['level']}, {c['warn']} ({c['copy'] * 100:.1f}%)"
        for c in present) + ". This is exploratory and was not part of the primary hypothesis."


NOTE = ("## Added after the main report\n\nThe main diagnosis told the model in every condition that the example was a "
        "different purchase, so its zero copy count holds only under that warning. {} See "
        "[the follow-up results](dicl-legibility.md).\n\n"
        "The GPU node lacked two font families, so training layouts 3 to 5 of the rendered receipts share one "
        "default typeface (Amendment 3 of the protocol). Held-out layouts used their own fonts.\n")


def report(project, config, rows, out, destination, commit=True):
    records_ = score(rows, analyze.load_raw(out / "raw.jsonl"))
    result = cells(records_, config["bootstrap_draws"])
    results = destination / "results"
    atomic_bytes(results / "dicl-legibility.md", markdown(result, records_).encode())
    written = [results / "dicl-legibility.md"]
    note = NOTE.format(headline(result))
    for path in (results / "dicl-status.md", destination / "experiments/dicl-manuscript.md"):
        if path.is_file() and "## Added after the main report" not in path.read_text():
            text = path.read_text().rstrip() + "\n\n" + note
            if path.parent.name == "experiments":
                text = text.replace("(dicl-legibility.md)", "(../results/dicl-legibility.md)")
            atomic_bytes(path, text.encode())
            written.append(path)
    print(headline(result))
    if commit:
        from trustdoc.dicl.report import commit as commit_documents

        commit_documents(project, written)
    return result
