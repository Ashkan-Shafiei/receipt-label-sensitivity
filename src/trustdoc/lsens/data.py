"""Inputs of the LSENS GPU jobs: the B1 non-twin sample and the D3 company set. CPU only."""

import io
import json
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from trustdoc.dicl.demos import request
from trustdoc.dicl.fields import DESCRIPTIONS, canon
from trustdoc.styles.describe import kind

FIELDS = ("company", "date", "total")


def run_root(project):
    return Path(project) / "runs/lsens"


def selected_twins(project):
    path = Path(project) / "runs/styles/data/twins.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()]


def nontwin_candidates(project):
    """ReceiptBench shop receipts that matched no public image and carry all three ReceiptBench fields, sorted by key."""
    from trustdoc.vex.data import RECEIPT_TYPES, receipt_labels

    project = Path(project)
    twins = {json.loads(line)["rb_id"] for line in (project / "runs/styles/twins/twins.jsonl").read_text().splitlines()}
    labels = zipfile.ZipFile(project / "runs/rb/downloads/ReceiptBench_json_v1.zip")
    out = []
    for name in sorted(labels.namelist()):
        if not (name.startswith("ReceiptBench_json_v1/") and name.endswith(".json")):
            continue
        key = name.split("/")[-1][:-5]
        if key.split("_")[1] not in RECEIPT_TYPES or f"receiptbench/{key}" in twins:
            continue
        record = json.loads(labels.read(name).decode("utf-8-sig"))
        parsed = receipt_labels(record)
        if not parsed or any(f not in parsed[0] for f in FIELDS):
            continue
        out.append({"rb_id": f"receiptbench/{key}", "rb_fields": parsed[0], "rb_alternatives": parsed[1],
                    "currency": record.get("std_curr") or "", "type": key.split("_")[1]})
    return out


def prepare_b1(project, count, seed):
    """Draw the non-twin sample (seed fixed in the protocol), store resized images exactly as for the twins."""
    from trustdoc.conv.build import stored

    # Absolute paths: the GPU job runs from an archived copy of the code, not from the project folder.
    project = Path(project).resolve()
    root = run_root(project) / "data"
    candidates = nontwin_candidates(project)
    order = np.random.default_rng(seed).permutation(len(candidates))
    images = zipfile.ZipFile(project / "runs/rb/downloads/ReceiptBench_image_v1.zip")
    pictures = {n.split("/")[-1].rsplit(".", 1)[0]: n for n in images.namelist()
                if n.startswith("ReceiptBench_image_v1/") and not n.endswith("/")}
    chosen, unreadable = [], []
    for index in order:
        if len(chosen) == count:
            break
        row = candidates[int(index)]
        key = row["rb_id"].split("/")[-1]
        try:
            payload = images.read(pictures[key])
            original = ImageOps.exif_transpose(Image.open(io.BytesIO(payload)))
            pixels = original.width * original.height
        except (KeyError, UnidentifiedImageError, OSError):
            unreadable.append(row["rb_id"])
            continue
        path = stored(root, f"nontwins/{key}.jpg", payload, resize=True)
        chosen.append({**row, "image": str(path), "schema": list(FIELDS), "original_pixels": pixels})
    root.mkdir(parents=True, exist_ok=True)
    (root / "nontwins.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in chosen))
    summary = {"candidates": len(candidates), "drawn": len(chosen), "unreadable skipped": unreadable, "seed": seed}
    (root / "nontwins-summary.json").write_text(json.dumps(summary, indent=1))
    return chosen, summary


def d3_twins(twins):
    """Selected twins whose two company labels differ and one contains the other (identical names excluded)."""
    return [t for t in twins if "company" in t["shared"]
            and canon("company", t["source_fields"]["company"], t["source"])
            != canon("company", t["rb_fields"]["company"], "receiptbench")
            and kind("company", t["source_fields"]["company"], t["rb_fields"]["company"], t["source"])
            == "one name contains the other"]


def d3_turn(description):
    """The STYLES user turn for the company field only, with the company description replaced (protocol D3)."""
    chat = request(["company"], [])
    text = chat[1]["content"][1]["text"]
    if text.count(DESCRIPTIONS["company"]) != 1:
        raise ValueError("the company description must occur exactly once in the request")
    return chat[0]["content"][0]["text"] + "\n\n" + text.replace(DESCRIPTIONS["company"], description)
