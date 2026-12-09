"""Calibration and test documents. CPU only; runs inside the GPU job."""

from collections import Counter
import json
import os
from pathlib import Path
import tarfile

from trustdoc.conv.build import real_row, stored
from trustdoc.dicl import data as dicl_data
from trustdoc.pipeline import correctness
from trustdoc.storage import atomic_bytes, identity, write_json

MANIFESTS = ("runs/dicl/data/manifest.jsonl", "runs/conv/data/manifest.jsonl")


def run_root(project):
    return Path(project) / "runs" / os.environ.get("TD_CALIB_RUN", "calib")


def manifest_path(project):
    return run_root(project) / "data/manifest.jsonl"


def load(project):
    return [json.loads(line) for line in manifest_path(project).read_text().splitlines()]


def earlier(project):
    rows = []
    for name in MANIFESTS:
        path = Path(project) / name
        correctness(path.is_file(), f"{name} is missing")
        rows += [json.loads(line) for line in path.read_text().splitlines()]
    return rows


def prepare(project, calibration_count, test_count):
    root = run_root(project) / "data"
    old = earlier(project)
    used = [r for r in old if r["dataset"] == "wildreceipt"]
    known = {r["id"] for r in used}
    choosing = [r for r in old if r["dataset"] == "wildreceipt" and r.get("role") == "choosing"]
    choosing = sorted(choosing, key=lambda r: identity(["calibration", r["id"]]))[:calibration_count]
    rows = [{k: r[k] for k in ("id", "dataset", "image", "fields", "schema", "sha", "dhash")} | {"role": "calibration"}
            for r in choosing]
    skipped, test = Counter(), []
    with tarfile.open(Path(project) / "runs/dicl/downloads/wildreceipt.tar") as bundle:
        members = {m.name: m for m in bundle.getmembers() if m.isfile()}
        lines = bundle.extractfile(members["wildreceipt/train.txt"]).read().decode().splitlines()
        items = sorted((json.loads(line) for line in lines), key=lambda r: identity(["dicl-wild", r["file_name"]]))
        for item in items:
            if len(test) >= test_count:
                break
            key = Path(item["file_name"]).stem
            if f"wildreceipt/{key}" in known:
                continue
            picture = bundle.extractfile(members[f"wildreceipt/{item['file_name']}"]).read()
            path = stored(root, f"wildreceipt/{key}.jpg", picture, resize=True)
            row = real_row(key, "wildreceipt", "test", path, dicl_data.wild_fields(item["annotations"]))
            if row is None:
                skipped["no usable label"] += 1
            elif any(dicl_data.near(row, other) for other in used + test):
                skipped["near-duplicate of a document used before"] += 1
            else:
                test.append(row)
    rows += test
    ids = [r["id"] for r in rows]
    correctness(len(ids) == len(set(ids)), "duplicate document identifiers")
    correctness(not {r["id"] for r in test} & known, "a test document was used before")
    correctness(not {r["sha"] for r in test} & {r["sha"] for r in old}, "a test image was used before")
    correctness(len(rows) - len(test) == calibration_count, "the calibration set is incomplete")
    summary = {"documents": dict(Counter(r["role"] for r in rows)),
               "labelled_fields": dict(Counter(f"{r['role']}/{f}" for r in rows for f in r["schema"])),
               "skipped": dict(skipped)}
    atomic_bytes(manifest_path(project), "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode())
    write_json(run_root(project) / "data/summary.json", summary)
    return rows, summary
