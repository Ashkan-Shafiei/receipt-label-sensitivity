"""Documents with native labels and style variants taken only from each dataset's own human annotations."""

from collections import Counter, defaultdict
import io
import json
import os
from pathlib import Path
import tarfile
import zipfile

from PIL import Image, ImageOps, UnidentifiedImageError

from trustdoc.conv.build import stored
from trustdoc.dicl.data import wild_fields
from trustdoc.dicl.fields import SCHEMA, canon
from trustdoc.storage import atomic_bytes, identity, write_json
from trustdoc.vex.data import RECEIPT_TYPES, hash_bytes, near_any, receipt_labels

FIELDS = ("company", "address", "date", "total")


def run_root(project):
    return Path(project) / "runs" / os.environ.get("TD_STYLES_RUN", "styles")


def manifest_path(project):
    return run_root(project) / "data/manifest.jsonl"


def load(project):
    return [json.loads(line) for line in manifest_path(project).read_text().splitlines()]


def label_lines(annotations, label):
    """Text lines of one WildReceipt class, top to bottom, words left to right (as ``wild_fields`` joins them)."""
    items = sorted((min(a["box"][1::2]), max(a["box"][1::2]), min(a["box"][0::2]), a["text"])
                   for a in annotations if a["label"] == label)
    lines = []
    for top, bottom, left, text in items:
        if lines and top < lines[-1][0] + 0.5 * (bottom - top):
            lines[-1][1].append((left, text))
        else:
            lines.append((top, [(left, text)]))
    return [" ".join(text for _, text in sorted(words)) for _, words in lines]


def wild_variants(annotations, fields):
    variants = defaultdict(list)
    names = label_lines(annotations, 1)
    if "company" in fields and len(names) > 1:
        variants["company"] += names
    phones = label_lines(annotations, 5)
    if "address" in fields and phones:
        variants["address"].append(fields["address"] + " " + " ".join(phones))
    return dict(variants)


def clean(variants, fields, dataset):
    """Drop variants equal to the native label after normalisation; keep distinct ones."""
    result = {}
    for field, values in variants.items():
        native = canon(field, fields[field], dataset)
        kept, seen = [], {native}
        for value in values:
            key = canon(field, value, dataset)
            if key is not None and key not in seen:
                kept.append(value)
                seen.add(key)
        if kept:
            result[field] = kept
    return result


def wildreceipt(project, root):
    rows = []
    with tarfile.open(Path(project) / "runs/dicl/downloads/wildreceipt.tar") as bundle:
        members = {m.name: m for m in bundle.getmembers() if m.isfile()}
        for line in bundle.extractfile(members["wildreceipt/test.txt"]).read().decode().splitlines():
            item = json.loads(line)
            fields = {f: v for f, v in wild_fields(item["annotations"]).items() if canon(f, v, "wildreceipt")}
            if not fields:
                continue
            key = Path(item["file_name"]).stem
            picture = bundle.extractfile(members[f"wildreceipt/{item['file_name']}"]).read()
            path = stored(root, f"wildreceipt/{key}.jpg", picture, resize=True)
            rows.append({"id": f"wildreceipt/{key}", "dataset": "wildreceipt", "image": str(path),
                         "schema": [f for f in FIELDS if f in fields], "fields": fields,
                         "variants": clean(wild_variants(item["annotations"], fields), fields, "wildreceipt")})
    return rows


def receiptbench(project, root, count):
    project = Path(project)
    known = json.loads((project / "runs/vex/data/known-hashes.json").read_text())
    known = {k: [int(h, 16) for h in v] for k, v in known.items()}
    downloads = project / "runs/rb/downloads"
    labels = zipfile.ZipFile(downloads / "ReceiptBench_json_v1.zip")
    images = zipfile.ZipFile(downloads / "ReceiptBench_image_v1.zip")
    pictures = {n.split("/")[-1].rsplit(".", 1)[0]: n for n in images.namelist()
                if n.startswith("ReceiptBench_image_v1/") and not n.endswith("/")}
    keys = [(n.split("/")[-1][:-5], n) for n in labels.namelist()
            if n.startswith("ReceiptBench_json_v1/") and n.endswith(".json")
            and n.split("/")[-1].split("_")[1] in RECEIPT_TYPES]
    rows, hashes, skipped = [], [], Counter()
    for key, name in sorted(keys, key=lambda k: identity(["styles-rb", k[0]])):
        if len(rows) >= count:
            break
        record = json.loads(labels.read(name).decode("utf-8-sig"))
        parsed = receipt_labels(record)
        if parsed is None or key not in pictures:
            skipped["no usable label or image"] += 1
            continue
        payload = images.read(pictures[key])
        try:
            value = int(hash_bytes(payload), 16)
        except (UnidentifiedImageError, OSError):
            skipped["unreadable image"] += 1
            continue
        if any(near_any(value, h) for h in known.values()) or near_any(value, hashes):
            skipped["near-duplicate of a known image"] += 1
            continue
        fields, alternatives = parsed
        variants = {"total": alternatives.get("total", []), "company": alternatives.get("company", [])}
        if "date" in fields and alternatives.get("date_calendar"):
            variants["date"] = [alternatives["date_calendar"]]
        hashes.append(value)
        path = stored(root, f"receiptbench/{key}.jpg", payload, resize=True)
        rows.append({"id": f"receiptbench/{key}", "dataset": "receiptbench", "image": str(path),
                     "schema": [f for f in FIELDS if f in fields], "fields": fields,
                     "variants": clean({k: v for k, v in variants.items() if k in fields and v}, fields, "receiptbench"),
                     "currency": record.get("std_curr") or ""})
    return rows, dict(skipped)


def controls(project, cord_count):
    rows = [json.loads(line) for line in (Path(project) / "runs/conv/data/manifest.jsonl").read_text().splitlines()]
    chosen = []
    sroie = [r for r in rows if r["dataset"] == "sroie" and r.get("role") == "regression"]
    cord = sorted((r for r in rows if r["dataset"] == "cord" and r.get("role") == "regression"),
                  key=lambda r: identity(["styles-cord", r["id"]]))[:cord_count]
    for r in sroie + cord:
        chosen.append({"id": r["id"], "dataset": r["dataset"], "image": r["image"],
                       "schema": [f for f in SCHEMA[r["dataset"]] if f in r["fields"]], "fields": r["fields"],
                       "variants": {}})
    return chosen


def prepare(project, counts):
    root = run_root(project) / "data"
    rows = wildreceipt(project, root)
    receipts, skipped = receiptbench(project, root, counts["receiptbench"])
    rows += receipts + controls(project, counts["cord"])
    ids = [r["id"] for r in rows]
    assert len(ids) == len(set(ids)), "duplicate document identifiers"
    summary = {"documents": dict(Counter(r["dataset"] for r in rows)),
               "labelled_fields": dict(Counter(f"{r['dataset']}/{f}" for r in rows for f in r["schema"])),
               "fields_with_variants": dict(Counter(f"{r['dataset']}/{f}" for r in rows for f in r["variants"])),
               "receiptbench_skipped": skipped}
    atomic_bytes(manifest_path(project), "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode())
    write_json(run_root(project) / "data/summary.json", summary)
    return rows, summary
