"""Calibration and test documents for VEX (docs/methodology/protocol-vex.md). CPU only; runs as its own Slurm job.

Earlier-source documents are reused from earlier manifests. ReceiptBench receipts are kept only if their image is
not a near-duplicate of any image of CORD, SROIE, WildReceipt, CORU or FATURA, nor of another kept receipt.
"""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import io
import json
import os
from pathlib import Path
import tarfile
import zipfile

from PIL import Image, ImageOps

from trustdoc.conv.build import stored
from trustdoc.dicl.data import difference_hash
from trustdoc.dicl.fields import canon
from trustdoc.pipeline import correctness
from trustdoc.storage import atomic_bytes, file_hash, identity, write_json

RECEIPT_TYPES = ("PurchaseTicket", "DiningPurchaseTicket", "DiningTicket")
FIELDS = ("company", "date", "total")
SOURCE_LIMITS = {"wildreceipt": 400, "coru": 300, "sroie": 126, "cord": 200}
NEAR = 4


def run_root(project):
    return Path(project) / "runs" / os.environ.get("TD_VEX_RUN", "vex")


def manifest_path(project):
    return run_root(project) / "data/manifest.jsonl"


def load(project):
    return [json.loads(line) for line in manifest_path(project).read_text().splitlines()]


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def hash_bytes(payload):
    image = ImageOps.exif_transpose(Image.open(io.BytesIO(payload))).convert("RGB")
    return difference_hash(image)


def hash_path(path):
    return hash_bytes(Path(path).read_bytes())


def known_hashes(project, workers):
    """Difference hashes of every image on disk of the five known datasets: ``{dataset: [int]}``."""
    from trustdoc.cohorts import CORD, SROIE

    project = Path(project)
    downloads = project / "runs/dicl/downloads"
    result = {}
    with ProcessPoolExecutor(workers) as pool:
        cord = CORD(project)
        result["cord"] = list(pool.map(hash_path, [cord.image(k) for k in sorted(cord.docs)], chunksize=16))
        sroie = SROIE(project)
        result["sroie"] = list(pool.map(hash_path, [sroie.image(k) for k in sorted(sroie.docs)], chunksize=16))
        with tarfile.open(downloads / "wildreceipt.tar") as bundle:
            payloads = [bundle.extractfile(m).read() for m in bundle.getmembers()
                        if m.isfile() and m.name.lower().endswith((".jpg", ".jpeg", ".png"))]
        result["wildreceipt"] = list(pool.map(hash_bytes, payloads, chunksize=16))
        for name, archive in (("coru", "coru-qa.zip"), ("fatura", "fatura.zip")):
            with zipfile.ZipFile(downloads / archive) as bundle:
                members = [n for n in bundle.namelist() if n.lower().endswith((".jpg", ".jpeg", ".png"))
                           and not n.startswith("__MACOSX")]
                hashes = []
                for start in range(0, len(members), 1000):
                    payloads = [bundle.read(n) for n in members[start:start + 1000]]
                    hashes += list(pool.map(hash_bytes, payloads, chunksize=16))
            result[name] = hashes
    return {name: [int(h, 16) for h in hashes] for name, hashes in result.items()}


def near_any(value, hashes):
    return any((value ^ other).bit_count() <= NEAR for other in hashes)


def source_rows(project):
    """Earlier-source calibration documents, restricted to company, date and total."""
    project = Path(project)
    rows = read_rows(project / "runs/calib/data/manifest.jsonl") + read_rows(project / "runs/conv/data/manifest.jsonl")
    chosen, seen = [], set()
    roles = {"wildreceipt": ("test", "fresh"), "coru": ("fresh", "choosing"), "sroie": ("regression",),
             "cord": ("regression",)}
    for dataset, limit in SOURCE_LIMITS.items():
        pool = [r for r in rows if r["dataset"] == dataset and r.get("role") in roles[dataset] and r["id"] not in seen]
        pool = sorted({r["id"]: r for r in pool}.values(), key=lambda r: identity(["vex-source", r["id"]]))
        for row in pool:
            fields = {f: v for f, v in row["fields"].items() if f in FIELDS}
            if not fields:
                continue
            seen.add(row["id"])
            chosen.append({"id": row["id"], "dataset": dataset, "role": "source-cal", "image": row["image"],
                           "schema": [f for f in FIELDS if f in fields], "fields": fields, "alternatives": {}})
            if sum(1 for r in chosen if r["dataset"] == dataset) >= limit:
                break
    return chosen


def receipt_labels(record):
    """``(fields, alternatives)`` from a ReceiptBench annotation, or None without a usable total."""
    total = str(record.get("orig_total") or "").strip()
    normalised = str(record.get("std_total") or "").strip()
    value = canon("total", normalised, "receiptbench") if normalised else None
    if value is None or value.startswith("text:") or value == "0":
        return None
    if total and canon("total", total, "receiptbench") != value:
        # The printed and the normalised total disagree: the label is ambiguous, so the receipt is not used.
        return None
    fields = {"total": total or normalised}
    alternatives = {"total": [normalised]}
    date = str(record.get("orig_invoice_time") or "").strip()
    if date and canon("date", date, "receiptbench") is not None:
        fields["date"] = date
        alternatives["date_calendar"] = str(record.get("std_invoice_time") or "").strip()
    names = [str(n).strip() for n in record.get("seller_name") or [] if str(n).strip()]
    if names:
        fields["company"] = names[0]
        alternatives["company"] = names[1:]
    return fields, alternatives


def receiptbench(project, root, known, counts):
    downloads = Path(project) / "runs/rb/downloads"
    labels = zipfile.ZipFile(downloads / "ReceiptBench_json_v1.zip")
    images = zipfile.ZipFile(downloads / "ReceiptBench_image_v1.zip")
    pictures = {n.split("/")[-1].rsplit(".", 1)[0]: n for n in images.namelist()
                if n.startswith("ReceiptBench_image_v1/") and not n.endswith("/")}
    keys = []
    for name in labels.namelist():
        key = name.split("/")[-1][:-5]
        if name.startswith("ReceiptBench_json_v1/") and name.endswith(".json") and key.split("_")[1] in RECEIPT_TYPES:
            keys.append((key, name))
    skipped, kept, kept_hashes = Counter(), [], []
    wanted = counts["rb_cal"] + counts["rb_test"]
    everything = [h for hashes in known.values() for h in hashes]
    for key, name in sorted(keys, key=lambda k: identity(["vex-rb", k[0]])):
        if len(kept) >= wanted:
            break
        record = json.loads(labels.read(name).decode("utf-8-sig"))
        parsed = receipt_labels(record)
        if parsed is None:
            skipped["no usable total"] += 1
            continue
        if key not in pictures:
            skipped["image missing"] += 1
            continue
        payload = images.read(pictures[key])
        value = int(hash_bytes(payload), 16)
        overlap = [d for d, hashes in known.items() if near_any(value, hashes)]
        if overlap:
            skipped["near-duplicate of " + "/".join(sorted(overlap))] += 1
            continue
        if near_any(value, kept_hashes):
            skipped["near-duplicate of another ReceiptBench receipt"] += 1
            continue
        fields, alternatives = parsed
        path = stored(root, f"receiptbench/{key}.jpg", payload, resize=True)
        kept_hashes.append(value)
        kept.append({"id": f"receiptbench/{key}", "dataset": "receiptbench", "image": str(path),
                     "role": "rb-cal" if len(kept) < counts["rb_cal"] else "rb-test",
                     "schema": [f for f in FIELDS if f in fields], "fields": fields, "alternatives": alternatives,
                     "type": key.split("_")[1], "currency": record.get("std_curr") or "", "sha": file_hash(path),
                     "dhash": f"{value:016x}"})
    return kept, skipped, len(keys)


def prepare(project, counts, workers=6):
    root = run_root(project) / "data"
    cache = root / "known-hashes.json"
    if cache.is_file():
        known = {k: [int(h, 16) for h in v] for k, v in json.loads(cache.read_text()).items()}
    else:
        known = known_hashes(project, workers)
        write_json(cache, {k: [f"{h:016x}" for h in v] for k, v in known.items()})
    rows = source_rows(project)
    receipts, skipped, candidates = receiptbench(project, root, known, counts)
    rows += receipts
    ids = [r["id"] for r in rows]
    correctness(len(ids) == len(set(ids)), "duplicate document identifiers")
    tests = [r for r in receipts if r["role"] == "rb-test"]
    correctness(len(tests) >= counts["minimum_test"], f"only {len(tests)} clean test receipts (minimum "
                f"{counts['minimum_test']})")
    summary = {"documents": dict(Counter(f"{r['dataset']}/{r['role']}" for r in rows)),
               "labelled_fields": dict(Counter(f"{r['role']}/{f}" for r in rows for f in r["schema"])),
               "known_images_hashed": {k: len(v) for k, v in known.items()},
               "receiptbench_candidates": candidates, "receiptbench_skipped": dict(skipped),
               "receiptbench_currency": dict(Counter(r["currency"] for r in receipts).most_common(10))}
    atomic_bytes(manifest_path(project), "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode())
    write_json(run_root(project) / "data/summary.json", summary)
    return rows, summary
