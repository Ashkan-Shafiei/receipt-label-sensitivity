"""Manifest of the conventions study. CPU only; runs inside the GPU job so pages use the GPU node's fonts.

Real training, regression and choosing documents are the previous study's rows. Fresh documents continue the
previous study's fixed order after the documents it used, and skip near-duplicates of anything used before.
"""

from collections import Counter
import io
import json
import os
from pathlib import Path
import tarfile
import zipfile

from PIL import Image, ImageOps

from trustdoc.conv import pages, rules
from trustdoc.dicl import data as dicl_data
from trustdoc.dicl.fields import FIELDS, SCHEMA, canon
from trustdoc.pipeline import correctness
from trustdoc.storage import atomic_bytes, file_hash, identity, write_json

REAL_TRAIN = ("cord", "sroie", "fatura")


def run_root(project):
    return Path(project) / "runs" / os.environ.get("TD_CONV_RUN", "conv")


def manifest_path(project):
    return run_root(project) / "data/manifest.jsonl"


def load(project):
    return [json.loads(line) for line in manifest_path(project).read_text().splitlines()]


def previous(project):
    path = Path(project) / "runs/dicl/data/manifest.jsonl"
    correctness(path.is_file(), "the previous study's manifest is missing")
    return [json.loads(line) for line in path.read_text().splitlines()]


def stored(root, name, payload, resize):
    path = root / "images" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if resize:
        image = ImageOps.exif_transpose(Image.open(io.BytesIO(payload))).convert("RGB")
        scale = (dicl_data.PIXEL_LIMIT / (image.width * image.height)) ** 0.5
        if scale < 1:
            image = image.resize((int(image.width * scale), int(image.height * scale)), Image.Resampling.LANCZOS)
        buffer = io.BytesIO()
        image.save(buffer, "JPEG", quality=92)
        payload = buffer.getvalue()
    atomic_bytes(path, payload)
    return path


def real_row(key, dataset, role, path, fields):
    fields = {f: v for f, v in fields.items() if canon(f, v, dataset) is not None}
    if not fields:
        return None
    image = dicl_data.load_image(path)
    return {"id": f"{dataset}/{key}", "dataset": dataset, "split": "fresh", "role": role, "image": str(path),
            "fields": fields, "schema": [f for f in SCHEMA[dataset] if f in fields], "synthetic": False,
            "sha": file_hash(path), "dhash": dicl_data.difference_hash(image)}


class Fresh:
    """Take documents in order until ``count`` usable, unseen, non-duplicate ones are found."""

    def __init__(self, root, used, count):
        self.root, self.used, self.count = root, used, count
        self.rows, self.skipped = [], Counter()

    def offer(self, row):
        if row is None:
            self.skipped["no usable label"] += 1
            return
        if any(dicl_data.near(row, other) for other in self.used + self.rows):
            self.skipped["near-duplicate of a document used before"] += 1
            return
        self.rows.append(row)

    @property
    def full(self):
        return len(self.rows) >= self.count


def wildreceipt(project, root, old, count):
    used = [r for r in old if r["dataset"] == "wildreceipt"]
    known = {r["id"] for r in used}
    fresh = Fresh(root, used, count)
    with tarfile.open(Path(project) / "runs/dicl/downloads/wildreceipt.tar") as bundle:
        members = {m.name: m for m in bundle.getmembers() if m.isfile()}
        lines = bundle.extractfile(members["wildreceipt/train.txt"]).read().decode().splitlines()
        items = sorted((json.loads(line) for line in lines), key=lambda r: identity(["dicl-wild", r["file_name"]]))
        for item in items:
            key = Path(item["file_name"]).stem
            if fresh.full:
                break
            if f"wildreceipt/{key}" in known:
                continue
            picture = bundle.extractfile(members[f"wildreceipt/{item['file_name']}"]).read()
            path = stored(root, f"wildreceipt/{key}.jpg", picture, resize=True)
            fresh.offer(real_row(key, "wildreceipt", "fresh", path, dicl_data.wild_fields(item["annotations"])))
    return fresh


def coru(project, root, old, count):
    used = [r for r in old if r["dataset"] == "coru"]
    known = {r["id"] for r in used}
    fresh = Fresh(root, used, count)
    with zipfile.ZipFile(Path(project) / "runs/dicl/downloads/coru-qa.zip") as bundle:
        names = sorted(n for n in bundle.namelist() if n.endswith(".json") and not n.startswith("__"))
        for name in dicl_data.ordered(names, "dicl-coru"):
            key = Path(name).stem
            if fresh.full:
                break
            if f"coru/{key}" in known:
                continue
            try:
                fields, _ = dicl_data.coru_fields(json.loads(bundle.read(name)))
                picture = bundle.read(name[:-5] + ".jpg")
            except (ValueError, KeyError):
                fresh.skipped["unreadable"] += 1
                continue
            if "total" not in fields:
                fresh.skipped["no total"] += 1
                continue
            path = stored(root, f"coru/{key}.jpg", picture, resize=True)
            fresh.offer(real_row(key, "coru", "fresh", path, fields))
    return fresh


def synthetic(root, role, seed, layout):
    data = pages.content(seed, layout)
    image, printed = pages.render(data, seed)
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    path = stored(root, f"synth/{seed:06d}.png", buffer.getvalue(), resize=False)
    values = pages.option_values(data)
    row = {"id": f"synth/{seed:06d}", "dataset": "synth", "split": role, "role": role, "image": str(path),
           "fields": {f: values[f][rules.DEFAULT[f]] for f in FIELDS}, "schema": list(FIELDS), "synthetic": True,
           "seed": seed, "layout": layout, "values": values, "printed": printed, "sha": file_hash(path)}
    if role != "train":
        requests = rules.evaluation_requests(values, rules.seeded("evaluation", seed))
        for request in requests.values():
            convention = request["convention"]
            request["rules"] = rules.texts(convention)
            request["values"] = {f: values[f][convention[f]] for f in FIELDS}
            request["switch"] = rules.switches(values, convention)
        row["requests"] = requests
    return row


def check(rows, old):
    ids = [r["id"] for r in rows]
    correctness(len(ids) == len(set(ids)), "duplicate document identifiers")
    training = [r for r in rows if r["role"] == "train"]
    correctness(all(r["dataset"] in (*REAL_TRAIN, "synth") for r in training), "a held-out dataset entered training")
    held = {r["sha"] for r in rows if r["role"] != "train" and r["dataset"] != "synth"}
    correctness(not held & {r["sha"] for r in training}, "a held-out image is also a training image")
    earlier = {r["id"] for r in old}
    for row in rows:
        if row["role"] == "fresh":
            correctness(row["id"] not in earlier, f"{row['id']}: fresh document was used before")
        if row["dataset"] != "synth":
            continue
        text = " | ".join(row["printed"])
        values = row["values"]
        printed = [values["company"]["printed"], values["company"]["legal"], values["address"]["street"],
                   values["address"]["city"], values["date"]["printed"], *values["total"].values()]
        for value in printed:
            correctness(value in text, f"{row['id']}: {value!r} is not printed on the page")
        for name, request in row.get("requests", {}).items():
            correctness(request["switch"], f"{row['id']}: {name} request needs no change from the default")
            for field in request["novel_fields"]:
                correctness(field in request["switch"], f"{row['id']}: novel {field} does not change the answer")


def prepare(project, counts, limit=None):
    if limit:
        counts = {k: min(v, limit) for k, v in counts.items()}
    root = run_root(project) / "data"
    old = previous(project)
    rows = []
    for row in old:
        role = ("train" if row["split"] == "train" and row["dataset"] in REAL_TRAIN else
                "regression" if row["split"] in ("development", "replication") and row["dataset"] in ("cord", "sroie")
                else "choosing" if row["split"] == "pool" and row["dataset"] in ("wildreceipt", "coru") else None)
        if role:
            rows.append({k: row[k] for k in ("id", "dataset", "split", "image", "fields", "sha", "dhash")}
                        | {"role": role, "synthetic": row["synthetic"],
                           "schema": [f for f in SCHEMA[row["dataset"]] if f in row["fields"]]})
    if limit:
        rows = [r for r in rows if identity(["conv-smoke", r["id"]]) < "2"]
    plan = (("train", 0, counts["single_pages"], pages.TRAIN_LAYOUTS),
            ("synth-dev", 200_000, counts["synth_dev"], pages.TRAIN_LAYOUTS),
            ("synth-eval", 300_000, counts["synth_eval"], pages.EVAL_LAYOUTS))
    for role, offset, count, layouts in plan:
        for number in range(count):
            seed = offset + number
            rows.append(synthetic(root, role, seed, layouts[seed % len(layouts)]))
    skipped = {}
    for name, loader, count in (("wildreceipt", wildreceipt, counts["wild_fresh"]),
                                ("coru", coru, counts["coru_fresh"])):
        fresh = loader(project, root, old, count)
        rows += fresh.rows
        skipped[name] = dict(fresh.skipped)
    check(rows, old)
    summary = {"documents": {f"{d}/{r}": n for (d, r), n in sorted(Counter(
                   (row["dataset"], row["role"]) for row in rows).items())},
               "skipped": skipped,
               "switch_fields": {name: dict(Counter(f for r in rows if r.get("requests")
                                                    for f in r["requests"][name]["switch"]))
                                 for name in ("trained", "novel")},
               "novel_fields": dict(Counter(f for r in rows if r.get("requests")
                                            for f in r["requests"]["novel"]["novel_fields"]))}
    atomic_bytes(manifest_path(project), "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode())
    write_json(run_root(project) / "data/summary.json", summary)
    return rows, summary
