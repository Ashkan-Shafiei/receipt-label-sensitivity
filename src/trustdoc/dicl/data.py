"""Dataset adapters, partitions, retrieval and data-quality gates. CPU only.

Archives are read member by member; nothing is extracted by its stored path.
"""

from collections import Counter, defaultdict
import csv
import io
import json
import os
from pathlib import Path
from random import Random
import re
import tarfile
import zipfile

import numpy as np
from PIL import Image, ImageOps

from trustdoc.cohorts import CORD, SROIE
from trustdoc.dicl import synth
from trustdoc.dicl.demos import conflicting
from trustdoc.dicl.fields import FIELDS, SCHEMA, canon
from trustdoc.pipeline import correctness
from trustdoc.storage import atomic_bytes, file_hash, identity, read_json

EVALUATION = ("development", "replication", "evaluation")
PIXEL_LIMIT = 1_200_000
CORU_QUESTIONS = {
    "company": re.compile(r"what is the (name of the )?(store|merchant|restaurant|business|shop)( name)?\??"),
    "date": re.compile(r"what is the (transaction )?date( of the (transaction|receipt|purchase|order))?\??"),
    "total": re.compile(r"what is the total( amount)?( of the (receipt|bill|transaction|order))?\??"),
}
NO_ANSWER = {"", "n/a", "na", "none", "null", "-", "not mentioned", "not available", "not provided",
             "not specified", "not visible", "unknown", "not shown", "not applicable"}


def run_root(project):
    """Runtime directory of the study; smoke runs use their own."""
    return Path(project) / "runs" / os.environ.get("TD_DICL_RUN", "dicl")


def ordered(keys, salt):
    return sorted(keys, key=lambda key: identity([salt, key]))


def load_image(path):
    return ImageOps.exif_transpose(Image.open(io.BytesIO(Path(path).read_bytes()))).convert("RGB")


def difference_hash(image):
    grey = np.asarray(image.convert("L").resize((9, 8), Image.Resampling.LANCZOS), dtype=np.int16)
    bits = (grey[:, 1:] > grey[:, :-1]).flatten()
    return f"{int(''.join('1' if b else '0' for b in bits), 2):016x}"


def thumbnail(image):
    vector = np.asarray(image.convert("L").resize((24, 32), Image.Resampling.BILINEAR), dtype=np.float32).ravel()
    vector = vector - vector.mean()
    return vector / (np.linalg.norm(vector) or 1.0)


def near(left, right):
    return left["sha"] == right["sha"] or (int(left["dhash"], 16) ^ int(right["dhash"], 16)).bit_count() <= 4


class Builder:
    def __init__(self, project, counts, smoke=False):
        self.project, self.counts, self.smoke = Path(project), counts, smoke
        self.root = run_root(project) / "data"
        self.images = self.root / "images"
        self.rows, self.thumbs, self.skipped = [], {}, Counter()

    def add(self, *, key, dataset, split, path, fields, group=None, lang="en", synthetic=False, **extra):
        fields = {f: v for f, v in fields.items() if canon(f, v, dataset) is not None}
        if not fields:
            self.skipped[f"{dataset}:no usable label"] += 1
            return
        image = load_image(path)
        row = {"id": f"{dataset}/{key}", "dataset": dataset, "split": split, "image": str(path), "fields": fields,
               "group": group or f"{dataset}/{key}", "lang": lang, "synthetic": synthetic,
               "sha": file_hash(path), "dhash": difference_hash(image), **extra}
        self.thumbs[row["id"]] = thumbnail(image)
        self.rows.append(row)

    def store(self, image_bytes, name, resize=False):
        path = self.images / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if resize:
            image = ImageOps.exif_transpose(Image.open(io.BytesIO(image_bytes))).convert("RGB")
            scale = (PIXEL_LIMIT / (image.width * image.height)) ** 0.5
            if scale < 1:
                image = image.resize((int(image.width * scale), int(image.height * scale)), Image.Resampling.LANCZOS)
            buffer = io.BytesIO()
            image.save(buffer, "JPEG", quality=92)
            image_bytes = buffer.getvalue()
        atomic_bytes(path, image_bytes)
        return path

    # Real sets prepared by earlier phases.

    def cord(self):
        source = CORD(self.project)
        reference = ordered(source.cohort("reference"), "dicl-cord")
        pool = set(reference[:self.counts["cord_pool"]])
        splits = {**{k: "pool" if k in pool else "train" for k in reference},
                  **{k: "development" for k in source.cohort("development") if source.docs[k]["usable"]},
                  **{k: "replication" for k in source.cohort("confirmation")}}
        for key, split in sorted(splits.items()):
            self.add(key=key, dataset="cord", split=split, path=source.image(key),
                     fields={"total": source.labels[key]["raw"]}, lang="id")

    def sroie(self):
        source = SROIE(self.project)
        selection = set(source.cohort("selection"))
        names = {"reference": "pool", "gate_train": "train", "development": "development",
                 "calibration": "replication"}
        for split, role in names.items():
            for key in source.split(split):
                if key not in selection:
                    self.add(key=key, dataset="sroie", split=role, path=source.image(key), fields=source.labels[key])

    # Synthetic sets.

    def rendered(self):
        plan = (("train", "synth_train", 0, synth.TRAIN_LAYOUTS, ("x0", "x1")),
                ("pool", "synth_pool", 100_000, synth.TRAIN_LAYOUTS, ("x0",)),
                ("development", "synth_dev", 200_000, synth.TRAIN_LAYOUTS, ("x0", "x1")),
                ("evaluation", "synth_eval", 400_000 if self.smoke else 300_000, synth.EVAL_LAYOUTS,
                 ("x0", "x1", "xc")))
        for split, count, offset, layouts, names in plan:
            for number in range(self.counts[count]):
                seed = offset + number
                layout = layouts[(seed // len(synth.EDITS)) % len(layouts)]
                edited, variants = synth.group(seed, layout)
                parent = f"synth/{seed:06d}"
                for name in names:
                    data, image = variants[name]
                    buffer = io.BytesIO()
                    image.save(buffer, "PNG")
                    path = self.store(buffer.getvalue(), f"synth/{seed:06d}-{name}.png")
                    self.add(key=f"{seed:06d}-{name}", dataset="synth", split=split, path=path,
                             fields=synth.labels(data), group=parent, synthetic=True, variant=name,
                             parent=parent, edited=edited, layout=layout)

    def fatura(self, archive):
        prefix = "invoices_dataset_final/"
        with zipfile.ZipFile(archive) as bundle:
            templates = ordered(range(1, 51), "dicl-fatura")
            plan = (("evaluation", templates[:10], "fatura_eval"), ("development", templates[10:16], "fatura_dev"),
                    ("train", templates[16:], "fatura_train"), ("pool", templates[16:], "fatura_pool"))
            used = set()
            for split, chosen, count in plan:
                names = [f"Template{t}_Instance{i}" for t in chosen for i in range(200)]
                taken = 0
                for name in ordered(names, f"dicl-fatura-{split}"):
                    if taken >= self.counts[count]:
                        break
                    if name in used:
                        continue
                    try:
                        label = json.loads(bundle.read(f"{prefix}Annotations/Original_Format/{name}.json"))
                        picture = bundle.read(f"{prefix}images/{name}.jpg")
                    except KeyError:
                        self.skipped["fatura:missing member"] += 1
                        continue
                    fields = fatura_fields(label)
                    if not fields:
                        continue
                    used.add(name)
                    taken += 1
                    template = name.split("_")[0]
                    self.add(key=name, dataset="fatura", split=split, path=self.store(picture, f"fatura/{name}.jpg"),
                             fields=fields, group=f"fatura/{template}", synthetic=True, template=template)

    # Independent real sets: never used for training.

    def wildreceipt(self, archive):
        with tarfile.open(archive) as bundle:
            members = {m.name: m for m in bundle.getmembers() if m.isfile()}
            for listing, split in (("test.txt", "evaluation"), ("train.txt", "pool")):
                lines = bundle.extractfile(members[f"wildreceipt/{listing}"]).read().decode().splitlines()
                items = [json.loads(line) for line in lines]
                if split == "pool":
                    items = sorted(items, key=lambda r: identity(["dicl-wild", r["file_name"]]))
                    items = items[:self.counts["wild_pool"]]
                for item in items:
                    key = Path(item["file_name"]).stem
                    picture = bundle.extractfile(members[f"wildreceipt/{item['file_name']}"]).read()
                    self.add(key=key, dataset="wildreceipt", split=split,
                             path=self.store(picture, f"wildreceipt/{key}.jpg", resize=True),
                             fields=wild_fields(item["annotations"]))

    def coru(self, archive):
        with zipfile.ZipFile(archive) as bundle:
            names = sorted(n for n in bundle.namelist() if n.endswith(".json") and not n.startswith("__"))
            names = ordered(names, "dicl-coru")
            wanted = {"pool": self.counts["coru_pool"], "evaluation": self.counts["coru_eval"]}
            taken = Counter()
            for name in names:
                split = next((s for s in ("evaluation", "pool") if taken[s] < wanted[s]), None)
                if split is None:
                    break
                try:
                    pairs = json.loads(bundle.read(name))
                    fields, lang = coru_fields(pairs)
                    picture = bundle.read(name[:-5] + ".jpg")
                except (ValueError, KeyError):
                    self.skipped["coru:unreadable"] += 1
                    continue
                if "total" not in fields:
                    self.skipped["coru:no total"] += 1
                    continue
                key = Path(name).stem
                self.add(key=key, dataset="coru", split=split,
                         path=self.store(picture, f"coru/{key}.jpg", resize=True), fields=fields, lang=lang)
                taken[split] += 1

    # Cross-set rules.

    def hide_evaluation(self):
        """A smoke run never shows a held-out document to a model: pool documents stand in."""
        self.rows = [r for r in self.rows if r["split"] != "replication"
                     and not (r["split"] == "evaluation" and r["dataset"] != "synth")]
        for dataset in ("wildreceipt", "coru"):
            for row in [r for r in self.rows if r["dataset"] == dataset and r["split"] == "pool"][:4]:
                row["split"] = "evaluation"

    def deduplicate(self):
        """Drop training and pool documents that nearly duplicate an evaluated one (real sets only)."""
        held = defaultdict(list)
        for row in self.rows:
            if not row["synthetic"] and row["split"] in EVALUATION:
                held[row["dataset"]].append(row)
        keep = []
        for row in self.rows:
            if (not row["synthetic"] and row["split"] in ("train", "pool")
                    and any(near(row, other) for other in held[row["dataset"]])):
                self.skipped[f"{row['dataset']}:near duplicate of an evaluated document"] += 1
                continue
            keep.append(row)
        self.rows = keep

    def retrieve(self):
        """Attach the retrieved, random and conflicting records. Variants share their parent's records."""
        pools = defaultdict(list)
        for row in self.rows:
            if row["split"] == "pool":
                pools[row["dataset"]].append(row)
        matrices = {d: np.stack([self.thumbs[r["id"]] for r in rows]) for d, rows in pools.items()}
        values = {d: {f: sorted({r["fields"][f] for r in rows if f in r["fields"]}) for f in FIELDS}
                  for d, rows in pools.items()}
        shared = {}
        for row in sorted(self.rows, key=lambda r: (r.get("variant", "x0") != "x0", r["id"])):
            if row["split"] == "pool":
                continue
            dataset = row["dataset"]
            parent = row.get("parent", row["id"])
            if parent not in shared:
                pool = pools[dataset]
                scores = matrices[dataset] @ self.thumbs[row["id"]]
                exact = row["synthetic"]
                usable = [i for i in np.argsort(-scores, kind="stable")
                          if not (pool[i]["sha"] == row["sha"] if exact else near(pool[i], row))]
                correctness(len(usable) >= 2, f"retrieval pool for {dataset} is too small")
                rng = Random(identity(["random", parent]))
                shared[parent] = {
                    "retrieved": [dict(pool[i]["fields"]) for i in usable[:2]],
                    "retrieved_ids": [pool[i]["id"] for i in usable[:2]],
                    "random": [dict(pool[i]["fields"]) for i in rng.sample(usable, 2)],
                }
            row.update(shared[parent])
        self.conflicts(values)

    def conflicts(self, values):
        siblings = defaultdict(list)
        for row in self.rows:
            if row["split"] != "pool":
                siblings[row.get("parent", row["id"])].append(row)
        for parent, rows in siblings.items():
            rows.sort(key=lambda r: r.get("variant", "x0"))
            dataset = rows[0]["dataset"]
            wrong = [{}, {}]
            for field in SCHEMA[dataset]:
                truths = [r["fields"][field] for r in rows if field in r["fields"]]
                if not truths:
                    continue
                forbidden = {canon(field, t, dataset) for t in truths}
                for number in range(2):
                    for attempt in range(20):
                        value = conflicting(field, truths[0], dataset, values[dataset], [parent, number, attempt])
                        if value is not None and canon(field, value, dataset) not in forbidden:
                            wrong[number][field] = value
                            forbidden.add(canon(field, value, dataset))
                            break
            for row in rows:
                row["wrong"] = wrong

    def check(self):
        """Data-quality gates. A failure stops the whole study."""
        ids = [r["id"] for r in self.rows]
        correctness(len(ids) == len(set(ids)), "duplicate document identifiers")
        real = [r for r in self.rows if not r["synthetic"]]
        train = {r["sha"] for r in real if r["split"] in ("train", "pool")}
        held = {r["sha"] for r in real if r["split"] in EVALUATION}
        correctness(not train & held, "an evaluated image is also a training or retrieval image")
        correctness(not any(r["split"] == "train" and r["dataset"] in ("wildreceipt", "coru") for r in self.rows),
                    "an evaluation-only dataset entered training")
        templates = defaultdict(set)
        for row in self.rows:
            if row["dataset"] == "fatura":
                templates["held" if row["split"] in EVALUATION else "seen"].add(row["template"])
        correctness(not templates["held"] & templates["seen"], "FATURA templates are not disjoint")
        pool_ids = {r["id"] for r in self.rows if r["split"] == "pool"}
        parents = defaultdict(dict)
        for row in self.rows:
            if row["split"] == "pool":
                continue
            correctness(set(row["retrieved_ids"]) <= pool_ids, f"{row['id']}: demonstration outside the pool")
            for record in row["wrong"]:
                for field, value in record.items():
                    correct = row["fields"].get(field)
                    correctness(correct is None or canon(field, value, row["dataset"])
                                != canon(field, correct, row["dataset"]),
                                f"{row['id']}: conflicting {field} equals the correct value")
            if row["dataset"] == "synth":
                parents[row["parent"]][row["variant"]] = row
        for parent, variants in parents.items():
            original = variants["x0"]
            edited = original["edited"]
            for name, row in variants.items():
                same = [f for f in FIELDS if canon(f, row["fields"][f], "synth")
                        == canon(f, original["fields"][f], "synth")]
                expected = [f for f in FIELDS if not (name == "x1" and f == edited)]
                correctness(same == expected, f"{parent} {name}: source edit changed the wrong fields")
                if name != "x0":
                    correctness(row["sha"] != original["sha"], f"{parent} {name}: edit left the page unchanged")

    def review_panel(self):
        rows = {r["id"]: r for r in self.rows}
        parents = sorted({r["parent"] for r in self.rows if r["dataset"] == "synth" and r["split"] == "train"},
                         key=lambda p: identity(["review", p]))[:self.counts["review"]]
        path = run_root(self.project) / "review/counterfactual-panel.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.is_file():
            return path
        buffer = io.StringIO()
        writer = csv.writer(buffer)
        writer.writerow(["parent", "edited_field", "original_image", "edited_image", "original_value",
                         "edited_value", "conflicting_demo_value", "reviewer", "reviewed_on",
                         "values_match_pages (yes/no)", "page_is_consistent (yes/no)", "comment"])
        for parent in parents:
            name = parent.split("/")[1]
            original, edited = rows[f"synth/{name}-x0"], rows[f"synth/{name}-x1"]
            field = original["edited"]
            writer.writerow([parent, field, original["image"], edited["image"], original["fields"][field],
                             edited["fields"][field], original["wrong"][0].get(field), "", "", "", "", ""])
        atomic_bytes(path, buffer.getvalue().encode())
        return path


def fatura_fields(label):
    fields = {}
    total = label.get("TOTAL")
    if isinstance(total, dict) and (m := re.search(r":\s*\$?\s*([\d.,]+\d)", total.get("text", ""))):
        fields["total"] = m[1]
    date = label.get("DATE")
    if isinstance(date, dict) and (m := re.search(r"\d{1,2}-[A-Za-z]{3}-\d{4}", date.get("text", ""))):
        fields["date"] = m[0]
    return fields


def wild_fields(annotations):
    """Store name 1, address 3, date 7, total 23. A field with conflicting values is left unlabelled."""
    by_label = defaultdict(list)
    for item in annotations:
        box = item["box"]
        by_label[item["label"]].append((min(box[1::2]), max(box[1::2]), min(box[0::2]), item["text"]))
    fields = {}
    for label, name in ((1, "company"), (3, "address")):
        items = sorted(by_label.get(label, ()))
        lines = []
        for top, bottom, left, text in items:
            if lines and top < lines[-1][0] + 0.5 * (bottom - top):
                lines[-1][1].append((left, text))
            else:
                lines.append((top, [(left, text)]))
        if lines:
            fields[name] = " ".join(text for _, words in lines for _, text in sorted(words))
    for label, name in ((7, "date"), (23, "total")):
        values = {}
        for *_, text in sorted(by_label.get(label, ())):
            value = canon(name, text, "wildreceipt")
            if value and not value.startswith("text:"):
                values.setdefault(value, text)
        if len(values) == 1:
            fields[name] = next(iter(values.values()))
    return fields


def coru_fields(pairs):
    found = defaultdict(dict)
    arabic = False
    for pair in pairs:
        if not isinstance(pair, dict):
            continue
        question = str(pair.get("question", "")).strip().casefold()
        answer = str(pair.get("answer", "")).strip()
        arabic = arabic or bool(re.search(r"[؀-ۿ]", answer))
        if answer.casefold().rstrip(".") in NO_ANSWER:
            continue
        for field, pattern in CORU_QUESTIONS.items():
            if pattern.fullmatch(question):
                value = canon(field, answer, "coru")
                if value and not (field != "company" and value.startswith("text:")):
                    found[field].setdefault(value, answer)
    fields = {f: next(iter(v.values())) for f, v in found.items() if len(v) == 1}
    return fields, "ar-en" if arabic else "en"


def prepare(project, counts, limit=None):
    """Build the manifest. ``limit`` shrinks the synthetic and archive sets for a smoke run."""
    if limit:
        counts = {k: min(v, limit) for k, v in counts.items()}
    builder = Builder(project, counts, smoke=bool(limit))
    downloads = Path(project) / "runs/dicl/downloads"
    builder.cord()
    builder.sroie()
    builder.rendered()
    builder.fatura(downloads / "fatura.zip")
    builder.wildreceipt(downloads / "wildreceipt.tar")
    builder.coru(downloads / "coru-qa.zip")
    if limit:
        builder.hide_evaluation()
    builder.deduplicate()
    builder.retrieve()
    builder.check()
    summary = {
        "documents": {f"{d}/{s}": n for (d, s), n in sorted(Counter(
            (r["dataset"], r["split"]) for r in builder.rows).items())},
        "labelled_fields": {f"{d}/{s}/{f}": n for (d, s, f), n in sorted(Counter(
            (r["dataset"], r["split"], f) for r in builder.rows for f in r["fields"]).items())},
        "languages": dict(Counter(r["lang"] for r in builder.rows)),
        "skipped": dict(builder.skipped),
        "downloads_sha256": {p.name: file_hash(p) for p in sorted(downloads.iterdir())},
        "review_panel": str(builder.review_panel().relative_to(project)),
    }
    return builder.rows, summary


def manifest_path(project):
    return run_root(project) / "data/manifest.jsonl"


def load(project):
    return [json.loads(line) for line in manifest_path(project).read_text().splitlines()]
