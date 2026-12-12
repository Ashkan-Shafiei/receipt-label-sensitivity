"""Receipt cohorts fixed by the protocol of an earlier study. Labels stay out of inference inputs."""

from functools import cached_property
import os
from pathlib import Path

from trustdoc.experiment import load_ocr
from trustdoc.retrieval import BM25
from trustdoc.storage import identity, read_json

DUPLICATE_THRESHOLD = 4
SELECTION_SIZE = 40
CORD_CONFIRMATION = 200


def smoke_limit():
    """Documents per cohort in an end-to-end smoke run (0 otherwise).

    A smoke run never shows a confirmation document to a model: confirmation is
    redirected to development documents.
    """
    return int(os.environ.get("TD_SMOKE_LIMIT", 0))


def hash_order(keys):
    return sorted(keys, key=lambda key: identity(["recovery-select", key]))


class SROIE:
    """Official SROIE training shard with the original experimental splits."""

    def __init__(self, project):
        runs = Path(project) / "runs"
        self.prepare = runs / "odin-phase1-20261206-r2/stages/prepare"
        self.ocr_root = runs / "odin-phase1-20261206-r2/stages/ocr"
        self.docs = read_json(self.prepare / "runtime.json")
        self.entries = read_json(self.ocr_root / "ocr-manifest.json")
        self.extra_ocr = Path(project) / "runs/recovery-data/sroie-ocr"

    @cached_property
    def labels(self):
        return read_json(self.prepare / "supervision.json")

    def split(self, name):
        return sorted(k for k, row in self.docs.items() if row["experimental_split"] == name)

    def cohort(self, name):
        limit = smoke_limit()
        if limit and name == "confirmation":
            name = "development"
        if name == "selection":
            keys = hash_order(self.split("gate_train"))[:SELECTION_SIZE]
        else:
            keys = self.split({"confirmation": "calibration"}.get(name, name))
        return keys[:limit] if limit and name != "reference" else keys

    def image(self, key):
        return self.prepare / self.docs[key]["image_path"]

    def regions(self, key):
        if key in self.entries:
            return load_ocr(self.ocr_root, self.entries, key)["regions"]
        return read_json(self.extra_ocr / f"{identity(key)}.json")["regions"]

    def index(self):
        keys = self.split("reference")
        references = read_json(self.ocr_root / "reference-labels.json")
        return BM25({k: self.docs[k] for k in keys}, {k: self.regions(k) for k in keys},
                    {k: references[k] for k in keys}, DUPLICATE_THRESHOLD)


class CORD:
    """CORD training and validation shards prepared by ``scripts/recovery/prepare_cord.py``."""

    def __init__(self, project):
        self.root = Path(project) / "runs/recovery-data/cord"
        self.docs = read_json(self.root / "index.json")
        pilot = Path(project) / "runs/odin-cveg3-cord-20261207/stages/v3_cord_prepare/cord-prepared.json"
        self.pilot_references = set(read_json(pilot)["pools"]["train"])

    @cached_property
    def labels(self):
        """``{key: {"raw": annotated total or None, "canonical": ..., "quads": [...]}}``."""
        return read_json(self.root / "labels.json")

    def _train_order(self):
        usable = [k for k, row in self.docs.items() if row["split"] == "train" and row["usable"]]
        return hash_order(usable)

    def cohort(self, name):
        limit = smoke_limit()
        if limit and name != "reference":
            name = "development" if name == "confirmation" else name
            return self._cohort(name)[:limit]
        return self._cohort(name)

    def _cohort(self, name):
        if name == "development":
            return sorted(k for k, row in self.docs.items() if row["split"] == "validation")
        ordered = self._train_order()
        selection = ordered[:SELECTION_SIZE]
        rest = [k for k in ordered[SELECTION_SIZE:] if k not in self.pilot_references]
        confirmation = rest[:CORD_CONFIRMATION]
        if name == "selection":
            return selection
        if name == "confirmation":
            return confirmation
        if name == "reference":
            held = set(selection) | set(confirmation)
            return sorted(k for k in ordered if k not in held)
        raise ValueError(f"unknown CORD cohort {name}")

    def image(self, key):
        return self.root / "images" / f"{key}.bytes"

    def regions(self, key):
        return read_json(self.root / "ocr" / f"{key}.json")["regions"]

    def index(self):
        keys = self.cohort("reference")
        docs = {k: {**self.docs[k], "document_id": k, "experimental_split": "reference"} for k in keys}
        return BM25(docs, {k: self.regions(k) for k in keys}, {k: {"total": self.labels[k]["raw"]} for k in keys},
                    DUPLICATE_THRESHOLD)

    def query(self, key):
        return {**self.docs[key], "document_id": key, "experimental_split": "query"}
