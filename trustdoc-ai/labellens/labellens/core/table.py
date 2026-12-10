"""The LabelLens input table: one row per (item, field, model) answer, with two label sets.

Required columns: item_id, field, model, answer, label_set_A, label_set_B.
Optional: group (for example the source dataset), answer_logprob, label_a_logprob, label_b_logprob,
label_set_A_alternatives, label_set_B_alternatives (alternatives separated by " || ").
"""

import csv
from dataclasses import dataclass, field as dataclass_field
import io

from labellens.core.normalise import canon

REQUIRED = ("item_id", "field", "model", "answer", "label_set_A", "label_set_B")
OPTIONAL = ("group", "answer_logprob", "label_a_logprob", "label_b_logprob",
            "label_set_A_alternatives", "label_set_B_alternatives")
SEPARATOR = " || "


class TableError(ValueError):
    """The uploaded table cannot be used; the message says why in plain words."""


@dataclass
class Item:
    """One field of one item (document) with both labels and every model's answer."""

    item_id: str
    field: str
    group: str
    label_a: str | None
    label_b: str | None
    alt_a: list = dataclass_field(default_factory=list)
    alt_b: list = dataclass_field(default_factory=list)
    answers: dict = dataclass_field(default_factory=dict)
    answer_lp: dict = dataclass_field(default_factory=dict)
    label_a_lp: dict = dataclass_field(default_factory=dict)
    label_b_lp: dict = dataclass_field(default_factory=dict)

    @property
    def key(self):
        return (self.item_id, self.field)

    def norm(self, value):
        return canon(self.field, value)

    def labels_agree(self):
        a, b = self.norm(self.label_a), self.norm(self.label_b)
        return a is not None and a == b

    def right(self, model, which):
        """Answer equals label set A (or B) after normalisation, alternatives included."""
        value = self.norm(self.answers.get(model))
        if value is None:
            return False
        labels = [self.label_a, *self.alt_a] if which == "A" else [self.label_b, *self.alt_b]
        return any(value == self.norm(label) for label in labels if label is not None)


@dataclass
class Table:
    items: list
    models: list
    has_logprobs: bool
    warnings: list

    @property
    def groups(self):
        return sorted({i.group for i in self.items})


def _float(text):
    text = (text or "").strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError as error:
        raise TableError(f"not a number in a log-probability column: {text!r}") from error


def _text(text):
    text = (text or "").strip()
    return text or None


def read(source):
    """Parse CSV text, bytes, a path or a file object into a Table. Raises TableError with a plain message."""
    if isinstance(source, bytes):
        source = source.decode("utf-8-sig")
    if isinstance(source, str) and "\n" not in source and source.lower().endswith(".csv"):
        with open(source, encoding="utf-8-sig", newline="") as stream:
            return read(stream.read())
    stream = io.StringIO(source) if isinstance(source, str) else source
    reader = csv.DictReader(stream)
    if not reader.fieldnames:
        raise TableError("the file is empty")
    missing = [c for c in REQUIRED if c not in reader.fieldnames]
    if missing:
        raise TableError("missing column(s): " + ", ".join(missing) + ". Required: " + ", ".join(REQUIRED))
    items, models, warnings = {}, [], []
    logprob_columns = all(c in reader.fieldnames for c in ("answer_logprob", "label_a_logprob", "label_b_logprob"))
    for number, row in enumerate(reader, 2):
        item_id, field, model = (row.get(c, "").strip() for c in ("item_id", "field", "model"))
        if not item_id or not field or not model:
            raise TableError(f"row {number}: item_id, field and model must not be empty")
        key = (item_id, field)
        label_a, label_b = _text(row["label_set_A"]), _text(row["label_set_B"])
        if key not in items:
            items[key] = Item(item_id, field, _text(row.get("group")) or "all", label_a, label_b,
                              [a for a in (row.get("label_set_A_alternatives") or "").split(SEPARATOR) if a.strip()],
                              [b for b in (row.get("label_set_B_alternatives") or "").split(SEPARATOR) if b.strip()])
        item = items[key]
        if (item.label_a, item.label_b) != (label_a, label_b):
            raise TableError(f"row {number}: the labels of {item_id}/{field} differ between rows")
        if model in item.answers:
            raise TableError(f"row {number}: model {model} answers {item_id}/{field} twice")
        if model not in models:
            models.append(model)
        item.answers[model] = _text(row["answer"])
        if logprob_columns:
            item.answer_lp[model] = _float(row.get("answer_logprob"))
            item.label_a_lp[model] = _float(row.get("label_a_logprob"))
            item.label_b_lp[model] = _float(row.get("label_b_logprob"))
    if not items:
        raise TableError("the file has a header but no rows")
    rows = list(items.values())
    complete = [i for i in rows if len(i.answers) == len(models)]
    if len(complete) < len(rows):
        warnings.append(f"{len(rows) - len(complete)} field(s) lack an answer from some model; a missing answer "
                        "counts as wrong")
    labelled = [i for i in rows if i.label_a is not None or i.label_b is not None]
    if len(labelled) < len(rows):
        warnings.append(f"{len(rows) - len(labelled)} field(s) have no label in either set and are left out")
    one_sided = sum(1 for i in labelled if i.label_a is None or i.label_b is None)
    if one_sided:
        warnings.append(f"{one_sided} field(s) have an empty label in one set; no answer can match the empty label")
    has_logprobs = logprob_columns and any(v is not None for i in labelled for v in i.label_a_lp.values())
    if not has_logprobs:
        warnings.append("no log-probability columns: the anomaly score uses model consensus only")
    return Table(labelled, models, has_logprobs, warnings)


def write(items, models, stream):
    """Write items back in the input format (used for exports and the synthetic example)."""
    writer = csv.writer(stream)
    writer.writerow(REQUIRED + OPTIONAL)
    for i in items:
        for m in models:
            writer.writerow([i.item_id, i.field, m, i.answers.get(m) or "", i.label_a or "", i.label_b or "",
                             i.group, _fmt(i.answer_lp.get(m)), _fmt(i.label_a_lp.get(m)), _fmt(i.label_b_lp.get(m)),
                             SEPARATOR.join(i.alt_a), SEPARATOR.join(i.alt_b)])


def _fmt(value):
    return "" if value is None else f"{value:.6f}"
