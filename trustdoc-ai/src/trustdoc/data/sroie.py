"""Streaming SROIE input, with separate runtime and supervisor views."""

import hashlib
import io
from pathlib import Path

from PIL import Image, ImageOps
import pyarrow.parquet as pq

from trustdoc.schema import SROIE_FIELDS, normalize


def image_rgb(data):
    with Image.open(io.BytesIO(data), formats=["PNG", "JPEG"]) as image:
        if not (32 <= min(image.size) and image.width * image.height <= 80_000_000):
            raise ValueError("image dimensions outside receipt preprocessing bounds")
        return ImageOps.exif_transpose(image).convert("RGB")


def dhash(image):
    grid = list(image.convert("L").resize((9, 8), Image.Resampling.LANCZOS).getdata())
    bits = 0
    for row in range(8):
        for col in range(8):
            index = row * 9 + col
            bits = bits * 2 + (grid[index] < grid[index + 1])
    return f"{bits:016x}"


def training_rows(paths, *, batch_size=8, include_annotations=False):
    columns = ["key", "image"]
    if include_annotations:
        columns += ["entities"]
    for path in paths:
        if not Path(path).name.startswith("train-"):
            raise ValueError("development loader accepts only official training shards")
        for batch in pq.ParquetFile(path).iter_batches(batch_size=batch_size, columns=columns):
            for row in batch.to_pylist():
                key = row["key"]
                if not isinstance(key, str) or not key or len(key) > 256:
                    raise ValueError("missing or malformed source document key")
                data = row["image"]["bytes"]
                yield key, data, row.get("entities")


def inspect_document(document_id, data, entities):
    if not isinstance(entities, dict) or set(entities) != set(SROIE_FIELDS):
        raise ValueError(f"{document_id}: unexpected SROIE annotation schema")
    if any(v is not None and not isinstance(v, str) for v in entities.values()):
        raise ValueError(f"{document_id}: non-string SROIE annotation")
    labels = {field: value if value and value.strip() else None for field, value in entities.items()}
    row = {
        "document_id": document_id, "dataset": "sroie", "official_split": "train",
        "image_hash": hashlib.sha256(data).hexdigest(),
        "annotation_available": {field: labels[field] is not None for field in SROIE_FIELDS},
        "inclusion_status": "included", "exclusion_reason": None,
    }
    try:
        image = image_rgb(data)
    except (OSError, ValueError, Image.DecompressionBombError):
        row.update(inclusion_status="excluded", exclusion_reason="invalid_image")
    else:
        row.update(width=image.width, height=image.height, perceptual_hash=dhash(image))
    if row["inclusion_status"] == "included" and not any(row["annotation_available"].values()):
        row.update(inclusion_status="excluded", exclusion_reason="no_known_fields")
    return row, labels, normalize("company", labels["company"])[0]
