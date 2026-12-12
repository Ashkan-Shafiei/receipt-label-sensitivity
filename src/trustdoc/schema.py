"""Versioned extraction schema and separate semantic normalization."""

import json
import re
import unicodedata
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from typing import Annotated

from pydantic import ConfigDict, StringConstraints, ValidationError, create_model

SCHEMA_VERSION = "receipt-v1"
SROIE_FIELDS = ("company", "date", "address", "total")
CORD_FIELDS = ("total_amount",)
AMOUNTS = {"total", "total_amount"}
VALUE = Annotated[str, StringConstraints(min_length=1, max_length=2048)] | None
SCHEMAS = {
    fields: create_model(
        name, __config__=ConfigDict(extra="forbid", strict=True),
        **{field: (VALUE, ...) for field in fields},
    )
    for fields, name in [(SROIE_FIELDS, "SROIEExtraction"), (CORD_FIELDS, "CORDExtraction")]
}


def normalize(field, value, dataset="sroie"):
    """Return canonical text and an explicit semantic-validity flag."""
    if value is None:
        return None, True
    value = " ".join(unicodedata.normalize("NFKC", value).split())
    if not value:
        return None, False
    if field in AMOUNTS:
        amount = re.sub(r"^(?P<sign>-?)(?:MYR|RM|IDR|RP\.?|\$)\s*", r"\g<sign>", value, flags=re.I)
        if dataset == "cord":
            pattern, thousands, decimal = r"-?(?:\d+|\d{1,3}(?:\.\d{3})+)(?:,\d{1,2})?", ".", ","
        else:
            pattern, thousands, decimal = r"-?(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d+)?", ",", "."
        if not re.fullmatch(pattern, amount, re.ASCII):
            return value.casefold(), False
        number = Decimal(amount.replace(thousands, "").replace(decimal, "."))
        plain = format(number, "f")
        return (plain.rstrip("0").rstrip(".") if "." in plain else plain) if number else "0", True
    if field == "date":
        iso = r"\d{4}-\d{2}-\d{2}"
        if re.fullmatch(iso, value):
            formats = ("%Y-%m-%d",)
        elif match := re.fullmatch(r"(\d{1,2})([/.-])(\d{1,2})\2(\d{2}|\d{4})", value):
            day, separator, month, year = match.groups()
            if len(year) != 4 or int(day) <= 12 and int(month) <= 12 and day != month:
                return value.casefold(), False
            formats = (f"%d{separator}%m{separator}%Y",)
        else:
            formats = ("%d %b %Y", "%d %B %Y", "%d-%b-%Y")
        for fmt in formats:
            try:
                return datetime.strptime(value, fmt).date().isoformat(), True
            except ValueError:
                continue
        return value.casefold(), False
    return value.casefold(), True


def unique_keys(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def reject_constant(token):
    raise ValueError(f"non-JSON constant {token}")


@dataclass(frozen=True)
class Prediction:
    raw: str
    values: dict
    normalized: dict
    semantic_validity: dict
    status: str
    schema_valid: bool
    raw_schema_valid: bool
    recovery: str | None
    truncated: bool


def parse(raw, *, dataset="sroie", truncated=False):
    fields = SROIE_FIELDS if dataset == "sroie" else CORD_FIELDS
    missing = dict.fromkeys(fields)
    if truncated or not raw.strip():
        return Prediction(raw, missing, missing, {}, "truncated" if truncated else "missing",
                          False, False, None, truncated)
    fence = re.fullmatch(r"```(?:json)?[ \t]*\r?\n(.*?)\r?\n```", raw.strip(), flags=re.S | re.I)
    recovery = "markdown_fence" if fence else None
    try:
        obj = json.loads(fence[1] if fence else raw, object_pairs_hook=unique_keys,
                         parse_constant=reject_constant)
    except ValueError:
        return Prediction(raw, missing, missing, {}, "syntax-invalid", False, False, recovery, False)
    try:
        values = SCHEMAS[fields].model_validate(obj).model_dump()
    except ValidationError:
        return Prediction(raw, missing, missing, {}, "schema-invalid", False, False, recovery, False)
    normalized, valid = {}, {}
    for field, value in values.items():
        normalized[field], valid[field] = normalize(field, value, dataset)
    status = "semantic-invalid" if not all(valid.values()) else "recovered" if recovery else "valid"
    return Prediction(raw, values, normalized, valid, status, True, recovery is None, recovery, False)
