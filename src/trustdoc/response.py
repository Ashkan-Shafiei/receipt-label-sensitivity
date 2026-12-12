"""Response contract for repaired extraction: classify every failure, keep what is usable.

The request (``trustdoc.prompting``) and the response schema are separate. A
response is *valid* when it is one JSON object with exactly the requested keys,
each a non-empty string or null, produced without truncation or copying. A
JSON number is recovered to its printed digits and recorded. An invalid
response still keeps well-typed requested fields: one bad key never erases the
others.
"""

from dataclasses import dataclass
import json
import re

from trustdoc.schema import normalize as receipt_normalize

PLACEHOLDERS = {"COMPANY_NAME", "DOCUMENT_DATE", "ADDRESS", "AMOUNT", "TEXT_LINE"}
REQUEST_MARKERS = ("requested_fields", "other_document_examples", "current_document_ocr", "response_format")
EXAMPLE_MARKERS = ("reference_rank", "Other receipt", "TEXT_LINE", '"layout"', "external_example")
MAX_VALUE = 2048


@dataclass(frozen=True)
class Response:
    raw: str
    values: dict
    normalized: dict
    semantic_validity: dict
    field_status: dict
    failures: tuple
    recoveries: tuple

    @property
    def valid(self):
        return not self.failures

    @property
    def strict_valid(self):
        return not self.failures and not self.recoveries


def sroie_normalizer(field, value):
    return receipt_normalize(field, value)


def amount_normalizer(profile):
    """Normalizer for single-amount datasets under a declared locale profile."""
    from trustdoc.amounts import parse_amount

    def normalize(field, value):
        parsed = parse_amount(value, profile)
        return (parsed.canonical, True) if parsed.canonical is not None else (None, False)

    return normalize


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate key")
        result[key] = value
    return result


def _decode(text):
    """Return ``(object, recoveries)``; numbers stay as the digits the model printed."""
    recoveries = []
    text = text.strip()
    # Generation stops at the closing brace, so a fence the model opened is often never closed.
    fence = re.fullmatch(r"```(?:json)?[ \t]*\r?\n(.*?)(?:\r?\n?```)?", text, flags=re.S | re.I)
    if fence:
        text = fence[1].strip()
        recoveries.append("markdown_fence")
    numbers = []

    def number(token):
        numbers.append(token)
        return _Number(token)

    value = json.loads(text, object_pairs_hook=_unique, parse_float=number, parse_int=number,
                       parse_constant=lambda token: (_ for _ in ()).throw(ValueError(token)))
    return value, recoveries


class _Number(str):
    """A JSON number carried as its source text."""


def read_response(raw, fields, *, normalizer=sroie_normalizer, truncated=False):
    empty = dict.fromkeys(fields)
    status = dict.fromkeys(fields, "absent")

    def finish(failures, recoveries=(), values=empty, field_status=status):
        normalized, semantic = {}, {}
        for field in fields:
            if values[field] is None:
                normalized[field], semantic[field] = None, True
            else:
                normalized[field], semantic[field] = normalizer(field, values[field])
        return Response(raw, dict(values), normalized, semantic, dict(field_status),
                        tuple(dict.fromkeys(failures)), tuple(dict.fromkeys(recoveries)))

    if not raw.strip():
        return finish(["empty"])
    copied = ([] if not any(m in raw for m in REQUEST_MARKERS) else ["prompt_copy"]) + (
        [] if not any(m in raw for m in EXAMPLE_MARKERS) else ["example_copy"])
    if truncated:
        return finish(["truncated", *copied])
    try:
        document, recoveries = _decode(raw)
    except ValueError:
        return finish([*copied, "malformed_json"])
    if not isinstance(document, dict):
        return finish([*copied, "not_object"])
    failures = list(copied)
    if set(fields) - set(document):
        failures.append("missing_field")
    if set(document) - set(fields):
        failures.append("extra_field")
    values, field_status = dict(empty), dict(status)
    for field in fields:
        if field not in document:
            continue
        value = document[field]
        if value is None:
            field_status[field] = "null"
            continue
        if isinstance(value, _Number):
            recoveries.append("number_to_string")
            value = str(value)
        if not isinstance(value, str) or not value.strip() or len(value) > MAX_VALUE:
            field_status[field] = "invalid_type"
            failures.append("invalid_type")
        elif value.strip() in PLACEHOLDERS:
            field_status[field] = "placeholder"
            failures.append("placeholder_value")
        else:
            field_status[field] = "ok"
            values[field] = value
    return finish(failures, recoveries, values, field_status)


def with_fallback(candidate, base):
    """Field-level fallback: unusable augmented fields reuse the image-only value."""
    fields = list(candidate.values)
    unusable = [f for f in fields
                if candidate.field_status[f] in {"absent", "invalid_type", "placeholder"}
                or not candidate.semantic_validity[f]]
    return {
        "values": {f: (base if f in unusable else candidate).values[f] for f in fields},
        "normalized": {f: (base if f in unusable else candidate).normalized[f] for f in fields},
        "fallback_fields": unusable,
    }
