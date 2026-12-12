"""Per-field records: correctness, risk signals and costs, from the passes' raw answers."""

from datetime import date as calendar_date
import json
import math
import re

from trustdoc.dicl.analyze import load_raw
from trustdoc.dicl.arithmetic import check
from trustdoc.dicl.fields import canon
from trustdoc.response import read_response
from trustdoc.vex.infer import AMOUNTS, PASSES

PRIMARY = ("total", "date")


def calendar(value):
    """Every calendar date a printed date could mean (day-month and month-day readings)."""
    parsed = canon("date", value, "receiptbench") if value else None
    if not parsed or parsed.startswith("text:"):
        return set()
    a, b, c = (int(p) for p in parsed.split("-"))
    options = [(a, b, c)] if a >= 1000 else [(c, b, a), (c, a, b)]
    result = set()
    for year, month, day in options:
        year += 2000 if year < 100 else 0
        try:
            result.add(calendar_date(year, month, day))
        except ValueError:
            continue
    return result


def correct(row, field, value, lenient=False):
    if value is None:
        return 0.0
    dataset = row["dataset"]
    predicted = canon(field, value, dataset)
    truths = [row["fields"][field], *(row["alternatives"].get(field) or [])]
    if any(predicted == canon(field, t, dataset) for t in truths):
        return 1.0
    if lenient and field == "date" and row["alternatives"].get("date_calendar"):
        try:
            wanted = calendar_date.fromisoformat(row["alternatives"]["date_calendar"][:10])
        except ValueError:
            return 0.0
        return float(wanted in calendar(value))
    return 0.0


def parse(output, names, dataset):
    return read_response(output["raw"], names, truncated=output["truncated"],
                         normalizer=lambda f, v: (canon("total" if f in AMOUNTS else f, v, dataset), True))


def value_span(raw, field, value):
    """Character span of ``value`` after ``"field":`` in the raw answer, or None."""
    if value is None:
        return None
    match = re.search(rf'"{re.escape(field)}"\s*:\s*"', raw)
    if not match:
        return None
    start = raw.find(value, match.end() - 1)
    return (start, start + len(value)) if start >= 0 else None


def probabilities(output, field, value):
    """Mean and minimum log-probability of the value's tokens; whole answer if the value cannot be located."""
    logprobs, ends = output.get("logprobs") or [], output.get("ends") or []
    if not logprobs:
        return None, None, False
    span = value_span(output["raw"], field, value)
    if span is None:
        return sum(logprobs) / len(logprobs), min(logprobs), False
    chosen, begin = [], 0
    for logprob, end in zip(logprobs, ends):
        if end > span[0] and begin < span[1]:
            chosen.append(logprob)
        begin = end
    if not chosen:
        return sum(logprobs) / len(logprobs), min(logprobs), False
    return sum(chosen) / len(chosen), min(chosen), True


def records(rows, root):
    """One record per (document, labelled field), joining every available pass."""
    raw = {name: load_raw(root / "raw" / f"{name}.jsonl") for name in PASSES}
    result = []
    for row in rows:
        dataset, key = row["dataset"], row["id"]
        small = raw["small"].get(f"{key}|small")
        if small is None:
            continue
        names = row["schema"]
        first = parse(small, names, dataset)
        amounts = raw["amounts"].get(f"{key}|amounts")
        arithmetic = None
        if amounts is not None:
            parsed = parse(amounts, list(AMOUNTS), dataset)
            total = first.values.get("total")
            values = {f: parsed.normalized.get(f) for f in AMOUNTS}
            values["total"] = canon("total", str(total), dataset) if total is not None else None
            arithmetic = check(values)
        sample = raw["sample"].get(f"{key}|sample")
        samples = []
        if sample is not None:
            samples = [parse({"raw": text, "truncated": False}, names, dataset) for text in sample["samples"]]
        sharp = raw["sharp"].get(f"{key}|sharp")
        sharp_parsed = parse(sharp, names, dataset) if sharp is not None else None
        large = raw["large"].get(f"{key}|large")
        large_parsed = parse(large, names, dataset) if large is not None else None
        for field in names:
            if field not in row["fields"]:
                continue
            value = first.values.get(field)
            value = None if value is None else str(value)
            mean_lp, min_lp, located = probabilities(small, field, value)
            norm = canon(field, value, dataset) if value is not None else None
            record = {"doc": key, "dataset": dataset, "role": row["role"], "field": field,
                      "currency": row.get("currency", ""), "value": value,
                      "correct": correct(row, field, value), "lenient": correct(row, field, value, lenient=True),
                      "valid": float(first.valid), "missing": float(value is None),
                      "mean_logprob": mean_lp, "min_logprob": min_lp, "located": located,
                      "arithmetic": arithmetic if field == "total" else None,
                      "seconds": {"small": small.get("seconds")}}
            if samples:
                same = [canon(field, str(s.values.get(field)), dataset) == norm if s.values.get(field) is not None
                        else norm is None for s in samples]
                record["sample_agreement"] = sum(same) / len(same)
                record["seconds"]["sample"] = sample.get("seconds")
            if amounts is not None:
                record["seconds"]["amounts"] = amounts.get("seconds")
            if sharp_parsed is not None:
                other = sharp_parsed.values.get(field)
                record["sharp_agreement"] = float((canon(field, str(other), dataset) if other is not None else None)
                                                  == norm)
                record["seconds"]["sharp"] = sharp.get("seconds")
            if large_parsed is not None:
                other = large_parsed.values.get(field)
                other = None if other is None else str(other)
                record["large_value"] = other
                record["large_correct"] = correct(row, field, other)
                record["large_agreement"] = float((canon(field, other, dataset) if other is not None else None) == norm)
                record["seconds"]["large"] = large.get("seconds")
            result.append(record)
    return result


def features(record, kind):
    """Feature vector of one record for a score (F, S, A or V). Missing signals get a fixed fill and a flag."""
    fields = [float(record["field"] == f) for f in ("total", "date", "company")]
    mean_lp = record["mean_logprob"] if record["mean_logprob"] is not None else -5.0
    min_lp = record["min_logprob"] if record["min_logprob"] is not None else -10.0
    if kind == "F":
        state = record.get("arithmetic")
        return fields + [mean_lp, min_lp, math.exp(min_lp), record["missing"], float(state == "consistent"),
                         float(state == "inconsistent")]
    if kind == "S":
        return fields + [record.get("sample_agreement", 0.0)]
    if kind == "A":
        return features(record, "F") + [record.get("sample_agreement", 0.0), record.get("sharp_agreement", 0.0)]
    if kind == "V":
        return fields + [record.get("large_agreement", 0.0)]
    raise ValueError(kind)


def has(record, kind):
    needs = {"F": ("mean_logprob",), "S": ("sample_agreement",), "A": ("sample_agreement", "sharp_agreement"),
             "V": ("large_agreement",)}[kind]
    return all(k in record for k in needs)


def dump(records, path):
    path.write_text("".join(json.dumps(r, ensure_ascii=False, default=str) + "\n" for r in records))
