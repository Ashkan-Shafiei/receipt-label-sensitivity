"""Rule calibration (docs/methodology/protocol-calibration.md): candidate wordings, requests, choice and scoring."""

from collections import defaultdict
from random import Random

from trustdoc.conv.rules import CARDS
from trustdoc.conv.score import PROCESSORS, process
from trustdoc.dicl.fields import DESCRIPTIONS, canon
from trustdoc.response import read_response

DATASET = "wildreceipt"
# The first candidate of every field is the conventions study's card line. Fixed before the test set was loaded.
CANDIDATES = {
    "company": (
        CARDS[DATASET]["company"],
        DESCRIPTIONS["company"],
        "the business name exactly as printed at the top of the receipt, including any branch name or store number "
        "printed with it",
    ),
    "address": (
        CARDS[DATASET]["address"],
        "the store's address as printed (street, city, state and postcode) joined into one line; leave out phone, "
        "fax, e-mail and website",
        DESCRIPTIONS["address"],
    ),
    "date": (CARDS[DATASET]["date"], DESCRIPTIONS["date"]),
    "total": (
        CARDS[DATASET]["total"],
        DESCRIPTIONS["total"],
        "the total amount charged, after tax, discounts and any tip printed; not the subtotal, tax, amount tendered "
        "or change",
    ),
}


def base_card(schema):
    return {f: CANDIDATES[f][0] for f in schema}


def variants(schema):
    """``(kind, card)`` for every non-first candidate, with only that field's line replaced."""
    base = base_card(schema)
    return [(f"var:{field}:{number}", {**base, field: text})
            for field in schema for number, text in enumerate(CANDIDATES[field]) if number]


def calibration_requests(row):
    """Requests on a calibration document before the choice: standard, base and every single-line variant."""
    schema = row["schema"]
    return [("standard", None), ("base", base_card(schema)), *variants(schema)]


def card_for(choice, schema):
    return {f: CANDIDATES[f][choice[f]] for f in schema}


def records(rows, raw):
    """One record per (request, labelled field)."""
    by_id = {r["id"]: r for r in rows}
    result = []
    for key, output in raw.items():
        name, kind = key.split("|", 1)
        row = by_id.get(name)
        if row is None:
            continue
        schema = row["schema"]
        response = read_response(output["raw"], schema, truncated=output["truncated"],
                                 normalizer=lambda f, v: (canon(f, v, DATASET), True))
        for field in schema:
            truth = canon(field, row["fields"][field], DATASET)
            value = response.values.get(field)
            value = None if value is None else str(value)
            record = {"doc": name, "role": row["role"], "kind": kind, "field": field, "value": value,
                      "correct": float(canon(field, value, DATASET) == truth), "valid": float(response.valid)}
            if kind == "standard":
                record["processed"] = {p: float(canon(field, process(p, value), DATASET) == truth)
                                       for p in PROCESSORS[field]}
            result.append(record)
    return result


def field_scores(chosen, docs=None):
    """``{field: [accuracy of candidate 0, 1, ...]}`` on the calibration set (optionally a subset of documents)."""
    totals = defaultdict(lambda: defaultdict(list))
    for r in chosen:
        if r["role"] != "calibration" or (docs is not None and r["doc"] not in docs):
            continue
        if r["kind"] == "base":
            totals[r["field"]][0].append(r["correct"])
        elif r["kind"].startswith("var:"):
            _, field, number = r["kind"].split(":")
            if field == r["field"]:
                totals[field][int(number)].append(r["correct"])
    return {f: [sum(v[n]) / len(v[n]) if v.get(n) else None for n in range(len(CANDIDATES[f]))]
            for f, v in totals.items()}


def choose(scores):
    """Best candidate per field; ties keep the earlier one (the original line first)."""
    choice = {}
    for field, values in scores.items():
        usable = [(v, -n) for n, v in enumerate(values) if v is not None]
        choice[field] = -max(usable)[1] if usable else 0
    return choice


def agreement(chosen, full_choice, sizes=(10, 20, 50), draws=200, seed=7):
    """How often a smaller calibration set chooses the same lines as the full one."""
    docs = sorted({r["doc"] for r in chosen if r["role"] == "calibration"})
    rng = Random(seed)
    result = {}
    for size in sizes:
        if size >= len(docs):
            continue
        same_card, same_field = 0, defaultdict(int)
        for _ in range(draws):
            choice = choose(field_scores(chosen, set(rng.sample(docs, size))))
            same_card += all(choice.get(f) == c for f, c in full_choice.items())
            for f, c in full_choice.items():
                same_field[f] += choice.get(f) == c
        result[size] = {"same card": same_card / draws, **{f: n / draws for f, n in same_field.items()}}
    return result
