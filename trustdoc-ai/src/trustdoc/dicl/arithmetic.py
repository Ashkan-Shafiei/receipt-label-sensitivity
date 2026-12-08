"""Arithmetic check of the extracted total against the other printed amounts (protocol-guided.md, rule 4)."""

from decimal import Decimal, InvalidOperation

TOLERANCE = Decimal("0.01")
AMOUNTS = ("subtotal", "tax", "cash", "change")


def number(value):
    """A value normalised by ``fields.canon('total', ...)`` as a number, or None."""
    if value is None or value.startswith("text:"):
        return None
    try:
        return Decimal(value)
    except InvalidOperation:
        return None


def check(amounts):
    """``consistent``, ``inconsistent`` or ``uncheckable`` for ``amounts['total']``."""
    total = number(amounts.get("total"))
    if total is None:
        return "uncheckable"
    subtotal, tax, cash, change = (number(amounts.get(name)) for name in AMOUNTS)
    candidates = []
    if cash is not None:
        candidates.append(cash if change is None else cash - abs(change))
    if subtotal is not None:
        candidates.append(subtotal)
        if tax is not None:
            candidates.append(subtotal + tax)
    if not candidates:
        return "uncheckable"
    return "consistent" if any(abs(c - total) <= TOLERANCE for c in candidates) else "inconsistent"


def summary(records):
    """``records``: dicts with ``check`` and ``correct`` for the total. Percentages, or None when undefined."""
    def share(part, whole):
        return 100 * len(part) / len(whole) if whole else None

    checkable = [r for r in records if r["check"] != "uncheckable"]
    flagged = [r for r in records if r["check"] == "inconsistent"]
    wrong = [r for r in records if not r["correct"]]
    consistent = [r for r in records if r["check"] == "consistent"]
    return {"totals": len(records), "checkable": share(checkable, records), "flagged": share(flagged, records),
            "wrong_among_flagged": share([r for r in flagged if not r["correct"]], flagged),
            "wrong_flagged": share([r for r in wrong if r["check"] == "inconsistent"], wrong),
            "right_when_consistent": share([r for r in consistent if r["correct"]], consistent),
            "right_overall": share([r for r in records if r["correct"]], records)}
