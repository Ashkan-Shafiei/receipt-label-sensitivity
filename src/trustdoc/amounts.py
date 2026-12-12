"""Exact, versioned monetary normalization for the CVEG 3.0 schemas."""

from dataclasses import dataclass
from decimal import Decimal
import re
import unicodedata

VERSION = "decimal-v3.0"
CURRENCIES = {"rp": "IDR", "idr": "IDR", "rm": "MYR", "myr": "MYR", "usd": "USD", "eur": "EUR",
              "gbp": "GBP", "€": "EUR", "£": "GBP"}
PROFILES = {
    "en": ((",", "."),),
    "id": ((".", ","),),
    # The pinned CORD training release uses both conventions for Indonesian receipts.
    "cord-id-mixed": ((".", ","), (",", ".")),
    "unknown": ((".", ","), (",", ".")),
}


@dataclass(frozen=True)
class Amount:
    raw: object
    canonical: str | None
    status: str
    reason: str | None
    profile: str
    currency: str | None


def parse_amount(raw, profile="unknown"):
    if profile not in PROFILES:
        raise ValueError(f"unknown decimal profile {profile}")
    if raw is None:
        return Amount(raw, None, "absent", None, profile, None)
    if type(raw) not in (str, int):
        return Amount(raw, None, "unsupported", "NON_SCALAR_AMOUNT", profile, None)
    value = unicodedata.normalize("NFKC", str(raw)).strip().replace("−", "-")
    if not value:
        return Amount(raw, None, "absent", "EMPTY_AMOUNT", profile, None)
    match = re.fullmatch(r"(-?)\s*(Rp\.?|IDR|RM|MYR|USD|EUR|GBP|[€£$])?\s*(-?)\s*(\S+)", value, re.I)
    if not match or match[1] and match[3]:
        return Amount(raw, None, "invalid", "INVALID_AMOUNT_SYNTAX", profile, None)
    sign, marker, second_sign, digits = match.groups()
    currency = CURRENCIES.get(marker.casefold().rstrip(".")) if marker else None
    if profile == "cord-id-mixed" and currency not in (None, "IDR"):
        return Amount(raw, None, "unsupported", "CURRENCY_OUTSIDE_PROFILE", profile, currency)
    allowed_scale = 12 if profile == "unknown" else 2
    candidates = set()
    for thousands, decimal in PROFILES[profile]:
        t, d = re.escape(thousands), re.escape(decimal)
        pattern = rf"(?:[0-9]+|[0-9]{{1,3}}(?:{t}[0-9]{{3}})+)(?:{d}[0-9]{{1,{allowed_scale}}})?"
        if len(digits) <= 64 and re.fullmatch(pattern, digits):
            candidates.add(Decimal((sign or second_sign) + digits.replace(thousands, "").replace(decimal, ".")))
    if not candidates:
        return Amount(raw, None, "invalid", "INVALID_AMOUNT_GROUPING", profile, currency)
    if len(candidates) != 1:
        return Amount(raw, None, "ambiguous", "AMBIGUOUS_AMOUNT_LOCALE", profile, currency)
    number = candidates.pop()
    plain = format(number, "f") if number else "0"
    canonical = plain.rstrip("0").rstrip(".") if "." in plain else plain
    return Amount(raw, canonical, "valid", None, profile, currency)
