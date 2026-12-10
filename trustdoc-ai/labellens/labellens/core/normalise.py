"""Field normalisation and agreement (pure Python).

Same rules as the paper (trustdoc.dicl.fields.canon, without the CORD-specific amount parser): case, spacing and
punctuation do not distinguish names; amounts compare as numbers; dates compare by their printed number groups
(day and month are never swapped).
"""

from decimal import Decimal
import re
import unicodedata

MONTHS = {name: number for number, name in enumerate("jan feb mar apr may jun jul aug sep oct nov dec".split(), 1)}
CURRENCY = re.compile(r"(?i)(?<![a-z])(?:idr|rp|rm|myr|usd|eur|gbp|egp|le|sar|aed|sr)(?![a-z])\.?"
                      r"|ج\s?\.\s?م\.?|جنيها?|ريال|[$€£¥￥₩:*]")
DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹٫٬", "01234567890123456789.,")
AMOUNT_FIELDS = {"total", "amount", "subtotal", "tax"}
DATE_FIELDS = {"date"}


def compact(value):
    text = unicodedata.normalize("NFKC", value).casefold()
    return "".join(c for c in text if c.isalnum())


def amount(value):
    text = unicodedata.normalize("NFKC", value).translate(DIGITS).strip()
    digits = CURRENCY.sub("", text).replace(" ", "").strip(".,-=")
    if not re.fullmatch(r"\d+(?:[.,]\d+)*", digits):
        return "text:" + compact(value)
    parts = re.split(r"[.,]", digits)
    if len(parts) > 1 and len(parts[-1]) <= 2:
        number = Decimal("".join(parts[:-1]) + "." + parts[-1])
    else:
        number = Decimal("".join(parts))
    plain = format(number, "f")
    return plain.rstrip("0").rstrip(".") if "." in plain else plain


def date(value):
    text = unicodedata.normalize("NFKC", value).translate(DIGITS).casefold()
    month = r"(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*"
    if m := re.search(rf"(\d{{1,2}})[\s\-/.']*{month}[\s\-/.,']*(\d{{2,4}})", text):
        return f"{int(m[1])}-{MONTHS[m[2]]}-{int(m[3])}"
    if m := re.search(rf"{month}[\s\-/.']*(\d{{1,2}})[\s\-/.,']+(\d{{2,4}})", text):
        return f"{int(m[2])}-{MONTHS[m[1]]}-{int(m[3])}"
    if m := re.search(r"(\d{1,4})\s*[/.\-]\s*(\d{1,2})\s*[/.\-]\s*(\d{1,4})", text):
        return f"{int(m[1])}-{int(m[2])}-{int(m[3])}"
    return "text:" + compact(value)


def canon(field, value):
    """Normalised form of a value, or None for an empty value."""
    if value is None or not str(value).strip():
        return None
    value = str(value)
    kind = field.lower()
    if kind in AMOUNT_FIELDS:
        return amount(value)
    if kind in DATE_FIELDS:
        return date(value)
    return compact(value) or None


def levenshtein(a, b):
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (x != y)))
        previous = current
    return previous[-1]


def distance(a, b):
    """Normalised Levenshtein distance of two normalised strings (0 = equal, 1 = nothing shared)."""
    if not a and not b:
        return 0.0
    return levenshtein(a, b) / max(len(a), len(b))


def agree(a, b, tolerance=0.1):
    """Two normalised values agree when their normalised edit distance is at most ``tolerance``."""
    return a is not None and b is not None and distance(a, b) <= tolerance
