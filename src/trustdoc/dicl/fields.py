"""Field normalisation. The same rule is applied to labels, shown values and predictions."""

from decimal import Decimal
import re
import unicodedata

from trustdoc.amounts import parse_amount

FIELDS = ("company", "date", "address", "total")
SCHEMA = {
    "cord": ("total",), "sroie": FIELDS, "synth": FIELDS, "fatura": ("date", "total"),
    "wildreceipt": FIELDS, "coru": ("company", "date", "total"),
}
DESCRIPTIONS = {
    "company": "the name of the business that issued the document",
    "date": "the transaction or invoice date, as printed (not a due date)",
    "address": "the address of the business, as printed, joined into one line",
    "total": "the final amount payable (not the subtotal, tax, cash paid or change)",
}
MONTHS = {name: number for number, name in enumerate(
    "jan feb mar apr may jun jul aug sep oct nov dec".split(), 1)}
CURRENCY = re.compile(r"(?i)(?<![a-z])(?:idr|rp|rm|myr|usd|eur|gbp|egp|le|sar|aed|sr)(?![a-z])\.?"
                      r"|ج\s?\.\s?م\.?|جنيها?|ريال|[$€£¥￥₩:*]")
DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹٫٬", "01234567890123456789.,")


def compact(value):
    """Case, spacing and punctuation do not distinguish names or addresses."""
    text = unicodedata.normalize("NFKC", value).casefold()
    return "".join(c for c in text if c.isalnum())


def amount(value, dataset):
    text = unicodedata.normalize("NFKC", value).translate(DIGITS).strip()
    if dataset == "cord":
        parsed = parse_amount(text, "cord-id-mixed")
        if parsed.canonical is not None:
            return parsed.canonical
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
    """The printed number groups, month names as numbers; day and month are never swapped."""
    text = unicodedata.normalize("NFKC", value).translate(DIGITS).casefold()
    month = r"(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*"
    if m := re.search(rf"(\d{{1,2}})[\s\-/.']*{month}[\s\-/.,']*(\d{{2,4}})", text):
        return f"{int(m[1])}-{MONTHS[m[2]]}-{int(m[3])}"
    if m := re.search(rf"{month}[\s\-/.']*(\d{{1,2}})[\s\-/.,']+(\d{{2,4}})", text):
        return f"{int(m[2])}-{MONTHS[m[1]]}-{int(m[3])}"
    if m := re.search(r"(\d{1,4})\s*[/.\-]\s*(\d{1,2})\s*[/.\-]\s*(\d{1,4})", text):
        return f"{int(m[1])}-{int(m[2])}-{int(m[3])}"
    return "text:" + compact(value)


def canon(field, value, dataset):
    if value is None or not str(value).strip():
        return None
    value = str(value)
    if field == "total":
        return amount(value, dataset)
    if field == "date":
        return date(value)
    return compact(value) or None
