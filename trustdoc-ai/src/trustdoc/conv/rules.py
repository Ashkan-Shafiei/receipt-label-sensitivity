"""Labelling rules, their wordings, dataset rule cards and the two kinds of request.

Wordings 0-2 of an option are used in training, wording 3 only in evaluation.
Novel options have a single wording and are never used in training.
Rule cards were written before submission, without looking at any fresh document.
"""

from random import Random

from trustdoc.dicl.demos import PLAIN_SYSTEM, request
from trustdoc.dicl.fields import FIELDS, canon

DEFAULT = {"company": "printed", "address": "full", "date": "printed", "total": "due"}
TRAINED = {"company": ("printed", "legal", "bare"), "address": ("full", "street", "with-phone"),
           "date": ("printed", "iso", "short"), "total": ("due", "bill")}
NOVEL = {"company": "legal-bare", "address": "city", "date": "us", "total": "pre-tax"}
EVALUATION_WORDING = 3

WORDINGS = {
    "company": {
        "printed": (
            "the business name printed at the top of the receipt, exactly as printed there, including any legal "
            "ending such as SDN BHD",
            "the name shown largest at the top of the page, copied as printed (keep an ending like SDN BHD or INC "
            "if it is part of it)",
            "the shop name in the header at the top, as printed, with any company ending it has",
            "the heading name at the very top of the document, written exactly as it appears there, legal ending "
            "included if printed"),
        "legal": (
            "the registered company name from the small company line (the line with a registration number), "
            "without the number; if there is no such line, the name at the top",
            "the legal company name printed next to the registration number, leaving out the number itself; use "
            "the top name only when no registered name is printed",
            "the name of the registered company (the line that shows a company number), without that number; "
            "otherwise the top name",
            "the officially registered business entity: the name printed beside the company registration number, "
            "minus the number; fall back to the header name if none is printed"),
        "bare": (
            "the name at the top without its legal ending (drop SDN BHD, PTY LTD, CO LTD, LTD, INC or PLT)",
            "the top business name with any company-type ending such as SDN BHD, PTY LTD, CO LTD or INC removed",
            "the trading name printed at the top, leaving out legal suffixes like SDN BHD, INC or PTY LTD",
            "the header name stripped of its legal-form suffix (for example SDN BHD, CO LTD, PTY LTD, INC, PLT)"),
        "legal-bare": (
            "the registered company name printed beside the registration number, without the number and without "
            "its legal-form suffix (SDN BHD, PTY LTD, CO LTD, LTD, INC, PLT); if no registered name is printed, "
            "the top name without its suffix",),
    },
    "address": {
        "full": (
            "the business address: street, area, postcode and city joined into one line; leave out the telephone "
            "number",
            "every printed address line (building and street, area, postcode and city) as one line, without the "
            "phone number",
            "the shop's address from street to city, including the postcode, joined into one line; no telephone",
            "the complete postal address of the business on one line, from the street through the postcode and "
            "city, telephone excluded"),
        "street": (
            "only the first address line: the building number and street, nothing after it",
            "just the street line of the address (number and street name), without area, postcode or city",
            "the building number and street only; leave out the rest of the address",
            "solely the opening line of the address, i.e. the house number together with the street"),
        "with-phone": (
            "the full address (street, area, postcode and city) followed by the telephone number, digits only, "
            "without the word TEL",
            "the whole address on one line and then the phone number as printed, without the TEL label",
            "street, area, postcode and city, then the telephone number at the end (no TEL prefix)",
            "the complete address with the business's phone number appended after the city, leaving out the "
            "word TEL"),
        "city": ("only the postcode and the city, nothing else from the address",),
    },
    "date": {
        "printed": (
            "the transaction date exactly as printed",
            "the date of the purchase, copied as it appears on the receipt",
            "the receipt date in the same format as printed",
            "the purchase date, reproduced character for character as the document shows it"),
        "iso": (
            "the transaction date rewritten as YYYY-MM-DD",
            "the purchase date in ISO form: four-digit year, two-digit month, two-digit day, separated by hyphens",
            "the receipt date converted to YYYY-MM-DD",
            "the date of the transaction expressed as year-month-day with hyphens (YYYY-MM-DD)"),
        "short": (
            "the transaction date rewritten as DD/MM/YY, with a two-digit year",
            "the purchase date as day/month/two-digit year (DD/MM/YY)",
            "the receipt date converted to DD/MM/YY",
            "the date of the transaction in the form day, month, short year separated by slashes (DD/MM/YY)"),
        "us": ("the transaction date rewritten as MM/DD/YYYY: month first, then day, then the four-digit year",),
    },
    "total": {
        "due": (
            "the final amount the customer has to pay, after any rounding adjustment and voucher",
            "the amount payable at the end, after rounding and after any voucher is deducted",
            "what the customer finally pays: the last total after rounding adjustments and vouchers",
            "the ultimate sum owed by the customer once rounding and any voucher deduction are applied"),
        "bill": (
            "the bill total including tax and service charge, before any rounding adjustment or voucher",
            "the total of the bill with tax and service included, but before rounding and before a voucher",
            "the first total line after tax and service charge, not the rounded or voucher-reduced amount",
            "the invoice total inclusive of tax and service, taken before any rounding or voucher deduction"),
        "pre-tax": ("the subtotal: the sum of the items before tax and service charge",),
    },
}

# One rule per field and dataset. Training sets from their training labels; WildReceipt and CORU from pool
# documents and the earlier audit only.
CARDS = {
    "sroie": {
        "company": "the registered company name, usually with its legal ending such as SDN BHD or S/B, as printed "
                   "near the top; leave out the registration number",
        "address": "the full printed address of the business (building, street, area, postcode, city and state) "
                   "joined into one line; leave out phone, fax and e-mail",
        "date": "the transaction date exactly as printed",
        "total": "the final total paid, after any rounding adjustment",
    },
    "cord": {"total": "the final total price of the bill, as printed, after tax, service and discounts"},
    "fatura": {"date": "the invoice date exactly as printed (not a due date)",
               "total": "the total amount due on the invoice, as printed"},
    "wildreceipt": {
        "company": "the store name as printed at the top of the receipt (the trading name, not a legal company "
                   "line)",
        "address": "the store's address as printed, joined into one line; include a phone number only when it is "
                   "printed within the address lines",
        "date": "the transaction date exactly as printed",
        "total": "the final total amount, as printed on the total line",
    },
    "coru": {
        "company": "the store or brand name as printed at the top of the receipt",
        "date": "the transaction date exactly as printed",
        "total": "the amount printed on the line labelled Total (the bill total)",
    },
}


def rules_request(schema, rules):
    listing = "\n".join(f"- {field}: {rules[field]}" for field in schema)
    text = ("Report these items from the document in the image. Each item has a labelling rule; follow it exactly, "
            "even where it differs from how receipts are usually labelled.\n" + listing
            + "\nAnswer with one JSON object whose keys are exactly " + ", ".join(schema)
            + ". Write each value as a quoted string, or null if the document does not show it. "
            "Do not add other keys or any explanation.")
    return [{"role": "system", "content": [{"type": "text", "text": PLAIN_SYSTEM}]},
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}]


def standard_request(schema):
    return request(schema, [])


def messages(schema, rules):
    """``rules`` None means the standard request of the previous study."""
    return standard_request(schema) if rules is None else rules_request(schema, rules)


def texts(convention, rng=None):
    """Rule texts for a convention: a random training wording, or the evaluation wording when ``rng`` is None."""
    result = {}
    for field, option in convention.items():
        wordings = WORDINGS[field][option]
        if len(wordings) == 1:
            correct_use = rng is None
            if not correct_use:
                raise ValueError(f"novel option {field}={option} requested for training")
            result[field] = wordings[0]
        else:
            result[field] = wordings[EVALUATION_WORDING] if rng is None else wordings[rng.randrange(3)]
    return result


def differs(values, field, a, b):
    return canon(field, values[field][a], "synth") != canon(field, values[field][b], "synth")


def switches(values, convention):
    """Fields whose requested value differs from the default convention's value."""
    return [f for f in FIELDS if differs(values, f, convention[f], DEFAULT[f])]


def sample(rng):
    return {f: rng.choice(TRAINED[f]) for f in FIELDS}


def pair(values, rng):
    """Two trained conventions whose answers differ in at least one field."""
    first = sample(rng)
    for _ in range(50):
        second = sample(rng)
        if any(differs(values, f, first[f], second[f]) for f in FIELDS):
            return first, second
    # The short date always differs from both other date options.
    return first, {**first, "date": "printed" if first["date"] == "short" else "short"}


def evaluation_requests(values, rng):
    """The two rule requests of a held-out page: trained options and at least one novel option."""
    for _ in range(50):
        trained = sample(rng)
        if switches(values, trained):
            break
    else:
        trained = {**DEFAULT, "date": "short"}
    possible = [f for f in FIELDS if differs(values, f, NOVEL[f], DEFAULT[f])]
    chosen = sorted(rng.sample(possible, min(len(possible), rng.choice((1, 2)))))
    novel = {**sample(rng), **{f: NOVEL[f] for f in chosen}}
    return {"trained": {"convention": trained, "novel_fields": []},
            "novel": {"convention": novel, "novel_fields": chosen}}


def seeded(*key):
    return Random("|".join(map(str, key)))
