"""Rendered receipts for the conventions study (docs/methodology/protocol-conventions.md).

Every value a labelling rule can ask for is printed on the page, or is a fixed
rewrite of a printed value (date order, a legal ending removed). Money is exact.
"""

from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from random import Random
import re

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from trustdoc.dicl.synth import CITIES, CURRENCIES, ITEMS, MONTH_NAMES, NAMES, SHOPS, STREETS, money, wrap

FONT_DIR = Path("/usr/share/fonts/truetype")
TRAIN_LAYOUTS = (0, 1, 2, 3, 4, 5)
EVAL_LAYOUTS = (6, 7)
# Only typefaces installed on both the login and the GPU nodes; evaluation layouts use two not used in training.
FONTS = ("dejavu/DejaVuSansMono.ttf", "dejavu/DejaVuSans.ttf", "dejavu/DejaVuSerif.ttf", "freefont/FreeSans.ttf",
         "dejavu/DejaVuSansMono.ttf", "dejavu/DejaVuSerif.ttf", "freefont/FreeMono.ttf", "freefont/FreeSerif.ttf")
BILL_LABELS = ("TOTAL", "GRAND TOTAL", "TOTAL AMOUNT", "TOTAL (INCL. TAX)", "TOTAL", "GRAND TOTAL",
               "Jumlah / Total", "BILL TOTAL")
DUE_LABELS = ("AMOUNT DUE", "NETT TOTAL", "TOTAL PAYABLE", "BALANCE DUE", "AMOUNT DUE", "NETT TOTAL",
              "TOTAL DUE", "PAY THIS AMOUNT")
TOP_ENDINGS = ("SDN BHD", "PTY LTD", "CO LTD", "INC", "PLT")
LEGAL_WORDS = ("HOLDINGS", "RESOURCES", "TRADING", "VENTURES", "FOOD INDUSTRIES", "RETAIL", "ENTERPRISE")
LEGAL_ENDING = re.compile(r"(?i)[\s,]*(?:SDN\.?\s*BHD\.?|PTY\.?\s*LTD\.?|CO\.?,?\s*LTD\.?|LTD\.?|INC\.?|PLT|BHD\.?|S/B)$")
DATE_STYLES = ("{d:02d}/{m:02d}/{y}", "{y}-{m:02d}-{d:02d}", "{d:02d}-{mon}-{y}", "{d:02d}.{m:02d}.{y}",
               "{d} {mon} {y}")


def strip_legal(name):
    """Remove legal-form endings (SDN BHD, PTY LTD, CO LTD, LTD, INC, PLT, BHD, S/B), repeatedly."""
    previous = None
    name = name.strip()
    while previous != name:
        previous, name = name, LEGAL_ENDING.sub("", name).strip(" ,")
    return name


def content(seed, layout):
    rng = Random(f"conv-receipt-{seed}")
    currency = rng.choice(CURRENCIES)
    decimals = currency[1]
    unit = Decimal(100) if decimals == 0 else Decimal("0.05")
    scale = 500 if decimals == 0 else 300
    top = " ".join(dict.fromkeys([rng.choice(NAMES), rng.choice((*NAMES, *SHOPS)), rng.choice(SHOPS)])).upper()
    if rng.random() < 0.4:
        top += " " + rng.choice(TOP_ENDINGS)
    legal = None
    if rng.random() < 0.6:
        legal = f"{rng.choice(NAMES).upper()} {rng.choice(LEGAL_WORDS)} {rng.choice(TOP_ENDINGS)}"
    d, m, y = rng.randint(1, 28), rng.randint(1, 12), rng.randint(2015, 2025)
    style = rng.randrange(len(DATE_STYLES))
    items = [[name, rng.randint(1, 4), unit * rng.randint(10, scale)] for name in rng.sample(ITEMS, rng.randint(2, 7))]
    data = {
        "layout": layout, "currency": list(currency), "top": top, "legal": legal,
        "registration": f"{rng.randint(100000, 1299999)}-{rng.choice('ADHKMPTVWX')}",
        "street": f"NO. {rng.randint(1, 199)}, JALAN {rng.choice(STREETS).upper()} {rng.randint(1, 30)}",
        "area": f"TAMAN {rng.choice(NAMES).upper()}" if rng.random() < 0.5 else None,
        "city": f"{rng.randint(10000, 98999)} {rng.choice(CITIES).upper()}",
        "phone": f"0{rng.randint(3, 9)}-{rng.randint(1000, 9999)} {rng.randint(1000, 9999)}" if rng.random() < 0.7
        else None,
        "day": d, "month": m, "year": y, "date": DATE_STYLES[style].format(d=d, m=m, y=y, mon=MONTH_NAMES[m - 1]),
        "time": f"{rng.randint(8, 21):02d}:{rng.randint(0, 59):02d}", "number": rng.randint(10000, 999999),
        "items": [[n, q, str(p)] for n, q, p in items], "tax": rng.choice((0, 0, 6, 10, 11)),
        "service": rng.random() < 0.3, "round": decimals == 2 and rng.random() < 0.6,
    }
    bill = amounts(data)["bill"]
    voucher = Decimal(0)
    if rng.random() < 0.25:
        step = Decimal(5) if decimals == 2 else Decimal(5000)
        options = [step * k for k in range(1, 5) if step * k < bill / 2]
        voucher = rng.choice(options) if options else Decimal(0)
    data["voucher"] = str(voucher)
    data["extra"] = str(unit * rng.randint(0, 400))
    return data


def amounts(data):
    places = Decimal(1) if data["currency"][1] == 0 else Decimal("0.01")
    subtotal = sum(q * Decimal(p) for _, q, p in data["items"])
    tax = (subtotal * data["tax"] / 100).quantize(places, ROUND_HALF_UP)
    service = (subtotal / 10).quantize(places, ROUND_HALF_UP) if data["service"] else Decimal(0)
    bill = subtotal + tax + service
    rounded = (bill / Decimal("0.05")).quantize(Decimal(1), ROUND_HALF_UP) * Decimal("0.05") if data["round"] else bill
    voucher = Decimal(data.get("voucher", "0"))
    due = rounded - voucher
    cash = due + Decimal(data.get("extra", "0"))
    return {"subtotal": subtotal, "tax": tax, "service": service, "bill": bill, "adjustment": rounded - bill,
            "voucher": voucher, "due": due, "cash": cash, "change": cash - due}


def full_address(data):
    return ", ".join(p for p in (data["street"], data["area"], data["city"]) if p)


def option_values(data):
    """``{field: {option: value}}`` for every option, trained and novel."""
    a = amounts(data)
    show = lambda value: money(value, data["currency"])
    registered = data["legal"] or data["top"]
    d, m, y = data["day"], data["month"], data["year"]
    full = full_address(data)
    return {
        "company": {"printed": data["top"], "legal": registered, "bare": strip_legal(data["top"]),
                    "legal-bare": strip_legal(registered)},
        "address": {"full": full, "street": data["street"],
                    "with-phone": f"{full} {data['phone']}" if data["phone"] else full, "city": data["city"]},
        "date": {"printed": data["date"], "iso": f"{y}-{m:02d}-{d:02d}", "short": f"{d:02d}/{m:02d}/{y % 100:02d}",
                 "us": f"{m:02d}/{d:02d}/{y}"},
        "total": {"due": show(a["due"]), "bill": show(a["bill"]), "pre-tax": show(a["subtotal"])},
    }


def font(path, size):
    full = FONT_DIR / path
    if not full.is_file():
        raise FileNotFoundError(f"font {full} is not installed; rendered pages would differ between nodes")
    return ImageFont.truetype(str(full), size)


def render(data, seed):
    """Return ``(image, printed_lines)``. Degradation depends only on ``seed``, never on page height."""
    rng = Random(f"conv-render-{seed}")
    layout = data["layout"]
    size = 19 + rng.randint(0, 4)
    tone = rng.randint(225, 255)
    angle = rng.uniform(-2.5, 2.5)
    blur = rng.uniform(0.3, 1.1) if rng.random() < 0.6 else None
    factor = rng.uniform(0.55, 1.0)
    alpha = rng.uniform(0.02, 0.10)
    noise_seed = rng.randrange(2**32)

    width, margin = 576, 28 + 6 * (layout % 3)
    face, small, big = (font(FONTS[layout], s) for s in (size, size - 3, size + 8))
    image = Image.new("L", (width, 2400), 255)
    draw = ImageDraw.Draw(image)
    printed, y = [], 30

    def line(left, right=None, face=face, centre=False):
        nonlocal y
        pieces = wrap(draw, left, face, width - 2 * margin) if right is None else [left]
        for piece in pieces:
            x = (width - draw.textlength(piece, font=face)) / 2 if centre else margin
            draw.text((x, y), piece, font=face, fill=0)
            if right is not None:
                draw.text((width - margin - draw.textlength(right, font=face), y), right, font=face, fill=0)
            y += face.size + 9
        printed.append(left if right is None else f"{left} {right}")

    def rule():
        nonlocal y
        for x in range(margin, width - margin, 14 if layout % 2 else 6):
            draw.line((x, y + 6, x + (7 if layout % 2 else 6), y + 6), fill=0, width=1)
        y += 18

    centred = layout in (0, 2, 5, 6)
    currency = data["currency"]
    show = lambda value: currency[0] + money(value, currency)
    a = amounts(data)
    line(data["top"], face=big, centre=centred)
    if data["legal"]:
        line(f"{data['legal']} ({data['registration']})", face=small, centre=centred)
    for part in (data["street"] + ",", data["area"] and data["area"] + ",", data["city"]):
        if part:
            line(part, centre=centred)
    if data["phone"]:
        line(f"TEL: {data['phone']}", centre=centred)
    line(f"Date: {data['date']}  {data['time']}")
    line(f"Receipt No: {data['number']}" if layout % 2 else f"Invoice #{data['number']}")
    rule()
    for name, quantity, price in data["items"]:
        price = Decimal(price)
        if layout in (3, 7):
            line(name)
            line(f"  {quantity} x {money(price, currency)}", show(quantity * price))
        else:
            line(f"{quantity}  {name}", show(quantity * price))
    rule()
    line("Subtotal", show(a["subtotal"]))
    if data["tax"]:
        line(f"Tax {data['tax']}%", show(a["tax"]))
    if data["service"]:
        line("Service Charge 10%", show(a["service"]))
    separate = a["adjustment"] != 0 or a["voucher"] != 0
    line(BILL_LABELS[layout], show(a["bill"]), face=face if separate else big)
    if a["adjustment"] != 0:
        line("Rounding Adj", ("-" if a["adjustment"] < 0 else "") + show(abs(a["adjustment"])))
    if a["voucher"] != 0:
        line("Less Voucher", "-" + show(a["voucher"]))
    if separate:
        line(DUE_LABELS[layout], show(a["due"]), face=big)
    line("CASH", show(a["cash"]))
    line("CHANGE", show(a["change"]))
    rule()
    line("THANK YOU, PLEASE COME AGAIN", centre=True)

    image = image.crop((0, 0, width, y + 30))
    image = image.point(lambda p: p * tone // 255)
    image = image.rotate(angle, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=tone)
    if blur is not None:
        image = image.filter(ImageFilter.GaussianBlur(blur))
    image = image.resize((int(image.width * factor), int(image.height * factor)), Image.Resampling.BILINEAR)
    noise = np.random.default_rng(noise_seed).integers(0, 256, (image.height, image.width), dtype=np.uint8)
    return Image.blend(image, Image.fromarray(noise, "L"), alpha).convert("RGB"), printed
