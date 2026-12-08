"""Rendered receipts with controlled source interventions.

One renderer draws the original page, the edited page and a control page, with
identical layout and degradation, so editing artifacts cannot reveal which is
which. Money is exact: totals, tax, cash and change are always recomputed.
"""

from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from random import Random

from PIL import Image, ImageDraw, ImageFilter, ImageFont

TRAIN_LAYOUTS = (0, 1, 2, 3, 4, 5)
EVAL_LAYOUTS = (6, 7)
FONT_DIR = Path("/usr/share/fonts/truetype")
FONTS = ("dejavu/DejaVuSansMono.ttf", "dejavu/DejaVuSans.ttf", "dejavu/DejaVuSerif.ttf",
         "liberation/LiberationMono-Regular.ttf", "liberation/LiberationSans-Regular.ttf",
         "ubuntu/UbuntuMono-R.ttf", "freefont/FreeMono.ttf", "freefont/FreeSerif.ttf")
NAMES = ("Aurora Bumi Citra Delima Everest Fajar Gemilang Harmoni Indah Jaya Kencana Lestari Mutiara Nusantara "
         "Orchid Pelangi Quartz Rimba Sentosa Teratai Utama Valley Wangsa Xenon Yakin Zamrud Cedar Maple "
         "Harbor Summit Meadow Falcon Lantern Copper Willow Juniper").split()
SHOPS = ("Trading", "Mart", "Cafe", "Bakery", "Hardware", "Pharmacy", "Restaurant", "Books", "Grocer", "Kitchen")
SUFFIXES = ("SDN BHD", "ENTERPRISE", "CO LTD", "STORE", "PTY LTD", "INC", "")
STREETS = ("Sagu Mawar Kenanga Melati Cempaka Anggerik Bakawali Dahlia Teratai Seroja Pinang Meranti Cengal Jati "
           "Oak Pine Birch Elm Ash Hazel").split()
CITIES = ("Johor Bahru", "Shah Alam", "Petaling Jaya", "Ipoh", "Bandung", "Surabaya", "Springfield", "Riverton",
          "Lakeside", "Kuantan", "Melaka", "Denpasar")
ITEMS = ("Nasi Goreng", "Teh Tarik", "Mineral Water", "Notebook A5", "Ball Pen", "Chicken Rice", "Iced Coffee",
         "Fried Noodle", "Bread Loaf", "Milk 1L", "Battery AA", "Light Bulb", "Soap Bar", "Toothpaste", "Egg Tart",
         "Orange Juice", "Paracetamol", "Tape Roll", "Spring Roll", "Green Tea")
TOTAL_LABELS = ("TOTAL", "GRAND TOTAL", "TOTAL AMOUNT", "AMOUNT DUE", "Total Payable", "NET TOTAL", "TOTAL DUE",
                "Jumlah / Total")
CURRENCIES = (("", 2, ",", "."), ("RM ", 2, ",", "."), ("$", 2, ",", "."), ("Rp ", 0, ".", ","), ("", 0, ".", ","))
DATE_FORMATS = ("{d:02d}/{m:02d}/{y}", "{y}-{m:02d}-{d:02d}", "{d:02d}-{mon}-{y}", "{d:02d}.{m:02d}.{y}",
                "{d} {mon} {y}")
MONTH_NAMES = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
EDITS = ("total", "total", "date", "company", "address", "total")


def money(value, currency):
    _, decimals, thousands, point = currency
    text = f"{value:,.{decimals}f}"
    return text.replace(",", "\0").replace(".", point).replace("\0", thousands)


def company(rng):
    parts = [rng.choice(NAMES), rng.choice((*NAMES, *SHOPS)), rng.choice(SHOPS), rng.choice(SUFFIXES)]
    return " ".join(p for p in dict.fromkeys(parts) if p).upper()


def address(rng):
    return (f"NO. {rng.randint(1, 199)}, JALAN {rng.choice(STREETS).upper()} {rng.randint(1, 30)}, "
            f"{rng.randint(10000, 98999)} {rng.choice(CITIES).upper()}")


def date(rng, style):
    d, m, y = rng.randint(1, 28), rng.randint(1, 12), rng.randint(2015, 2025)
    return DATE_FORMATS[style].format(d=d, m=m, y=y, mon=MONTH_NAMES[m - 1])


def content(seed, layout):
    rng = Random(f"receipt-{seed}")
    currency = rng.choice(CURRENCIES)
    unit = Decimal(100) if currency[1] == 0 else Decimal("0.05")
    scale = 500 if currency[1] == 0 else 300
    style = rng.randrange(len(DATE_FORMATS))
    items = [[name, rng.randint(1, 4), unit * rng.randint(10, scale)]
             for name in rng.sample(ITEMS, rng.randint(2, 7))]
    return {"company": company(rng), "address": address(rng), "date": date(rng, style), "date_style": style,
            "items": items, "tax": rng.choice((0, 0, 6, 10, 11)), "currency": currency, "layout": layout,
            "time": f"{rng.randint(8, 21):02d}:{rng.randint(0, 59):02d}", "number": rng.randint(10000, 999999),
            "extra": unit * rng.randint(0, 400)}


def amounts(data):
    places = Decimal(1) if data["currency"][1] == 0 else Decimal("0.01")
    subtotal = sum(q * p for _, q, p in data["items"])
    tax = (subtotal * data["tax"] / 100).quantize(places, ROUND_HALF_UP)
    total = subtotal + tax
    cash = total + data["extra"]
    return subtotal, tax, total, cash, cash - total


def labels(data):
    currency = data["currency"]
    return {"company": data["company"], "date": data["date"], "address": data["address"],
            "total": money(amounts(data)[2], currency)}


def edit(data, field, seed):
    """Return a copy whose ``field`` really differs on the page, with consistent arithmetic."""
    rng = Random(f"edit-{seed}-{field}")
    changed = {**data, "items": [list(item) for item in data["items"]]}
    if field == "total":
        row = rng.randrange(len(changed["items"]))
        unit = Decimal(100) if data["currency"][1] == 0 else Decimal("0.05")
        changed["items"][row][2] += unit * rng.randint(3, 190)
    elif field == "control":
        row = rng.randrange(len(changed["items"]))
        used = {item[0] for item in changed["items"]}
        changed["items"][row][0] = rng.choice([name for name in ITEMS if name not in used])
    else:
        make = {"company": lambda: company(rng), "address": lambda: address(rng),
                "date": lambda: date(rng, data["date_style"])}[field]
        while changed[field] == data[field]:
            changed[field] = make()
    return changed


def font(path, size):
    full = FONT_DIR / path
    return ImageFont.truetype(str(full), size) if full.is_file() else ImageFont.load_default(size)


def wrap(draw, text, face, width):
    lines, current = [], ""
    for word in text.split():
        trial = f"{current} {word}".strip()
        if current and draw.textlength(trial, font=face) > width:
            lines.append(current)
            current = word
        else:
            current = trial
    return lines + [current]


def render(data, seed, hide=(), pieces_of=None):
    """Draw one receipt. Layout and degradation depend only on ``seed`` and the layout number.

    Printed pieces that reveal a field carry a name like ``total:3``. Names in
    ``hide`` are drawn invisibly (to locate them); ``pieces_of`` collects all names.
    """
    rng = Random(f"render-{seed}")
    layout = data["layout"]
    width, margin = 576, 28 + 6 * (layout % 3)
    size = 19 + rng.randint(0, 4)
    face = font(FONTS[layout % len(FONTS)], size)
    big = font(FONTS[layout % len(FONTS)], size + 8)
    image = Image.new("L", (width, 2000), 255)
    draw = ImageDraw.Draw(image)
    y = 30

    count = 0

    def ink(tag):
        nonlocal count
        if tag is None:
            return 0
        count += 1
        name = f"{tag}:{count}"
        if pieces_of is not None:
            pieces_of.append(name)
        return 255 if name in hide else 0

    def line(left, right=None, face=face, centre=False, tag=None):
        nonlocal y
        pieces = wrap(draw, left, face, width - 2 * margin) if right is None else [left]
        for piece in pieces:
            x = (width - draw.textlength(piece, font=face)) / 2 if centre else margin
            draw.text((x, y), piece, font=face, fill=ink(tag) if right is None else 0)
            if right is not None:
                draw.text((width - margin - draw.textlength(right, font=face), y), right, font=face, fill=ink(tag))
            y += face.size + 9

    def rule():
        nonlocal y
        for x in range(margin, width - margin, 14 if layout % 2 else 6):
            draw.line((x, y + 6, x + (7 if layout % 2 else 6), y + 6), fill=0, width=1)
        y += 18

    centred = layout in (0, 2, 5, 6)
    symbol = data["currency"][0]
    show = lambda value: symbol + money(value, data["currency"])
    subtotal, tax, total, cash, change = amounts(data)
    when = f"Date: {data['date']}  {data['time']}"
    line(data["company"], face=big, centre=centred, tag="company")
    line(data["address"], centre=centred, tag="address")
    if layout in (1, 4, 7):
        line(f"Receipt No: {data['number']}")
        line(when, tag="date")
    else:
        line(when, tag="date")
        line(f"Invoice #{data['number']}")
    rule()
    for name, quantity, price in data["items"]:
        if layout in (3, 7):
            line(name)
            line(f"  {quantity} x {money(price, data['currency'])}", show(quantity * price))
        else:
            line(f"{quantity}  {name}", show(quantity * price))
    rule()
    line("Subtotal", show(subtotal), tag="total")
    if data["tax"]:
        line(f"Tax {data['tax']}%", show(tax), tag="total")
    line(TOTAL_LABELS[layout % len(TOTAL_LABELS)], show(total), face=big if layout % 2 == 0 else face, tag="total")
    line("CASH", show(cash), tag="total")
    line("CHANGE", show(change), tag="total")
    rule()
    line(f"TOTAL ITEMS: {sum(q for _, q, _ in data['items'])}")
    line("THANK YOU, PLEASE COME AGAIN", centre=True)
    image = image.crop((0, 0, width, y + 30))
    # Degradation, identical for every variant of one parent.
    tone = rng.randint(225, 255)
    image = image.point(lambda p: p * tone // 255)
    image = image.rotate(rng.uniform(-2.5, 2.5), resample=Image.Resampling.BICUBIC, expand=False, fillcolor=tone)
    if rng.random() < 0.6:
        image = image.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.1)))
    factor = rng.uniform(0.55, 1.0)
    image = image.resize((int(image.width * factor), int(image.height * factor)), Image.Resampling.BILINEAR)
    noise = Image.frombytes("L", image.size, bytes(rng.randrange(256) for _ in range(image.width * image.height)))
    return Image.blend(image, noise, rng.uniform(0.02, 0.10)).convert("RGB")


def group(seed, layout, edited=None):
    """Return ``{variant: (data, image)}`` for the original, edited and control pages."""
    edited = edited or EDITS[seed % len(EDITS)]
    original = content(seed, layout)
    variants = {"x0": original, "x1": edit(original, edited, seed), "xc": edit(original, "control", seed)}
    return edited, {name: (data, render(data, seed)) for name, data in variants.items()}
