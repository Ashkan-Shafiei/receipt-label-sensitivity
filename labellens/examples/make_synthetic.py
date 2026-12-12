"""Write the synthetic example tables (no real receipt, label or model output is used).

Fictional shops, dates and totals; two label sets that differ the way real ones do (name with or without a legal
suffix or branch line, date written differently, rounding), a few planted label errors, and five fictional models
with different accuracy. Run: python examples/make_synthetic.py
"""

import csv
from pathlib import Path
import random

HERE = Path(__file__).resolve().parent
SEED = 7
BRANDS = ["Blue Kettle", "Corner Bakery Nine", "Harbor Fresh", "Lantern Noodles", "Maple Hardware", "Nova Pharmacy",
          "Olive & Thyme", "Pixel Electronics", "Quick Mart", "Riverstone Cafe", "Saffron House", "Tidy Laundry",
          "Urban Greens", "Velvet Books", "Willow Florist", "Yellow Cab Diner", "Zephyr Sports", "Amber Grill"]
SUFFIXES = ["Ltd", "Sdn Bhd", "Inc", "LLC", "Co."]
BRANCHES = ["Main St", "Airport", "Mall Branch", "Station Rd", "Downtown"]
MODELS = {"vlm-alpha-2b": 0.86, "vlm-beta-2b": 0.78, "vlm-gamma-2b": 0.62, "vlm-delta-8b": 0.90, "vlm-epsilon-7b": 0.80}
GROUPS = {"source-1": 120, "source-2": 80, "source-3": 40}


def corrupt(text, rng):
    """A plausible misreading: one character changed, dropped or doubled."""
    if len(text) < 3:
        return text + "1"
    i = rng.randrange(len(text))
    choice = rng.random()
    if choice < 0.4:
        return text[:i] + rng.choice("0123456789OIlS") + text[i + 1:]
    if choice < 0.7:
        return text[:i] + text[i + 1:]
    return text[:i] + text[i] + text[i:]


def receipt(rng):
    brand = rng.choice(BRANDS)
    full = f"{brand} {rng.choice(SUFFIXES)}" + (f" {rng.choice(BRANCHES)}" if rng.random() < 0.4 else "")
    year, month, day = rng.randint(2015, 2024), rng.randint(1, 12), rng.randint(1, 28)
    total = round(rng.uniform(2, 400), 2)
    return {"brand": brand, "full": full, "iso": f"{year}-{month:02d}-{day:02d}", "dmy": f"{day:02d}/{month:02d}/{year}",
            "total": total}


def labels(r, field, group, rng):
    """(set A, set B, true value): set A writes full names in source-1 more often; set B prefers brand names."""
    if field == "company":
        a = r["full"] if rng.random() < (0.85 if group == "source-1" else 0.7) else r["brand"]
        b = r["full"] if rng.random() < 0.75 else r["brand"]
        return a, b, r["full"]
    if field == "date":
        return r["dmy"], (r["iso"] if rng.random() < 0.1 else r["dmy"]), r["dmy"]
    value = f"{r['total']:.2f}"
    return value, (f"{r['total']:.2f}" if rng.random() < 0.97 else f"{r['total'] + 0.01:.2f}"), value


def answer(r, field, truth, a, b, skill, rng):
    if rng.random() > skill:
        return None if rng.random() < 0.3 else corrupt(truth, rng)
    if field == "company":
        return r["full"] if rng.random() < 0.7 else r["brand"]
    return truth


def rows(with_logprobs):
    rng = random.Random(SEED)
    out = []
    n = 0
    for group, count in GROUPS.items():
        for _ in range(count):
            n += 1
            r = receipt(rng)
            for field in ("company", "date", "total"):
                a, b, truth = labels(r, field, group, rng)
                if rng.random() < 0.025:  # planted label error in one set
                    if rng.random() < 0.5:
                        a = corrupt(a, rng)
                    else:
                        b = corrupt(b, rng)
                for model, skill in MODELS.items():
                    value = answer(r, field, truth, a, b, skill, rng)
                    row = {"item_id": f"R{n:04d}", "field": field, "model": model, "answer": value or "",
                           "label_set_A": a, "label_set_B": b, "group": group}
                    if with_logprobs:
                        def lp(v):
                            if not v:
                                return ""
                            base = -0.05 if v == truth else -1.2 - rng.random()
                            return f"{base - rng.random() * 0.2 * (1 - skill):.4f}"
                        row |= {"answer_logprob": lp(value), "label_a_logprob": lp(a), "label_b_logprob": lp(b)}
                    out.append(row)
    return out


def main():
    for name, with_lp in (("synthetic-receipts.csv", True), ("synthetic-receipts-no-logprobs.csv", False)):
        data = rows(with_lp)
        with (HERE / name).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
        print(f"{name}: {len(data)} rows")


if __name__ == "__main__":
    main()
