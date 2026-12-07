"""Tesseract TSV adapter and geometry-based OCR rules shared by OCR families."""

import csv
import io
from math import sqrt
import os
import re
import subprocess

from PIL import Image

from trustdoc.schema import normalize

MONEY = re.compile(r"-?(?:\d{1,3}(?:,\d{3})+|\d+)\.\d{2}(?!\d)")
DATE = re.compile(r"\b(?:\d{4}-\d{2}-\d{2}|\d{1,2}([/.-])\d{1,2}\1(?:\d{4}|\d{2})|\d{1,2}[- ]\w{3,9}[- ]\d{4})\b")
TOTAL = re.compile(r"\b(?:grand\s+total|total\s+(?:amount|payable|due)|amount\s+due|total)\b", re.I)
EXCLUDE = re.compile(r"\b(?:sub\s*total|tax|gst|vat|cash|change|balance|savings)\b", re.I)
HEADER_OTHER = re.compile(r"\b(?:receipt|invoice|tax|tel|phone|gst|www|fax|date|cashier)\b", re.I)


class Tesseract:
    def __init__(self, binary="tesseract", tessdata=None, libraries=None):
        self.command = [str(binary)]
        self.env = {**os.environ, "OMP_THREAD_LIMIT": "1"}
        if libraries:
            self.env["LD_LIBRARY_PATH"] = str(libraries) + (
                ":" + self.env["LD_LIBRARY_PATH"] if self.env.get("LD_LIBRARY_PATH") else ""
            )
        self.tessdata = ["--tessdata-dir", str(tessdata)] if tessdata else []
        version = subprocess.run(self.command + ["--version"], env=self.env,
                                 capture_output=True, text=True, timeout=15)
        if version.returncode:
            raise RuntimeError(f"Tesseract startup failed ({version.returncode}): {version.stderr.strip()}")
        self.version = version.stdout.splitlines()[0]

    def regions(self, image):
        width, height = image.size
        scale = min(1.0, sqrt(2_500_000 / (width * height)))
        working = image if scale == 1 else image.resize(
            (max(1, round(width * scale)), max(1, round(height * scale))), Image.Resampling.LANCZOS,
        )
        with io.BytesIO() as data:
            working.save(data, format="PNG")
            output = subprocess.run(
                self.command + ["stdin", "stdout", *self.tessdata, "-l", "eng", "--psm", "6", "tsv"],
                input=data.getvalue(), capture_output=True, env=self.env, check=True, timeout=90,
            )
        lines = {}
        for row in csv.DictReader(io.StringIO(output.stdout.decode("utf-8")), delimiter="\t"):
            if row["level"] != "5" or not row["text"].strip() or float(row["conf"]) < 0:
                continue
            x, y, w, h = (int(row[name]) for name in ("left", "top", "width", "height"))
            key = tuple(int(row[name]) for name in ("block_num", "par_num", "line_num"))
            lines.setdefault(key, []).append((x, y, x + w, y + h, row["text"], float(row["conf"])))
        regions = []
        for words in lines.values():
            words.sort(key=lambda word: word[0])
            box = [min(w[0] for w in words), min(w[1] for w in words),
                   max(w[2] for w in words), max(w[3] for w in words)]
            normalized = [p / working.size[i % 2] for i, p in enumerate(box)]
            regions.append({
                "text": " ".join(w[4] for w in words),
                "box": [round(p * image.size[i % 2]) for i, p in enumerate(normalized)],
                "normalized_box": normalized,
                "confidence": sum(w[5] for w in words) / (100 * len(words)),
            })
        regions.sort(key=lambda region: (region["box"][1], region["box"][0]))
        for index, region in enumerate(regions):
            region["order"] = index
        return regions


def rules(regions):
    """Extract four SROIE fields using fixed header, date, and amount rules."""
    header = [r["text"] for r in regions if r["normalized_box"][1] < 0.30]
    names = [line for line in header if not HEADER_OTHER.search(line) and any(c.isalpha() for c in line)]
    company = next(iter(names), None)
    addresses = [line for line in names[1:5] if not DATE.search(line) and not TOTAL.search(line)]
    dates, totals = [], []
    for index, region in enumerate(regions):
        line = region["text"]
        if match := DATE.search(line):
            date = match[0]
            dates.append((int("date" in line.casefold()), normalize("date", date)[1], -index, date))
        if TOTAL.search(line) and not EXCLUDE.search(line):
            amounts = MONEY.findall(line)
            if amounts:
                totals.append((int("grand" in line.casefold() or "amount due" in line.casefold()), index, amounts[-1]))
    return {
        "company": company, "address": " ".join(addresses) or None,
        "date": max(dates)[-1] if dates else None, "total": max(totals)[-1] if totals else None,
    }
