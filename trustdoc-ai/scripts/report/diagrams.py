"""Two schemas of the report, defined once and written three ways.

One specification per figure (boxes, arrows, coordinates) produces
  * a draw.io file (editable in diagrams.net),
  * a PNG (for the Markdown copy),
  * a vector drawing inside the PDF (see build.py: ``DiagramFlowable``).

Every text line is checked against its box width, so a label that does not fit stops the build.
Needs Pillow (PNG) and, for the PDF, reportlab; the draw.io file needs neither.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from xml.sax.saxutils import escape

FONT_DIR = Path("/usr/share/fonts/truetype/dejavu")
FONT_REG = FONT_DIR / "DejaVuSans.ttf"
FONT_BOLD = FONT_DIR / "DejaVuSans-Bold.ttf"
FONT_SIZE = 12
LINE_H = 16

KINDS = {  # fill, stroke
    "input": ("#E9EEF3", "#566D80"),
    "study": ("#DDEBF9", "#2B6CA3"),
    "gate": ("#FFF2D8", "#B7791F"),
    "out": ("#E2F3E5", "#2F855A"),
    "pass": ("#E2F3E5", "#2F855A"),
    "fail": ("#FBE4E1", "#B0443B"),
    "band": ("#F7F8FA", "#9AA5B1"),
    "plain": ("#FFFFFF", "#566D80"),
}


@dataclass
class Box:
    id: str
    x: float
    y: float
    w: float
    h: float
    lines: list[str]  # first line is the bold title
    kind: str = "plain"
    top: bool = False  # text anchored at the top (used for bands)


@dataclass
class Arrow:
    src: str
    dst: str
    exit: tuple[float, float]  # fractions of the source box (0..1, 0..1)
    entry: tuple[float, float]
    via: list[tuple[float, float]] = field(default_factory=list)
    label: str = ""


@dataclass
class Diagram:
    key: str
    title: str
    w: int
    h: int
    boxes: list[Box]
    arrows: list[Arrow]

    def box(self, bid: str) -> Box:
        return next(b for b in self.boxes if b.id == bid)

    def points(self, a: Arrow) -> list[tuple[float, float]]:
        s, d = self.box(a.src), self.box(a.dst)
        p0 = (s.x + a.exit[0] * s.w, s.y + a.exit[1] * s.h)
        p1 = (d.x + a.entry[0] * d.w, d.y + a.entry[1] * d.h)
        return [p0, *a.via, p1]


# --------------------------------------------------------------------------- figure 1
def pipeline() -> Diagram:
    W = 800
    boxes = [
        Box("in1", 40, 16, 330, 58, ["Public receipt sets", "WildReceipt · CORU · SROIE · CORD"], "input"),
        Box("in2", 430, 16, 330, 58, ["ReceiptBench", "4,611 shop receipts (new in study 6)"], "input"),
        Box("band", 10, 118, 780, 268, ["Six studies, each tested against criteria fixed before the results"], "band", top=True),
    ]
    studies = [
        ("s1", "1  Copying (dicl)", ["Do models copy a wrong example?", "Gate not passed:", "0.00% copy rate, 0 events"]),
        ("s2", "2  Legibility", ["Copying when the value is hard", "to read: 20.0% blurred,", "27.5% hidden, 0.0% clear"]),
        ("s3", "3  Rules and resolution", ["Written rules + high resolution:", "+3.0 points [1.3, 4.8],", "mostly resolution"]),
        ("s4", "4  Rule training (conv)", ["Rule following on synthetic", "pages only; real receipts", "-3.8 points [-5.8, -1.8]"]),
        ("s5", "5  Calibration (calib)", ["100 labelled receipts help:", "+4.0 [2.7, 5.4]; rule training", "adds nothing (+1.3, n.s.)"]),
        ("s6", "6  STYLES", ["Labels change accuracy (8.9 points)", "but not rankings (0 of 30", "pairs reversed)"]),
    ]
    sw, sh, gx = 240, 100, 15
    for i, (sid, title, rest) in enumerate(studies):
        col, row = i % 3, i // 3
        boxes.append(Box(sid, 25 + col * (sw + gx), 152 + row * (sh + 22), sw, sh, [title, *rest], "study"))
    boxes += [
        Box("rules", 25, 436, 235, 74, ["Rules fixed first", "protocols, dated amendments,", "novelty gate (> 7/10)"], "gate"),
        Box("slurm", 283, 436, 235, 74, ["Slurm GPU jobs (td-*)", "one at a time,", "72 h cumulative cap"], "gate"),
        Box("res", 541, 436, 235, 74, ["Result files", "docs/results/*.md", "(numbers and verdicts)"], "out"),
        Box("dig", 541, 560, 235, 58, ["Digest", "scripts/digest.py"], "out"),
        Box("rep", 283, 560, 235, 58, ["Report", "this document"], "out"),
    ]
    arrows = [
        Arrow("in1", "band", (0.5, 1), (0.25, 0), label="data"),
        Arrow("in2", "band", (0.5, 1), (0.75, 0), label="data"),
        Arrow("s1", "s2", (1, 0.5), (0, 0.5)),
        Arrow("s2", "s3", (1, 0.5), (0, 0.5)),
        Arrow("s3", "s4", (0.5, 1), (0.5, 0), via=[(25 + 2 * (sw + gx) + sw / 2, 152 + sh + 11), (25 + sw / 2, 152 + sh + 11)]),
        Arrow("s4", "s5", (1, 0.5), (0, 0.5)),
        Arrow("s5", "s6", (1, 0.5), (0, 0.5)),
        Arrow("rules", "band", (0.5, 0), (0.17, 1), label="governs"),
        Arrow("slurm", "band", (0.5, 0), (0.5, 1), label="runs"),
        Arrow("band", "res", (0.8314, 1), (0.5, 0), label="writes"),
        Arrow("res", "dig", (0.5, 1), (0.5, 0)),
        Arrow("dig", "rep", (0, 0.5), (1, 0.5)),
    ]
    return Diagram("fig1-pipeline", "TrustDoc-AI research pipeline", W, 640, boxes, arrows)


# --------------------------------------------------------------------------- figure 2
def styles() -> Diagram:
    W = 800
    boxes = [
        Box("rb", 30, 16, 220, 62, ["ReceiptBench", "4,611 shop receipts"], "input"),
        Box("match", 290, 16, 230, 62, ["Image match", "hash within 6 bits and", "correlation >= 0.95"], "gate"),
        Box("pub", 560, 16, 210, 62, ["Public sets", "WildReceipt · CORU · SROIE"], "input"),
        Box("tw", 30, 126, 330, 62, ["Twins: 3,063 receipts", "WildReceipt 1,470 · CORU 1,484 · SROIE 109"], "study"),
        Box("nt", 400, 126, 190, 62, ["No twin: 1,531", "(not used)"], "plain"),
        Box("un", 630, 126, 140, 62, ["Unreadable: 17", "(skipped)"], "plain"),
        Box("sel", 30, 236, 330, 76, ["Selected for the models: 1,005", "600 WildReceipt · 300 CORU · 105 SROIE", "2,396 fields; the two labels differ on 307"], "study"),
        Box("agree", 400, 236, 370, 76, ["Label agreement (no model)", "shop name 61.4-82.2%", "date and total 93.5-98.0%"], "out"),
        Box("mod", 30, 362, 400, 90, ["Five models answer once", "Qwen3-VL 2B and 8B (4-bit) · InternVL2.5 2B", "SmolVLM2 2.2B · LLaVA-OneVision 7B (4-bit)", "same request, greedy decoding"], "study"),
        Box("score", 470, 362, 300, 90, ["Score every answer twice", "against the source labels", "and against the ReceiptBench", "labels (both human)"], "study"),
        Box("t1", 30, 502, 360, 76, ["T1  size of the label effect", "answers right under one set, wrong", "under the other: lower bound > 2.0"], "gate"),
        Box("t2", 410, 502, 360, 76, ["T2  ranking reversal", "a model pair whose order flips", "between the two label sets"], "gate"),
        Box("r1", 30, 628, 360, 58, ["T1 passed", "8.9 points, 99% interval [7.7, 10.2]"], "pass"),
        Box("r2", 410, 628, 360, 58, ["T2 not passed", "0 reversals among 30 pairs"], "fail"),
        Box("ver", 130, 722, 540, 58, ["Verdict", "labels change measured accuracy but do not reverse rankings"], "out"),
    ]
    arrows = [
        Arrow("rb", "match", (1, 0.5), (0, 0.5)),
        Arrow("pub", "match", (0, 0.5), (1, 0.5)),
        Arrow("match", "tw", (0.3, 1), (0.5, 0), via=[(359, 102), (195, 102)]),
        Arrow("match", "nt", (0.6957, 1), (0.2632, 0)),
        Arrow("match", "un", (0.9, 1), (0.5, 0), via=[(497, 110), (700, 110)]),
        Arrow("tw", "sel", (0.5, 1), (0.5, 0)),
        Arrow("tw", "agree", (1, 0.5), (0.5, 0), via=[(380, 157), (380, 214), (585, 214)]),
        Arrow("sel", "mod", (0.5, 1), (0.4125, 0)),
        Arrow("mod", "score", (1, 0.5), (0, 0.5)),
        Arrow("score", "t1", (0.25, 1), (0.9, 0), via=[(545, 480), (354, 480)]),
        Arrow("score", "t2", (0.75, 1), (0.5, 0), via=[(695, 480), (590, 480)]),
        Arrow("t1", "r1", (0.5, 1), (0.5, 0)),
        Arrow("t2", "r2", (0.5, 1), (0.5, 0)),
        Arrow("r1", "ver", (0.5, 1), (0.2, 0), via=[(210, 704), (238, 704)]),
        Arrow("r2", "ver", (0.5, 1), (0.8, 0), via=[(590, 704), (562, 704)]),
    ]
    return Diagram("fig2-styles-design", "STYLES study design and outcome", W, 800, boxes, arrows)


ALL = [pipeline, styles]

# --------------------------------------------------------------------------- compact variants for the IEEE paper
def overview() -> Diagram:
    """Six studies in a band, no surrounding boxes (full page width, short)."""
    boxes = [Box("band", 6, 4, 788, 266, ["Six studies, each tested against criteria fixed before the results"], "band", top=True)]
    studies = [
        ("s1", "S1  Copying", ["Do models copy a wrong example?", "Gate not passed:", "0.00% copy rate, 0 events"]),
        ("s2", "S2  Legibility", ["Copying when the value is hard", "to read: 20.0% blurred,", "27.5% hidden, 0.0% clear"]),
        ("s3", "S3  Rules and resolution", ["Written rules + high resolution:", "+3.0 points [1.3, 4.8],", "mostly resolution"]),
        ("s4", "S4  Rule training", ["Rule following on synthetic", "pages only; real receipts", "-3.8 points [-5.8, -1.8]"]),
        ("s5", "S5  Calibration", ["100 labelled receipts help:", "+4.0 [2.7, 5.4]; rule training", "adds nothing (+1.3, n.s.)"]),
        ("s6", "S6  STYLES", ["Labels change accuracy (8.9 points)", "but not rankings (0 of 30", "pairs reversed)"]),
    ]
    sw, sh, gx = 244, 100, 15
    for i, (sid, title, rest) in enumerate(studies):
        col, row = i % 3, i // 3
        boxes.append(Box(sid, 21 + col * (sw + gx), 38 + row * (sh + 22), sw, sh, [title, *rest], "study"))
    arrows = [
        Arrow("s1", "s2", (1, 0.5), (0, 0.5)), Arrow("s2", "s3", (1, 0.5), (0, 0.5)),
        Arrow("s3", "s4", (0.5, 1), (0.5, 0), via=[(21 + 2 * (sw + gx) + sw / 2, 38 + sh + 11), (21 + sw / 2, 38 + sh + 11)]),
        Arrow("s4", "s5", (1, 0.5), (0, 0.5)), Arrow("s5", "s6", (1, 0.5), (0, 0.5)),
    ]
    return Diagram("fig-overview", "Six studies of the project", 800, 276, boxes, arrows)


def twins() -> Diagram:
    """How twins are found and selected (top of the STYLES design)."""
    boxes = [
        Box("rb", 30, 10, 220, 62, ["ReceiptBench", "4,611 shop receipts"], "input"),
        Box("match", 290, 10, 230, 62, ["Image match", "hash within 6 bits and", "correlation >= 0.95"], "gate"),
        Box("pub", 560, 10, 210, 62, ["Public sets", "WildReceipt · CORU · SROIE"], "input"),
        Box("tw", 30, 112, 330, 62, ["Twins: 3,063 receipts", "WildReceipt 1,470 · CORU 1,484 · SROIE 109"], "study"),
        Box("nt", 400, 112, 190, 62, ["No twin: 1,531", "(not used)"], "plain"),
        Box("un", 630, 112, 140, 62, ["Unreadable: 17", "(skipped)"], "plain"),
        Box("sel", 30, 214, 330, 76, ["Selected for the models: 1,005", "600 WildReceipt · 300 CORU · 105 SROIE", "2,396 fields; the two labels differ on 307"], "study"),
        Box("agree", 400, 214, 370, 76, ["Label agreement (no model)", "shop name 61.4-82.2%", "date and total 93.5-98.0%"], "out"),
    ]
    arrows = [
        Arrow("rb", "match", (1, 0.5), (0, 0.5)), Arrow("pub", "match", (0, 0.5), (1, 0.5)),
        Arrow("match", "tw", (0.3, 1), (0.5, 0), via=[(359, 92), (195, 92)]),
        Arrow("match", "nt", (0.6957, 1), (0.2632, 0)),
        Arrow("match", "un", (0.9, 1), (0.5, 0), via=[(497, 100), (700, 100)]),
        Arrow("tw", "sel", (0.5, 1), (0.5, 0)),
        Arrow("tw", "agree", (1, 0.5), (0.5, 0), via=[(380, 143), (380, 196), (585, 196)]),
    ]
    return Diagram("fig-twins", "Finding and selecting twins", 800, 304, boxes, arrows)


ALL_PAPER = [overview, twins]


# --------------------------------------------------------------------------- checks
def _fonts():
    from PIL import ImageFont

    return ImageFont.truetype(str(FONT_REG), FONT_SIZE), ImageFont.truetype(str(FONT_BOLD), FONT_SIZE)


def check_fit(d: Diagram) -> None:
    reg, bold = _fonts()
    for b in d.boxes:
        need = (len(b.lines)) * LINE_H + 12
        if not b.top and need > b.h:
            raise ValueError(f"{d.key}/{b.id}: {len(b.lines)} lines do not fit height {b.h}")
        for i, line in enumerate(b.lines):
            width = (bold if i == 0 else reg).getlength(line)
            if width > b.w - 14:
                raise ValueError(f"{d.key}/{b.id}: line too wide ({width:.0f} > {b.w - 14}): {line!r}")
    for b in d.boxes:
        if b.x < 0 or b.y < 0 or b.x + b.w > d.w or b.y + b.h > d.h:
            raise ValueError(f"{d.key}/{b.id} leaves the canvas")


# --------------------------------------------------------------------------- draw.io
def to_drawio(d: Diagram) -> str:
    cells = ['<mxCell id="0"/>', '<mxCell id="1" parent="0"/>']
    for b in d.boxes:
        fill, stroke = KINDS[b.kind]
        html = f"<b>{escape(b.lines[0])}</b>" + "".join(f"<br>{escape(t)}" for t in b.lines[1:])
        dash = "dashed=1;" if b.kind == "band" else ""
        valign = "top" if b.top else "middle"
        style = (
            f"rounded=1;arcSize=8;whiteSpace=wrap;html=1;fillColor={fill};strokeColor={stroke};"
            f"fontColor=#1F2933;fontSize={FONT_SIZE};verticalAlign={valign};align=center;{dash}"
        )
        if b.top:
            style += "spacingTop=6;"
        cells.append(
            f'<mxCell id="{b.id}" value="{escape(html, {chr(34): "&quot;"})}" style="{style}" vertex="1" parent="1">'
            f'<mxGeometry x="{b.x:g}" y="{b.y:g}" width="{b.w:g}" height="{b.h:g}" as="geometry"/></mxCell>'
        )
    for i, a in enumerate(d.arrows, 1):
        style = (
            "endArrow=block;endFill=1;html=1;rounded=0;strokeColor=#3E4C59;strokeWidth=1.5;"
            f"fontSize=11;fontColor=#3E4C59;labelBackgroundColor=#FFFFFF;"
            f"exitX={a.exit[0]:g};exitY={a.exit[1]:g};exitDx=0;exitDy=0;"
            f"entryX={a.entry[0]:g};entryY={a.entry[1]:g};entryDx=0;entryDy=0;"
        )
        pts = "".join(f'<mxPoint x="{x:g}" y="{y:g}"/>' for x, y in a.via)
        arr = f'<Array as="points">{pts}</Array>' if pts else ""
        cells.append(
            f'<mxCell id="e{i}" value="{escape(a.label)}" style="{style}" edge="1" parent="1" source="{a.src}" target="{a.dst}">'
            f'<mxGeometry relative="1" as="geometry">{arr}</mxGeometry></mxCell>'
        )
    body = "\n        ".join(cells)
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<mxfile host="app.diagrams.net" agent="trustdoc-ai build script" version="24.0.0">\n'
        f'  <diagram id="{d.key}" name="{escape(d.title)}">\n'
        f'    <mxGraphModel dx="{d.w}" dy="{d.h}" grid="1" gridSize="10" guides="1" tooltips="1" connect="1" '
        f'arrows="1" fold="1" page="1" pageScale="1" pageWidth="{d.w}" pageHeight="{d.h}" math="0" shadow="0">\n'
        "      <root>\n        " + body + "\n      </root>\n    </mxGraphModel>\n  </diagram>\n</mxfile>\n"
    )


# --------------------------------------------------------------------------- PNG
def to_png(d: Diagram, path: Path, scale: int = 2) -> None:
    from PIL import Image, ImageDraw, ImageFont

    s = scale
    img = Image.new("RGB", (d.w * s, d.h * s), "white")
    g = ImageDraw.Draw(img)
    reg = ImageFont.truetype(str(FONT_REG), FONT_SIZE * s)
    bold = ImageFont.truetype(str(FONT_BOLD), FONT_SIZE * s)
    small = ImageFont.truetype(str(FONT_REG), 11 * s)

    for b in d.boxes:
        fill, stroke = KINDS[b.kind]
        box = [b.x * s, b.y * s, (b.x + b.w) * s, (b.y + b.h) * s]
        g.rounded_rectangle(box, radius=8 * s, fill=fill, outline=stroke, width=s * 3 // 2)
        total = len(b.lines) * LINE_H * s
        y = b.y * s + (8 * s if b.top else (b.h * s - total) / 2)
        for i, line in enumerate(b.lines):
            f = bold if i == 0 else reg
            wdt = f.getlength(line)
            g.text((b.x * s + (b.w * s - wdt) / 2, y), line, font=f, fill="#1F2933")
            y += LINE_H * s
    for a in d.arrows:
        pts = [(x * s, y * s) for x, y in d.points(a)]
        g.line(pts, fill="#3E4C59", width=s * 3 // 2, joint="curve")
        (x0, y0), (x1, y1) = pts[-2], pts[-1]
        _head(g, x0, y0, x1, y1, s)
        if a.label:
            mx = (pts[0][0] + pts[1][0]) / 2
            my = (pts[0][1] + pts[1][1]) / 2
            wdt = small.getlength(a.label)
            g.rectangle([mx - wdt / 2 - 3 * s, my - 8 * s, mx + wdt / 2 + 3 * s, my + 8 * s], fill="white")
            g.text((mx - wdt / 2, my - 7 * s), a.label, font=small, fill="#3E4C59")
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, optimize=True)


def _head(g, x0, y0, x1, y1, s):
    import math

    ang = math.atan2(y1 - y0, x1 - x0)
    L, W = 9 * s, 4.5 * s
    bx, by = x1 - L * math.cos(ang), y1 - L * math.sin(ang)
    g.polygon(
        [(x1, y1), (bx + W * math.sin(ang), by - W * math.cos(ang)), (bx - W * math.sin(ang), by + W * math.cos(ang))],
        fill="#3E4C59",
    )


def write_all(out_dir: Path, makers=None) -> list[Diagram]:
    out_dir.mkdir(parents=True, exist_ok=True)
    made = []
    for make in (makers or ALL):
        d = make()
        check_fit(d)
        (out_dir / f"{d.key}.drawio").write_text(to_drawio(d), encoding="utf-8")
        to_png(d, out_dir / f"{d.key}.png")
        made.append(d)
    return made


if __name__ == "__main__":
    import sys

    for d in write_all(Path(sys.argv[1] if len(sys.argv) > 1 else "docs/report/figures")):
        print("wrote", d.key)
    for d in write_all(Path("docs/report/paper/figures"), ALL_PAPER):
        print("wrote paper", d.key)
