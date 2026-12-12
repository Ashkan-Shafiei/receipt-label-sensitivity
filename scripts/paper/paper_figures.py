"""Charts and the worked-example figure for the IEEE-format paper (paper).

    python scripts/paper/paper_figures.py [output_dir]

Needs matplotlib and Pillow (not in the project lock files). Every number is copied from
docs/results/DIGEST.md or the result file it cites (see the comment above each chart).
The receipt, the model answer and the two label sets of the worked example are CONSTRUCTED for illustration.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

BLUE, ORANGE, GREEN, RED, GREY, INK = "#2B6CA3", "#B7791F", "#2F855A", "#B0443B", "#9AA5B1", "#1F2933"
LIGHT = {"blue": "#DDEBF9", "amber": "#FFF2D8", "green": "#E2F3E5", "red": "#FBE4E1", "grey": "#F3F6F9"}
MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
MONOB = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "axes.spines.top": False,
    "axes.spines.right": False, "axes.edgecolor": "#616E7C", "axes.linewidth": 0.6,
    "pdf.fonttype": 42, "savefig.dpi": 300,
})
COL, FULL = 3.5, 7.16  # IEEE column and page width in inches


# ----------------------------------------------------------------------------- constructed receipt
def make_receipt(path: Path) -> None:
    lines = [
        ("EXAMPLE MARKET", True), ("SUPERSTORE BRANCH 3", False), ("12 TEST ROAD, 10100 TURIN", False),
        ("TEL 011 000 0000", False), ("-" * 28, False), ("01/12/2026          18:42", False), ("", False),
        ("MILK 1L                1.20", False), ("BREAD                  2.50", False),
        ("COFFEE 250G            6.40", False), ("PASTA 500G             3.90", False),
        ("CHEESE                12.00", False), ("OLIVE OIL 1L          16.00", False),
        ("-" * 28, False), ("TOTAL                 42.00", True), ("", False), ("THANK YOU", False),
    ]
    f, fb = ImageFont.truetype(MONO, 15), ImageFont.truetype(MONOB, 15)
    w, h = 340, 30 + 23 * len(lines)
    img = Image.new("RGB", (w, h), "#FDFDFB")
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, w - 1, h - 1], outline="#CBD2D9")
    y = 14
    for text, bold in lines:
        d.text((16, y), text, font=fb if bold else f, fill="#222222")
        y += 23
    img.save(path)


# ----------------------------------------------------------------------------- figure: worked example
def box(ax, x, y, w, h, fc, ec, text="", **kw):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.0,rounding_size=1.2", fc=fc, ec=ec, lw=0.8))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=INK, **kw)


def arrow(ax, x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=7, lw=0.9, color="#3E4C59"))


def worked_example(out: Path, receipt: Path) -> None:
    """Receipt -> frozen model -> comparison table with two human label sets -> scores (constructed example)."""
    from matplotlib.patches import Rectangle

    fig = plt.figure(figsize=(FULL, 3.45))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 50)
    ax.axis("off")

    def title(x, s):
        ax.text(x, 47.6, s, fontweight="bold", color=BLUE, fontsize=8, va="center")

    title(0.8, "1  Receipt image")
    title(23.5, "2  Frozen model")
    title(43, "3  Compare with two human label sets")

    # 1 receipt image
    img = np.asarray(Image.open(receipt))
    iax = fig.add_axes([0.01, 0.11, 0.185, 0.78])
    iax.imshow(img)
    iax.axis("off")

    # 2 model
    arrow(ax, 20.2, 24, 23.0, 24)
    box(ax, 23.2, 11, 15.4, 27, LIGHT["blue"], BLUE)
    ax.text(30.9, 34.6, "Small VLM", ha="center", fontweight="bold", color=INK, fontsize=8)
    ax.text(30.9, 31.6, "frozen", ha="center", color="#616E7C", fontsize=6.6)
    ax.text(30.9, 22.6, "Request:\n\u201cReturn company,\ndate and total\nas JSON.\u201d", ha="center", va="center", color=INK, fontsize=6.8,
            linespacing=1.25)
    ax.text(30.9, 13.8, "no example,\nno training", ha="center", va="center", color="#616E7C", fontsize=6.3, linespacing=1.2)

    # 3 comparison table
    arrow(ax, 38.9, 24, 42.0, 24)
    cols = [42.3, 51.8, 67.0, 83.2, 99.4]  # field | model answer | source labels | ReceiptBench labels
    top = 43.4
    heights = {"head": 5.2, "company": 9.4, "date": 5.6, "total": 5.6, "score": 6.0}
    ys, y = {}, top
    for k in ["head", "company", "date", "total", "score"]:
        ys[k] = (y - heights[k], y)
        y -= heights[k]

    def cell(c, row, fc, ec="#CBD2D9", lw=0.6):
        y0, y1 = ys[row]
        ax.add_patch(Rectangle((cols[c], y0), cols[c + 1] - cols[c], y1 - y0, fc=fc, ec=ec, lw=lw))
        return (cols[c] + cols[c + 1]) / 2, (y0 + y1) / 2

    heads = [("field", "#616E7C"), ("Model answer", "#3E4C59"), ("Source labels\n(public set)", ORANGE), ("ReceiptBench\nlabels", GREEN)]
    for c, (s, col) in enumerate(heads):
        cx, cy = cell(c, "head", col, ec="white")
        ax.text(cx, cy, s, ha="center", va="center", color="white", fontweight="bold", fontsize=6.6, linespacing=1.1)

    rows = [
        ("company", "company", "EXAMPLE MARKET", ("EXAMPLE MARKET\nSUPERSTORE BRANCH 3", False), ("EXAMPLE MARKET", True)),
        ("date", "date", "2026-12-01", ("2026-12-01", True), ("2026-12-01", True)),
        ("total", "total", "42.00", ("42.00", True), ("42.00", True)),
    ]
    for key, name, ans, (a_txt, a_ok), (b_txt, b_ok) in rows:
        flip = a_ok != b_ok
        base = LIGHT["red"] if flip else "white"
        cx, cy = cell(0, key, LIGHT["grey"])
        ax.text(cx, cy, name, ha="center", va="center", color=INK, fontsize=6.8, fontweight="bold")
        cx, cy = cell(1, key, base)
        ax.text(cx, cy, ans, ha="center", va="center", color=INK, fontsize=6.9)
        for c, (txt, ok) in ((2, (a_txt, a_ok)), (3, (b_txt, b_ok))):
            cx, cy = cell(c, key, base)
            ax.text(cx - 2.2, cy, txt, ha="center", va="center", color=INK, fontsize=5.9 if "\n" in txt else 6.9, linespacing=1.15)
            ax.text(cols[c + 1] - 1.9, cy, "\u2713" if ok else "\u2717", ha="center", va="center", color=GREEN if ok else RED,
                    fontsize=10, fontweight="bold")
    # scores
    cx, cy = cell(0, "score", LIGHT["grey"])
    ax.text(cx, cy, "score", ha="center", va="center", fontsize=6.8, fontweight="bold", color=INK)
    cx, cy = cell(1, "score", "white")
    ax.text(cx, cy, "per label set", ha="center", va="center", fontsize=6.3, color="#616E7C")
    for c, s, fc in ((2, "2 of 3 right", LIGHT["amber"]), (3, "3 of 3 right", LIGHT["green"])):
        cx, cy = cell(c, "score", fc)
        ax.text(cx, cy, s, ha="center", va="center", fontsize=7.4, fontweight="bold", color=INK)
    # flip callout
    y0, y1 = ys["company"]
    ax.add_patch(Rectangle((cols[0], y0), cols[4] - cols[0], y1 - y0, fc="none", ec=RED, lw=1.4))
    ax.annotate("one answer flips: right under one label set, wrong under the other", xy=(cols[0] + 1, y0 - 0.2),
                xytext=(cols[0] + 0.4, 8.2), color=RED, fontsize=6.9, fontweight="bold", va="center")
    ax.text(50, 1.4, "Constructed for illustration: the receipt, the answer and both label sets are invented, not measured data.",
            ha="center", color="#616E7C", fontsize=6.2, style="italic")
    fig.savefig(out / "fig-worked-example.pdf")
    fig.savefig(out / "fig-worked-example.png", dpi=200)
    plt.close(fig)


# ----------------------------------------------------------------------------- chart: effects across studies
def effects(out: Path) -> None:
    # (label, estimate, low, high, interval level, group) -- DIGEST.md sections 3, 4, 5, 8
    rows = [
        ("S3 rules + high resolution (choosing set)", 3.0, 1.3, 4.8, "95%", "acc"),
        ("S4 novel rules, synthetic pages (R-s1 vs frozen)", 17.0, 10.4, 23.7, "98.33%", "acc"),
        ("S4 fresh real documents (R-s1 vs S-s1)", -3.8, -5.8, -1.8, "98.33%", "acc"),
        ("S4 CORD and SROIE, no-harm test", 0.5, -0.8, 1.8, "95%", "acc"),
        ("S5 H1 calibrated vs base (R-s1)", 4.0, 2.7, 5.4, "97.5%", "acc"),
        ("S5 H2 calibrated vs standard (R-s1)", 1.3, -0.4, 3.0, "97.5%", "acc"),
        ("S5 H2 calibrated vs standard (R-s2)", 1.1, -0.3, 2.5, "97.5%", "acc"),
        ("S6 T1 answers flipping between label sets", 8.9, 7.7, 10.2, "99%", "flip"),
    ]
    fig, ax = plt.subplots(figsize=(COL, 2.55))
    ys = np.arange(len(rows))[::-1]
    for y, (lab, est, lo, hi, lvl, grp) in zip(ys, rows):
        c = ORANGE if grp == "flip" else (RED if hi < 0 else (GREEN if lo > 0 else GREY))
        ax.plot([lo, hi], [y, y], color=c, lw=1.6, solid_capstyle="butt")
        ax.plot(est, y, "o", color=c, ms=3.6)
        ax.text(1.02, y, f"{est:+.1f} [{lo:.1f}, {hi:.1f}]", va="center", fontsize=5.6, color=INK, transform=ax.get_yaxis_transform())
    ax.axvline(0, color="#616E7C", lw=0.7)
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows], fontsize=5.8)
    ax.set_xlim(-8, 26)
    ax.set_xlabel("difference in points")
    ax.xaxis.label.set_size(6)
    ax.grid(axis="x", color="#E4E7EB", lw=0.5)
    ax.set_axisbelow(True)
    fig.tight_layout(pad=0.4)
    fig.subplots_adjust(right=0.80)
    fig.savefig(out / "fig-effects.pdf", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


# ----------------------------------------------------------------------------- chart: legibility
def legibility(out: Path) -> None:
    # dicl-legibility.md: rendered, warned condition, 400 trials each (clear 0, blurred 80, hidden 110)
    vals = [("clear", 0.0, 0), ("blurred", 20.0, 80), ("hidden", 27.5, 110)]
    fig, ax = plt.subplots(figsize=(COL, 1.35))
    bars = ax.barh([v[0] for v in vals][::-1], [v[1] for v in vals][::-1], color=[RED, ORANGE, GREEN], height=0.55)
    for b, (_, v, n) in zip(bars, vals[::-1]):
        ax.text(v + 0.6, b.get_y() + b.get_height() / 2, f"{v:.1f}%  ({n} of 400)", va="center", fontsize=6.3)
    ax.set_xlim(0, 40)
    ax.set_xlabel("conflicting answers copied from the example (%)")
    ax.grid(axis="x", color="#E4E7EB", lw=0.5)
    ax.set_axisbelow(True)
    fig.tight_layout(pad=0.4)
    fig.savefig(out / "fig-legibility.pdf")
    plt.close(fig)


# ----------------------------------------------------------------------------- chart: label agreement
def agreement(out: Path) -> None:
    # styles-twins.md section 7 (all twins): agreement % by source and field
    data = {"WildReceipt": (61.4, 95.6, 97.3), "CORU": (82.2, 98.0, 95.6), "SROIE": (76.9, 93.5, 97.2)}
    fields = ["shop name", "date", "total"]
    fig, ax = plt.subplots(figsize=(COL, 1.9))
    x = np.arange(3)
    w = 0.26
    for i, (src, vals) in enumerate(data.items()):
        b = ax.bar(x + (i - 1) * w, vals, w, label=src, color=[BLUE, ORANGE, GREEN][i])
        for xi, v in zip(x + (i - 1) * w, vals):
            ax.text(xi, v + 1, f"{v:.1f}", ha="center", fontsize=5.4)
    ax.set_xticks(x)
    ax.set_xticklabels(fields)
    ax.set_ylim(40, 106)
    ax.set_ylabel("agreement (%)")
    ax.legend(ncol=3, loc="upper center", frameon=False, bbox_to_anchor=(0.5, 1.16))
    ax.grid(axis="y", color="#E4E7EB", lw=0.5)
    ax.set_axisbelow(True)
    fig.tight_layout(pad=0.4)
    fig.savefig(out / "fig-agreement.pdf", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


# ----------------------------------------------------------------------------- chart: per-model accuracy
def models(out: Path) -> None:
    # styles-study.md, "Twin accuracy by model": source labels %, ReceiptBench labels %
    d = {
        "WildReceipt (1511 fields)": [("Qwen3-VL-8B", 84.5, 89.0), ("Qwen3-VL-2B", 82.9, 86.2), ("InternVL2.5-2B", 81.3, 83.9),
                                      ("LLaVA-OV-7B", 80.2, 83.8), ("SmolVLM2-2.2B", 65.3, 66.4)],
        "CORU (570 fields)": [("Qwen3-VL-2B", 85.1, 83.0), ("Qwen3-VL-8B", 82.8, 82.8), ("LLaVA-OV-7B", 71.4, 71.8),
                              ("InternVL2.5-2B", 71.4, 71.1), ("SmolVLM2-2.2B", 52.8, 50.4)],
        "SROIE (315 fields)": [("Qwen3-VL-8B", 90.8, 88.6), ("InternVL2.5-2B", 87.6, 87.3), ("Qwen3-VL-2B", 83.5, 83.5),
                               ("LLaVA-OV-7B", 75.9, 79.4), ("SmolVLM2-2.2B", 54.6, 53.3)],
    }
    fig, axes = plt.subplots(1, 3, figsize=(FULL, 2.05), sharex=True)
    for ax, (title, rows) in zip(axes, d.items()):
        y = np.arange(len(rows))[::-1]
        ax.barh(y + 0.19, [r[1] for r in rows], 0.36, color=ORANGE, label="source labels")
        ax.barh(y - 0.19, [r[2] for r in rows], 0.36, color=GREEN, label="ReceiptBench labels")
        for yi, r in zip(y, rows):
            ax.text(r[1] + 0.6, yi + 0.19, f"{r[1]:.1f}", va="center", fontsize=5.3)
            ax.text(r[2] + 0.6, yi - 0.19, f"{r[2]:.1f}", va="center", fontsize=5.3)
        ax.set_yticks(y)
        ax.set_yticklabels([r[0] for r in rows], fontsize=6)
        ax.set_xlim(40, 100)
        ax.set_title(title, fontsize=7)
        ax.grid(axis="x", color="#E4E7EB", lw=0.5)
        ax.set_axisbelow(True)
        ax.set_xlabel("exact match (%)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, frameon=False, fontsize=6.3)
    fig.tight_layout(pad=0.5, rect=(0, 0, 1, 0.92))
    fig.savefig(out / "fig-models.pdf")
    plt.close(fig)


# ----------------------------------------------------------------------------- chart: whose style
def style_follow(out: Path) -> None:
    # styles-study.md: 307 fields where the two labels differ
    rows = [("Qwen3-VL-8B", 94, 155, 58), ("Qwen3-VL-2B", 97, 136, 74), ("InternVL2.5-2B", 90, 126, 91),
            ("LLaVA-OV-7B", 69, 136, 102), ("SmolVLM2-2.2B", 82, 81, 144)]
    fig, ax = plt.subplots(figsize=(COL, 1.85))
    y = np.arange(len(rows))[::-1]
    left = np.zeros(len(rows))
    for k, (name, c) in enumerate([("source style only", ORANGE), ("ReceiptBench style only", GREEN), ("neither", GREY)]):
        v = np.array([r[k + 1] for r in rows])
        ax.barh(y, v, 0.6, left=left, color=c, label=name)
        for yi, l, vi in zip(y, left, v):
            ax.text(l + vi / 2, yi, str(vi), ha="center", va="center", fontsize=5.8, color="white" if c != GREY else INK)
        left += v
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=6.3)
    ax.set_xlim(0, 307)
    ax.set_xlabel("fields (of 307) where the two human labels differ")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.45, 1.2), frameon=False, fontsize=5.8)
    fig.tight_layout(pad=0.4)
    fig.savefig(out / "fig-style-follow.pdf")
    plt.close(fig)



# ----------------------------------------------------------------------------- chart: [strict, lenient] interval
def intervals(out: Path) -> None:
    # DIGEST.md section 9 (pooled, 1,005 twins, 2,396 fields): strict, lenient, 95% bootstrap intervals
    rows = [("Qwen3-VL-8B", 81.0, 79.5, 82.5, 91.4, 90.2, 92.6),
            ("Qwen3-VL-2B", 79.4, 77.8, 81.0, 89.1, 87.8, 90.4),
            ("InternVL2.5-2B", 76.0, 74.5, 77.6, 85.0, 83.6, 86.5),
            ("LLaVA-OV-7B", 74.7, 73.0, 76.4, 83.2, 81.7, 84.8),
            ("SmolVLM2-2.2B", 57.5, 55.5, 59.5, 64.3, 62.4, 66.2)]
    fig, ax = plt.subplots(figsize=(COL, 1.9))
    ys = np.arange(len(rows))[::-1]
    for y, (name, s, slo, shi, l, llo, lhi) in zip(ys, rows):
        ax.plot([s, l], [y, y], color=BLUE, lw=3.2, alpha=0.35, solid_capstyle="butt")
        ax.plot([slo, shi], [y, y], color=BLUE, lw=0.9)
        ax.plot([llo, lhi], [y, y], color=BLUE, lw=0.9)
        ax.plot(s, y, "o", color=BLUE, ms=4.2)
        ax.plot(l, y, "o", mfc="white", mec=BLUE, ms=4.2, mew=1.0)
        ax.text(1.01, y, f"{s:.1f}\u2013{l:.1f}", va="center", fontsize=6, transform=ax.get_yaxis_transform())
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlim(52, 96)
    ax.set_xlabel("exact match (%), filled strict, open lenient")
    ax.grid(axis="x", color="#E4E7EB", lw=0.5)
    ax.set_axisbelow(True)
    fig.tight_layout(pad=0.4)
    fig.subplots_adjust(right=0.86)
    fig.savefig(out / "fig-intervals.pdf", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


# ----------------------------------------------------------------------------- chart: confirmed share by score quartile
def triage(out: Path) -> None:
    # DIGEST.md section 13: decided, confirmed, Wilson 95% interval per score quartile (the author's review)
    q = [(1, 22, 3, 13.6, 4.7, 33.3), (2, 35, 10, 28.6, 16.3, 45.1), (3, 49, 28, 57.1, 43.3, 70.0), (4, 50, 46, 92.0, 81.2, 96.8)]
    fig, ax = plt.subplots(figsize=(COL, 1.9))
    for i, n, c, s, lo, hi in q:
        ax.bar(i, s, 0.58, color=[GREY, GREY, BLUE, BLUE][i - 1], edgecolor="none")
        ax.plot([i, i], [lo, hi], color=INK, lw=0.9)
        ax.plot([i - 0.08, i + 0.08], [lo, lo], color=INK, lw=0.9)
        ax.plot([i - 0.08, i + 0.08], [hi, hi], color=INK, lw=0.9)
        ax.text(i, 101.5, f"{c} of {n}", ha="center", fontsize=6)
    ax.axhline(50, color=RED, lw=0.7, ls="--")
    ax.text(0.45, 51.5, "50% (T4 bound)", color=RED, fontsize=5.6)
    ax.set_xticks([1, 2, 3, 4])
    ax.set_xticklabels(["1 (lowest)", "2", "3", "4 (highest)"])
    ax.set_xlabel("quartile of the combined score (50 reviewed fields each)")
    ax.set_ylabel("confirmed problem (%)")
    ax.set_ylim(0, 110)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.grid(axis="y", color="#E4E7EB", lw=0.5)
    ax.set_axisbelow(True)
    fig.tight_layout(pad=0.4)
    fig.savefig(out / "fig-triage.pdf", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


# ----------------------------------------------------------------------------- LabelLens screenshot (synthetic data)
def labellens_screenshot(out: Path) -> None:
    src = Path("labellens/docs/screenshots/anomalies-desktop-light.png")
    im = Image.open(src).convert("RGB")
    im.crop((60, 560, im.width - 60, 1100)).save(out / "fig-labellens.png", optimize=True)


def main() -> None:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "paper/figures")
    out.mkdir(parents=True, exist_ok=True)
    receipt = out / "constructed-receipt.png"
    make_receipt(receipt)
    worked_example(out, receipt)
    effects(out)
    legibility(out)
    agreement(out)
    models(out)
    style_follow(out)
    intervals(out)
    triage(out)
    labellens_screenshot(out)
    print("figures written to", out)


if __name__ == "__main__":
    main()
