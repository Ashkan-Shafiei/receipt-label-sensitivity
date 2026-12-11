"""Regenerate the README's results table and charts from the saved result files (never typed by hand).

Writes docs/interval-chart.png (paper results), docs/benchmark-chart.png (if the extract benchmark ran) and replaces
the text between <!-- results:start --> and <!-- results:end --> in README.md.
Usage: python scripts/readme_assets.py
"""

import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app import theme  # noqa: E402
from labellens.results import load, model_table  # noqa: E402

RESULTS = ROOT.parent / "docs/results"
NAMES = {"qwen3vl-8b": "Qwen3-VL-8B (4-bit)", "qwen3vl-2b": "Qwen3-VL-2B", "internvl25-2b": "InternVL2.5-2B",
         "llava-ov-7b": "LLaVA-OV-7B (NF4)", "smolvlm2-2b": "SmolVLM2-2.2B"}


def interval_chart(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    c = theme.colours("light")
    rows = sorted(rows, key=lambda r: r["strict"])
    fig, ax = plt.subplots(figsize=(7.2, 3.3), dpi=160)
    for y, r in enumerate(rows):
        lo, hi = 100 * r["strict"], 100 * r["lenient"]
        ax.plot([lo, hi], [y, y], color=c["accent"], lw=6, solid_capstyle="round", zorder=2)
        ax.errorbar([lo], [y], xerr=[[lo - 100 * r["strict95"][0]], [100 * r["strict95"][1] - lo]], fmt="o",
                    color=c["accent"], ecolor=c["text_2"], elinewidth=1, capsize=3, ms=7, zorder=3)
        ax.errorbar([hi], [y], xerr=[[hi - 100 * r["lenient95"][0]], [100 * r["lenient95"][1] - hi]], fmt="o",
                    mfc="white", color=c["accent"], ecolor=c["text_2"], elinewidth=1, capsize=3, ms=7, mew=2, zorder=3)
        ax.text(100 * r["lenient95"][1] + 0.6, y, f"{lo:.1f}–{hi:.1f}", va="center", fontsize=9, color=c["text_2"])
    ax.set_yticks(range(len(rows)), [NAMES.get(r["model"], r["model"]) for r in rows], fontsize=9)
    ax.set_xlabel("exact match (%) · filled = strict (both label sets), open = lenient (either)", fontsize=8.5,
                  color=c["text_2"])
    widths = [100 * r["width"] for r in rows]
    ax.set_title(f"Each model's score moves {min(widths):.1f}–{max(widths):.1f} points with the choice of label set",
                 loc="left", fontsize=10.5)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="x", color=c["grid"], zorder=0)
    ax.tick_params(colors=c["text_2"], labelsize=8.5)
    ax.set_xlim(min(100 * r["strict95"][0] for r in rows) - 2, max(100 * r["lenient95"][1] for r in rows) + 9)
    fig.text(0.01, 0.01, "1,005 ReceiptBench twins, 2,396 fields; 95% bootstrap intervals over receipts.",
             fontsize=7.5, color=c["text_2"])
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def benchmark_chart(bench, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    c = theme.colours("light")
    ok = {k: v for k, v in bench["models"].items() if "p50_ms" in v}
    if not ok:
        return False
    fig, ax = plt.subplots(figsize=(6.4, 2.4), dpi=160)
    labels = [v["label"] for v in ok.values()]
    for y, v in enumerate(ok.values()):
        ax.barh(y, v["p95_ms"], color=c["accent_soft"], height=0.5, zorder=2)
        ax.barh(y, v["p50_ms"], color=c["accent"], height=0.5, zorder=3)
        ax.text(v["p95_ms"] * 1.02, y, f"p50 {v['p50_ms']:.0f} ms · p95 {v['p95_ms']:.0f} ms · "
                f"{v['receipts_per_minute']:.1f}/min", va="center", fontsize=8, color=c["text_2"])
    ax.set_yticks(range(len(labels)), labels, fontsize=9)
    ax.set_xlabel("latency per receipt (ms), one request at a time", fontsize=8.5, color=c["text_2"])
    ax.set_title(f"Extract latency on {bench['sample']} receipts (dark = median, light = 95th percentile)",
                 loc="left", fontsize=10)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.set_xlim(0, max(v["p95_ms"] for v in ok.values()) * 1.9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return True


def table_md(rows, analysis):
    st = analysis["styles recomputed"]
    lines = [f"Answers that flip between right and wrong with the label set: **{100 * st['T1']['estimate']:.1f} points**, "
             f"99% interval [{100 * st['T1']['interval'][0]:.1f}, {100 * st['T1']['interval'][1]:.1f}] (T1). "
             f"Significant ranking reversals: **{st['T2']['significant reversals']} of {st['T2']['pairs']}** model pairs (T2).",
             "", "| Model | Under source labels (A) % | Under ReceiptBench labels (B) % | Strict % [95%] | Lenient % [95%] | Width |",
             "|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: -r["strict"]):
        lines.append(f"| {NAMES.get(r['model'], r['model'])} | {100 * r['A']:.1f} | {100 * r['B']:.1f} | "
                     f"{100 * r['strict']:.1f} [{100 * r['strict95'][0]:.1f}, {100 * r['strict95'][1]:.1f}] | "
                     f"{100 * r['lenient']:.1f} [{100 * r['lenient95'][0]:.1f}, {100 * r['lenient95'][1]:.1f}] | "
                     f"{100 * r['width']:.1f} |")
    return "\n".join(lines)


def bench_md(bench):
    if not bench:
        return "Extract benchmark: not run yet."
    lines = ["| Model | p50 ms | p95 ms | Receipts/min | Peak GPU memory MiB | Exact match % (company, date, total) |",
             "|---|---|---|---|---|---|"]
    for v in bench["models"].values():
        if "p50_ms" not in v:
            lines.append(f"| {v.get('label', '?')} | failed: {v.get('error', 'did not run')[:80]} | | | | |")
            continue
        em = v["exact_match"]
        precision = {"float16": "FP16", "bfloat16": "BF16"}.get(v.get("dtype", "bfloat16"), v.get("dtype"))
        lines.append(f"| {v['label'].replace(' (BF16)', '')} in {precision} | {v['p50_ms']:.0f} | {v['p95_ms']:.0f} | {v['receipts_per_minute']:.1f} | "
                     f"{v['peak_vram_mib']:.0f} | {100 * v['exact_match_all_fields']:.1f} ({100 * em['company']:.1f}, "
                     f"{100 * em['date']:.1f}, {100 * em['total']:.1f}) |")
    gpu = (bench.get("gpu") or "not recorded").split(" (UUID")[0].replace("GPU 0: ", "")
    lines.append(f"\n{bench['sample']} fixed receipts (seed {bench['seed']}), GPU: {gpu}. "
                 "Peak memory includes the share vLLM reserves.")
    return "\n".join(lines)


def main():
    analysis = load(RESULTS)
    rows = model_table(RESULTS)
    (ROOT / "docs").mkdir(exist_ok=True)
    interval_chart(rows, ROOT / "docs/interval-chart.png")
    bench_path = RESULTS / "labellens-benchmark.json"
    bench = json.loads(bench_path.read_text()) if bench_path.is_file() else None
    has_chart = bool(bench) and benchmark_chart(bench, ROOT / "docs/benchmark-chart.png")
    block = (table_md(rows, analysis) + "\n\n![Interval per model](docs/interval-chart.png)\n\n### Extract benchmark\n\n"
             + bench_md(bench) + ("\n\n![Extract latency](docs/benchmark-chart.png)" if has_chart else ""))
    readme = ROOT / "README.md"
    text = readme.read_text()
    text = re.sub(r"<!-- results:start -->.*<!-- results:end -->",
                  "<!-- results:start -->\n" + block.replace("\\", "\\\\") + "\n<!-- results:end -->", text, flags=re.S)
    readme.write_text(text)
    print("README results and charts regenerated")


if __name__ == "__main__":
    main()
