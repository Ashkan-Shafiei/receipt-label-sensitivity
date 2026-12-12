"""LabelLens: audit how much a benchmark score depends on the label set, and triage label anomalies.

Audit mode runs on CPU from a CSV (see labellens.core.table). Extract mode talks to the GPU service (service/) when
LABELLENS_EXTRACT_URL is set. Run: python -m app.main  (from the labellens/ folder).
"""

import html
import json
import os
from pathlib import Path

import gradio as gr

from app import charts, export, theme
from labellens.core import anomaly, report, table
from labellens.results import load as load_results, model_table

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = {"Synthetic example (with log-probabilities)": ROOT / "examples/synthetic-receipts.csv",
            "Synthetic example (answers only)": ROOT / "examples/synthetic-receipts-no-logprobs.csv"}
RESULTS = Path(os.environ.get("LABELLENS_RESULTS", ROOT.parent / "docs/results"))
EXTRACT_URL = os.environ.get("LABELLENS_EXTRACT_URL", "").rstrip("/")
NOTE = ("Flags are <b>candidates for human review</b>, not verified label errors. LabelLens measures how much a score "
        "depends on the label set; it does not decide which label set is correct.")


def card(value, key):
    return f'<div class="ll-card"><div class="v">{html.escape(str(value))}</div><div class="k">{html.escape(key)}</div></div>'


def cards(s):
    if s.get("empty"):
        return f'<div class="ll-empty">{html.escape(s["reason"])}</div>'
    f = s["flip"]
    widths = [v["flip"]["estimate"] for v in s["scores"].values()]
    robust = len([x for x in s["robust"]["robustly ranked"] if x["robust with 95% support"]])
    tau = s["stability"]["Kendall tau-b"]
    low, high = (100 * x for x in f["interval"])
    headline = [card(f"{100 * f['estimate']:.1f}%", f"answers that flip with the label set [{low:.1f}, {high:.1f}]"),
                card(f"{100 * min(widths):.1f}\u2013{100 * max(widths):.1f}", "points between strict and lenient"),
                card(f"{robust} of {s['robust']['pairs']}", "model pairs robustly ordered")]
    differ = 100 * s['contested fields'] / max(s['consensus fields'] + s['contested fields'], 1)
    details = [card(f"{s['items']:,}", "items (documents)"), card(f"{s['fields']:,}", "fields scored"),
               card(len(s["models"]), "models"), card(f"{differ:.1f}%", "fields whose two labels differ"),
               card("–" if tau is None else f"{tau:.2f}", "Kendall tau-b, ranking A vs B")]
    findings = "".join(f"<li>{html.escape(x)}</li>" for x in report.takeaways(s).values())
    return (f'<div class="ll-cards ll-head">{"".join(headline)}</div>'
            f'<div class="ll-cards ll-details">{"".join(details)}</div>'
            f'<div class="ll-findings"><h3>Main findings</h3><ul>{findings}</ul></div>')


def warnings_html(t, s):
    notes = list(t.warnings)
    if s.get("consensus only"):
        notes.append("Consensus subset: only fields whose two labels agree are scored, so strict = lenient here.")
    return "".join(f'<div class="ll-warn">{html.escape(n)}</div>' for n in notes)


def paper_results_md():
    rows = model_table(RESULTS)
    if not rows:
        return "The saved result file is not available in this deployment."
    r = load_results(RESULTS)
    st = r["styles recomputed"]
    lines = [f"{len(st['models'])} models on {st['T1']['items']:,} ReceiptBench receipts that are copies of WildReceipt, "
             f"CORU or SROIE images, scored against both label sets ({st['fields']:,} fields). Answers that flip: "
             f"**{100 * st['T1']['estimate']:.1f} points**, 99% [{100 * st['T1']['interval'][0]:.1f}, "
             f"{100 * st['T1']['interval'][1]:.1f}]; {st['T2']['significant reversals']} significant reversals among "
             f"{st['T2']['pairs']} model pairs.\n",
             "| Model | Under A % | Under B % | Strict % [95%] | Lenient % [95%] | Width |", "|---|---|---|---|---|---|"]
    for x in rows:
        lines.append(f"| {x['model']} | {100 * x['A']:.1f} | {100 * x['B']:.1f} | {100 * x['strict']:.1f} "
                     f"[{100 * x['strict95'][0]:.1f}, {100 * x['strict95'][1]:.1f}] | {100 * x['lenient']:.1f} "
                     f"[{100 * x['lenient95'][0]:.1f}, {100 * x['lenient95'][1]:.1f}] | {100 * x['width']:.1f} |")
    lines.append("\nSource: `docs/results/lsens-analysis.json` (numbers also in `docs/results/DIGEST.md`).")
    return "\n".join(lines)


def load_table(upload, example):
    """Returns (Table or None, status html)."""
    try:
        if upload is not None:
            path = upload if isinstance(upload, str) else upload.name
            return table.read(Path(path).read_bytes()), f"Loaded {html.escape(Path(path).name)}."
        return table.read(EXAMPLES[example].read_text()), f"Loaded the {html.escape(example.lower())}."
    except table.TableError as error:
        return None, f'<div class="ll-warn">Could not read the file: {html.escape(str(error))}</div>'
    except (OSError, UnicodeDecodeError) as error:
        return None, f'<div class="ll-warn">Could not open the file ({html.escape(type(error).__name__)}).</div>'


def audit(t, consensus_only, mode):
    """All Audit outputs for one table (pure function: tested without a browser)."""
    if t is None:
        blank = charts.empty("Load a CSV or an example to begin.", mode)
        return ('<div class="ll-empty">No data loaded.</div>', "", *[""] * 4, blank, blank, blank, blank, [], None, None)
    s = report.summary(t, consensus_only=consensus_only)
    if s.get("empty"):
        blank = charts.empty(s["reason"], mode)
        return (cards(s), warnings_html(t, s), *[""] * 4, blank, blank, blank, blank, [], None, None)
    words = report.takeaways(s)
    rows = report.disagreements(t)
    heads = [f"### {words[k]}" for k in ("forest", "slope", "heatmap", "breakdown")]
    return (cards(s), warnings_html(t, s), *heads, charts.forest(s, None, mode), charts.slope(s, None, mode),
            charts.heatmap(s, None, mode), charts.breakdown(s, None, mode),
            [[r[k] for k in ("item", "field", "group", "label A", "label B", "kind", "models matching A",
                             "models matching B", "models matching neither")] for r in rows],
            export.json_file(s, rows), export.pdf_file(s, rows, words))


QUEUE_COLUMNS = ["score", "class", "item", "field", "group", "agree", "S2 conf.", "S3 margin", "rules", "reason"]
QUEUE_WIDTHS = ["70px", "130px", "110px", "80px", "100px", "70px", "80px", "85px", "120px", "420px"]


def anomalies(t, k_min, threshold, mode):
    if t is None:
        return ('<div class="ll-empty">No data loaded.</div>', "", charts.empty("No data loaded.", mode), [], None)
    n_models = len(t.models)
    k_min = max(1, min(int(k_min), n_models))
    tr = anomaly.triage(t, k_min=k_min, threshold=threshold)
    suspects = tr["counts"]["all"]["suspected label error"]
    flagged = tr["flagged"]
    mode_note = ("Score: consensus + confidence + label likelihood (S1, S2, S3)." if t.has_logprobs else
                 "No log-probability columns: the score uses <b>model consensus only</b> (S1). Add answer_logprob, "
                 "label_a_logprob and label_b_logprob to use confidence and label likelihood.")
    status = (f'<div class="ll-note">{NOTE}<br>{mode_note}<br>At least <b>{int(k_min)} of {n_models}</b> models must '
              f'agree for a consensus. Score threshold <b>{threshold:.2f}</b>: <b>{len(flagged)}</b> of '
              f'{len(tr["records"])} fields flagged ({100 * len(flagged) / len(tr["records"]):.1f}% coverage).</div>')
    title = f"{suspects} field(s) where {int(k_min)}+ of {n_models} models agree on a value matching neither label"
    queue = [[round(r["score"], 3), r["class"], r["item_id"], r["field"], r["group"],
              f"{r['consensus size']} of {n_models}",
              "–" if r["S2"] is None else round(r["S2"], 2), "–" if r["S3"] is None else round(r["S3"], 2),
              "; ".join(f"{w}: {x}" for w in "AB" for x in r["plausibility"][w]) or "–", r["reason"]]
             for r in flagged[:500]]
    return status, f"### {title}", charts.classes(tr["counts"], None, mode), queue, export.queue_csv(flagged)


def calibrated(upload):
    if upload is None:
        return ("No human review loaded. When the author has reviewed the sample, load "
                "`lsens-anomaly-review.json` here to see the calibrated threshold, its precision and coverage.", None)
    try:
        r = json.loads(Path(upload if isinstance(upload, str) else upload.name).read_text())
        th = r["threshold"]
    except (OSError, ValueError, KeyError):
        return "This file is not a LabelLens review result.", None
    if th.get("threshold") is None:
        return "No threshold reached a 70% lower bound on precision in the calibration half.", None
    w = th.get("test wilson95") or [None, None]
    text = (f"Calibrated threshold **{th['threshold']:.3f}** (calibration half). Test half: precision "
            f"**{100 * (th.get('test precision') or 0):.1f}%** [{100 * (w[0] or 0):.1f}, {100 * (w[1] or 0):.1f}] on "
            f"{th['test flagged']} flagged fields; coverage **{100 * (th.get('coverage') or 0):.1f}%** of all fields. "
            "Reviewed by a person; 100 items per half give wide intervals.")
    return text, th["threshold"]


def steering_models():
    """Models for which the pre-registered D3 test showed steering (T3 passed)."""
    r = load_results(RESULTS)
    d3 = (r or {}).get("D3", {})
    return [m for m, e in d3.get("models", {}).items() if e.get("T3", {}).get("passed")] if d3.get("available") else []


STUDY_NAMES = {"Qwen3-VL-2B (BF16)": "qwen3vl-2b", "Qwen3-VL-8B (4-bit)": "qwen3vl-8b"}


def extract(image, model, style):
    import time

    import httpx

    if not EXTRACT_URL:
        return [], "Extract mode is not connected. Start the GPU profile (see README) and set LABELLENS_EXTRACT_URL."
    if image is None:
        return [], "Upload a receipt image first."
    note = ""
    if style and style != "standard" and STUDY_NAMES.get(model) not in steering_models():
        style, note = "standard", " · style switch not available for this model (steering not shown in D3)"
    began = time.monotonic()
    try:
        with open(image, "rb") as stream:
            response = httpx.post(f"{EXTRACT_URL}/extract", files={"image": stream},
                                  data={"model": model, "style": style or "standard"}, timeout=120)
        response.raise_for_status()
        out = response.json()
    except httpx.HTTPError as error:
        return [], f"The extraction service did not answer ({html.escape(type(error).__name__)})."
    fields = [[k, v] for k, v in out["fields"].items()]
    meta = (f"Model **{out['model'].replace(' (BF16)', '')}** · service latency **{out['latency_ms']:.0f} ms** · round trip "
            f"{1000 * (time.monotonic() - began):.0f} ms · GPU memory in use {out.get('vram_mib') or '–'} MiB{note}")
    return fields, meta


def build():
    steer = steering_models()
    # Offer only the models the service has loaded (same variable as the service; default: both).
    loaded = [k.strip() for k in os.environ.get("LABELLENS_MODELS", "2b,8b").split(",")]
    names = {"2b": ("Qwen3-VL-2B", "Qwen3-VL-2B (BF16)"), "8b": ("Qwen3-VL-8B (4-bit)", "Qwen3-VL-8B (4-bit)")}
    choices = [v for k, v in names.items() if k in loaded] or list(names.values())  # (shown, sent to the service)
    with gr.Blocks(title="LabelLens", analytics_enabled=False) as demo:
        table_state = gr.State(None)
        gr.Markdown("# LabelLens\nHow much of a benchmark score belongs to the label set? Pick an example, or upload a "
                    "CSV with these columns: `item_id, field, model, answer, label_set_A, label_set_B`")
        with gr.Row(equal_height=True):
            upload = gr.File(label="Your CSV file",
                             file_types=[".csv"], height=170, scale=2)
            with gr.Column(scale=3):
                example = gr.Radio(list(EXAMPLES), value=list(EXAMPLES)[0], label="Or use an example (synthetic data)")
                with gr.Row(equal_height=True, elem_classes=["ll-options"]):
                    consensus = gr.Checkbox(label="Only fields whose two labels agree", value=False,
                                            scale=3, min_width=260)
                    mode = gr.Radio(["light", "dark"], value="light", label="Theme", scale=2, min_width=200)
        status = gr.HTML()
        with gr.Tabs():
            with gr.Tab("Summary"):
                summary_cards = gr.HTML()
                summary_warn = gr.HTML()
                with gr.Accordion("Results of the paper (saved result file)", open=False):
                    gr.Markdown(paper_results_md())
            with gr.Tab("Intervals"):
                forest_head = gr.Markdown()
                forest = gr.Plot(label="Strict and lenient score per model", show_label=False)
            with gr.Tab("Rankings"):
                slope_head = gr.Markdown()
                slope = gr.Plot(label="Ranking under label set A and B", show_label=False)
            with gr.Tab("Agreement"):
                heat_head = gr.Markdown()
                heat = gr.Plot(label="Agreement of the two label sets", show_label=False)
            with gr.Tab("Disagreements"):
                kinds_head = gr.Markdown()
                kinds = gr.Plot(label="Kinds of disagreement", show_label=False)
            with gr.Tab("Table"):
                grid = gr.Dataframe(headers=["item", "field", "group", "label A", "label B", "kind", "match A",
                                             "match B", "neither"], wrap=True,
                                    column_widths=["90px", "80px", "100px", "220px", "220px", "190px", "80px", "80px",
                                                   "80px"],
                                    label="Fields whose two labels differ (match A / B / neither = number of models whose answer matches)",
                                    elem_classes=["ll-scroll"])
                with gr.Row():
                    json_out = gr.DownloadButton("Download JSON")
                    pdf_out = gr.DownloadButton("Download one-page PDF")
            with gr.Tab("Anomalies"):
                with gr.Row():
                    k_min = gr.Slider(1, 5, value=4, step=1, label="Models that must agree (k); default 80% of the models")
                    threshold = gr.Slider(0, 1, value=0.9, step=0.01, label="Score threshold for the review queue")
                anomaly_status = gr.HTML()
                class_head = gr.Markdown()
                class_plot = gr.Plot(label="Fields per anomaly class", show_label=False)
                queue = gr.Dataframe(headers=QUEUE_COLUMNS, wrap=True, column_widths=QUEUE_WIDTHS,
                                     label="Review queue (highest score first). S2 = mean log-probability of the "
                                           "agreeing answers; S3 = how much less likely the models find a label",
                                     elem_classes=["ll-scroll"])
                queue_csv = gr.DownloadButton("Download review queue (CSV)")
                with gr.Accordion("Calibrated threshold from a human review", open=False):
                    review = gr.File(label="lsens-anomaly-review.json", file_types=[".json"])
                    review_text = gr.Markdown(calibrated(None)[0])
            with gr.Tab("Extract", visible=bool(EXTRACT_URL)):  # needs the GPU service
                gr.Markdown("Read company, date, total and address from one receipt with a local model (GPU service). "
                            "Check each value against the image: the model does not test whether the image is a receipt "
                            "and can make values up. Fields are editable before you copy them.")
                with gr.Row():
                    image = gr.Image(type="filepath", label="Receipt image", height=560)
                    with gr.Column():
                        model = gr.Radio(choices, value=choices[0][1], label="Model")
                        style = gr.Radio(["standard", "shortest", "full"], value="standard",
                                         label="Shop-name style", visible=bool(steer))
                        run = gr.Button("Extract", variant="primary")
                        fields = gr.Dataframe(headers=["field", "value"], interactive=True, wrap=True, label="Fields")
                        meta = gr.Markdown("Extract mode is not connected." if not EXTRACT_URL else "")
        gr.HTML(f'<div class="ll-note" style="margin-top:12px">{NOTE}</div>')

        audit_outputs = [summary_cards, summary_warn, forest_head, slope_head, heat_head, kinds_head,
                         forest, slope, heat, kinds, grid, json_out, pdf_out]
        anomaly_outputs = [anomaly_status, class_head, class_plot, queue, queue_csv]

        def on_load(file, ex, cons, m, k, th):
            t, message = load_table(file, ex)
            if t is not None:
                k = report.default_k(t.models)
            slider = gr.update(minimum=1, maximum=max(len(t.models), 1) if t else 5, value=k)
            return (t, message, slider, *audit(t, cons, m), *anomalies(t, k, th, m))

        load_inputs = [upload, example, consensus, mode, k_min, threshold]
        load_outputs = [table_state, status, k_min, *audit_outputs, *anomaly_outputs]
        for trigger in (upload.change, example.change, demo.load):
            trigger(on_load, load_inputs, load_outputs)
        for trigger in (consensus.change, mode.change):
            trigger(lambda t, c, m: audit(t, c, m), [table_state, consensus, mode], audit_outputs)
        for trigger in (k_min.release, threshold.release, mode.change):
            trigger(anomalies, [table_state, k_min, threshold, mode], anomaly_outputs)
        mode.change(None, [mode], None, js="(m) => { document.body.classList.toggle('dark', m === 'dark'); }")

        def on_review(file, t, k, m):
            text, value = calibrated(file)
            th = value if value is not None else 0.9
            return (text, gr.update(value=th), *anomalies(t, k, th, m))

        review.change(on_review, [review, table_state, k_min, mode], [review_text, threshold, *anomaly_outputs])
        run.click(extract, [image, model, style], [fields, meta])
    return demo


def main():
    build().launch(server_name=os.environ.get("HOST", "127.0.0.1"), server_port=int(os.environ.get("PORT", "7860")),
                   theme=gr.themes.Base(primary_hue="blue", neutral_hue="slate",
                                        font=["Inter", "Segoe UI", "system-ui", "sans-serif"]),
                   css=theme.CSS, max_file_size="50mb")


if __name__ == "__main__":
    main()
