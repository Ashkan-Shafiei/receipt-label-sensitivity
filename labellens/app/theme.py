"""Every colour and size of LabelLens in one place (light and dark).

Categorical slots follow the validated reference order of the data-visualisation method (blue, orange, aqua, yellow,
magenta, green, violet, red); identity is never colour alone: every series is also labelled directly.
One accent (blue) plus neutral greys for everything that is not data.
"""

FONT = "Inter, 'Segoe UI', system-ui, -apple-system, sans-serif"
BASE_SIZE = 15

MODES = {
    "light": {
        "surface": "#ffffff", "surface_2": "#f6f7f9", "border": "#d9dde3", "grid": "#eceef1",
        "text": "#191919", "text_2": "#5c6166", "accent": "#257de0", "accent_soft": "#cce3fd",
        "categorical": ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"],
        "sequential": ["#eef5fe", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"],
        "neutral_mark": "#9aa1a9",
    },
    "dark": {
        "surface": "#191919", "surface_2": "#222324", "border": "#3a3c3f", "grid": "#2b2d30",
        "text": "#efefef", "text_2": "#a3a8ad", "accent": "#338ced", "accent_soft": "#1757ac",
        "categorical": ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"],
        "sequential": ["#222a35", "#0e3d7e", "#0f4a96", "#1757ac", "#2370cd", "#338ced", "#6aabf1", "#b6d5f8"],
        "neutral_mark": "#6b7178",
    },
}

# Anomaly classes in a fixed order (colour follows the class, never its rank).
CLASS_ORDER = ("clean", "style conflict", "suspected label error", "hard or ambiguous")


def colours(mode):
    return MODES["dark" if mode == "dark" else "light"]


def class_colour(name, mode):
    c = colours(mode)
    return {"clean": c["neutral_mark"], "style conflict": c["categorical"][0],
            "suspected label error": c["categorical"][1], "hard or ambiguous": c["categorical"][3]}[name]


CSS = """
:root { --ll-space: 12px; }
.gradio-container { font-family: %(font)s; font-size: %(size)spx; max-width: min(1200px, 100vw) !important; margin: auto; }
.gradio-container .main { max-width: 100%% !important; }
.ll-cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: var(--ll-space); }
.tab-container, [role="tablist"] { flex-wrap: wrap !important; overflow: visible !important; }
.gradio-container, .gradio-container .main, .gradio-container .wrap { min-width: 0 !important; }
.ll-scroll { max-width: calc(min(1200px, 100vw) - 40px) !important; min-width: 0 !important; overflow-x: auto !important; }
.ll-scroll .table-wrap, .ll-scroll table { max-width: none; }
.ll-card { border: 1px solid var(--border-color-primary); border-radius: 10px; padding: 14px 16px; background: var(--block-background-fill); }
.ll-card .v { font-size: 1.55rem; font-weight: 650; line-height: 1.2; color: var(--body-text-color); white-space: nowrap; }
.ll-card .k { font-size: .85rem; color: var(--body-text-color); opacity: .72; margin-top: 2px; }
.ll-head { grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); margin-bottom: var(--ll-space); }
.ll-head .ll-card { border-top: 4px solid %(accent)s; padding: 16px 20px; }
.ll-head .ll-card .v { font-size: 2.3rem; color: %(accent)s; }
.ll-details { grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); }
.ll-details .ll-card { padding: 8px 14px; }
.ll-details .ll-card .v { font-size: 1.15rem; }
.ll-findings { margin-top: 18px; }
.ll-findings h3 { margin: 0 0 6px; font-size: 1.05rem; }
.ll-findings ul { margin: 0; padding-left: 20px; }
.ll-findings li { margin: 4px 0; }
footer { display: none !important; }
@media (max-width: 640px) {
  .ll-options .form { flex-direction: column !important; }
  .ll-options .form > * { width: 100%% !important; flex: none !important; }
}
.ll-note { border-left: 3px solid %(accent)s; padding: 8px 12px; background: var(--block-background-fill); border-radius: 4px; }
.ll-warn { border-left: 3px solid #f2a600; padding: 8px 12px; border-radius: 4px; }
.ll-empty { color: var(--body-text-color-subdued); padding: 24px; text-align: center; border: 1px dashed var(--border-color-primary); border-radius: 8px; }
@media (max-width: 640px) { .ll-card .v { font-size: 1.35rem; } }
""" % {"font": FONT, "size": BASE_SIZE, "accent": MODES["light"]["accent"]}
