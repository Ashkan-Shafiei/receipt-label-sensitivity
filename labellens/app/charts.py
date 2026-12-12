"""Plotly figures for the Audit tabs. Titles are one-line takeaways; series are labelled directly; colours come
only from theme.py."""

import html

import plotly.graph_objects as go

from app import theme


def safe(text):
    """User text (model, group, field names) for Plotly labels: HTML-escaped and with '%' doubled-safe for templates."""
    return html.escape(str(text)).replace("%", "&#37;")


def _layout(fig, title, mode, height=380, **extra):
    c = theme.colours(mode)
    # The takeaway is shown as a heading above the chart (it wraps on phones); Plotly titles do not wrap.
    fig.update_layout(
        title={"text": title or "", "x": 0, "xanchor": "left", "font": {"size": 15, "color": c["text"]}},
        font={"family": theme.FONT, "size": 13, "color": c["text"]},
        paper_bgcolor=c["surface"], plot_bgcolor=c["surface"], height=height,
        margin={"l": 10, "r": 20, "t": 56 if title else 28, "b": 40}, showlegend=False,
        hoverlabel={"bgcolor": c["surface_2"], "font": {"color": c["text"], "family": theme.FONT}},
        **extra)
    fig.update_xaxes(gridcolor=c["grid"], zeroline=False, linecolor=c["border"], tickfont={"color": c["text_2"]})
    fig.update_yaxes(gridcolor=c["grid"], zeroline=False, linecolor=c["border"], tickfont={"color": c["text_2"]})
    return fig


def empty(message, mode):
    fig = go.Figure()
    fig.add_annotation(text=message, showarrow=False, x=0.5, y=0.5, xref="paper", yref="paper")
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return _layout(fig, "", mode, height=220)


def forest(s, title, mode):
    """[strict, lenient] per model with 95% bootstrap whiskers at each end."""
    c = theme.colours(mode)
    order = sorted(s["models"], key=lambda m: s["scores"][m]["strict"]["estimate"])
    fig = go.Figure()
    for m in order:
        v = s["scores"][m]
        lo, hi = 100 * v["strict"]["estimate"], 100 * v["lenient"]["estimate"]
        fig.add_trace(go.Scatter(x=[lo, hi], y=[safe(m)] * 2, mode="lines", line={"color": c["accent"], "width": 8},
                                 hovertemplate=f"<b>{safe(m)}</b><br>strict {lo:.1f}% · lenient {hi:.1f}%<br>"
                                               f"width {hi - lo:.1f} points<extra></extra>"))
        for key, symbol in (("strict", "circle"), ("lenient", "circle-open")):
            e = v[key]
            fig.add_trace(go.Scatter(
                x=[100 * e["estimate"]], y=[safe(m)], mode="markers",
                marker={"symbol": symbol, "size": 11, "color": c["accent"], "line": {"width": 2, "color": c["accent"]}},
                error_x={"type": "data", "symmetric": False, "color": c["text_2"], "thickness": 1.2, "width": 4,
                         "array": [100 * (e["interval"][1] - e["estimate"])],
                         "arrayminus": [100 * (e["estimate"] - e["interval"][0])]},
                hovertemplate=f"<b>{safe(m)}</b> {key}: %{{x:.1f}}% "
                              f"[{100 * e['interval'][0]:.1f}, {100 * e['interval'][1]:.1f}]<extra></extra>"))
        right = 100 * v["lenient"]["interval"][1]
        fig.add_annotation(x=right, y=safe(m), text=f"{lo:.1f}–{hi:.1f}", showarrow=False, xanchor="left", xshift=8,
                           font={"color": c["text_2"], "size": 12})
    top = max(100 * s["scores"][m]["lenient"]["interval"][1] for m in order)
    bottom = min(100 * s["scores"][m]["strict"]["interval"][0] for m in order)
    fig.update_xaxes(range=[bottom - 3, top + (top - bottom) * 0.22 + 4])
    fig.update_xaxes(title_text="exact match (%) · filled = strict (both labels), open = lenient (either)",
                     title_font={"size": 12, "color": c["text_2"]})
    return _layout(fig, title, mode, height=90 + 56 * len(order))


def slope(s, title, mode):
    """Score of each model under label set A (left) and B (right), labelled at both ends."""
    c = theme.colours(mode)
    a, b = s["stability"]["scores under A"], s["stability"]["scores under B"]
    fig = go.Figure()
    values = [100 * v for v in list(a.values()) + list(b.values())]
    gap = max((max(values) - min(values)) * 0.06, 0.4)
    left, right = _spread({m: 100 * a[m] for m in s["models"]}, gap), _spread({m: 100 * b[m] for m in s["models"]}, gap)
    for k, m in enumerate(s["models"]):
        colour = c["categorical"][k % len(c["categorical"])]
        fig.add_trace(go.Scatter(
            x=["Label set A", "Label set B"], y=[100 * a[m], 100 * b[m]], mode="lines+markers",
            line={"color": colour, "width": 2}, marker={"size": 9, "color": colour, "line": {"width": 2, "color": c["surface"]}},
            hovertemplate=f"<b>{safe(m)}</b><br>%{{x}}: %{{y:.2f}}%<extra></extra>"))
        fig.add_annotation(x="Label set B", y=right[m], text=f"{safe(m)}  {100 * b[m]:.1f}", showarrow=False,
                           xanchor="left", xshift=10, font={"color": c["text"], "size": 12})
        fig.add_annotation(x="Label set A", y=left[m], text=f"{100 * a[m]:.1f}", showarrow=False,
                           xanchor="right", xshift=-10, font={"color": c["text_2"], "size": 12})
    # Values are labelled at both ends, so tick labels would only collide with them on narrow screens.
    fig.update_yaxes(title_text="exact match (%)", title_font={"size": 12, "color": c["text_2"]}, showticklabels=False)
    fig.update_xaxes(range=[-0.45, 2.6])
    return _layout(fig, title, mode, height=420)


def _spread(positions, gap):
    """Label positions moved apart by at least ``gap`` (keeps order; lines still end at the true values)."""
    order = sorted(positions, key=lambda m: positions[m])
    placed = {}
    for m in order:
        y = positions[m]
        if placed:
            y = max(y, max(placed.values()) + gap)
        placed[m] = y
    shift = (sum(positions.values()) - sum(placed.values())) / len(placed)
    return {m: y + shift for m, y in placed.items()}


def heatmap(s, title, mode):
    c = theme.colours(mode)
    groups = sorted({v["group"] for v in s["agreement"].values()})
    fields = sorted({v["field"] for v in s["agreement"].values()})
    z, text, hover = [], [], []
    for g in groups:
        row, trow, hrow = [], [], []
        for f in fields:
            v = s["agreement"].get(f"{g}|{f}")
            row.append(None if v is None else 100 * v["agree"])
            trow.append("" if v is None else f"{100 * v['agree']:.1f}%")
            hrow.append("" if v is None else f"{safe(g)} · {safe(f)}: {100 * v['agree']:.1f}% of {v['fields']} fields agree")
        z.append(row)
        text.append(trow)
        hover.append(hrow)
    scale = [[k / (len(c["sequential"]) - 1), col] for k, col in enumerate(c["sequential"])]
    fig = go.Figure(go.Heatmap(z=z, x=[safe(f) for f in fields], y=[safe(g) for g in groups], text=text, texttemplate="%{text}", colorscale=scale,
                               zmin=0, zmax=100, xgap=2, ygap=2, customdata=hover,
                               hovertemplate="%{customdata}<extra></extra>",
                               colorbar={"title": {"text": "agree %"}, "thickness": 10,
                                         "tickfont": {"color": c["text_2"]}}))
    return _layout(fig, title, mode, height=120 + 70 * len(groups))


def breakdown(s, title, mode):
    c = theme.colours(mode)
    rows = sorted(s["kinds"], key=lambda r: r["fields"])
    if not rows:
        return empty("The two label sets never disagree.", mode)
    labels = [f"{safe(r['field'])}: {r['kind']}" for r in rows]
    fig = go.Figure(go.Bar(x=[r["fields"] for r in rows], y=labels, orientation="h", marker={"color": c["accent"]},
                           text=[r["fields"] for r in rows], textposition="outside",
                           textfont={"color": c["text_2"]},
                           hovertemplate="%{y}: %{x} fields<extra></extra>"))
    fig.update_xaxes(title_text="fields whose two labels differ", title_font={"size": 12, "color": c["text_2"]})
    return _layout(fig, title, mode, height=110 + 34 * len(rows), bargap=0.35)


def classes(counts, title, mode):
    """Stacked horizontal bars per group: fields in each anomaly class (2px gaps between segments)."""
    c = theme.colours(mode)
    groups = [g for g in counts if g != "all"] + ["all"]
    fig = go.Figure()
    for name in theme.CLASS_ORDER:
        values = [counts[g][name] for g in groups]
        fig.add_trace(go.Bar(name=name, y=[safe(g) for g in groups], x=values, orientation="h",
                             marker={"color": theme.class_colour(name, mode), "line": {"width": 2, "color": c["surface"]}},
                             hovertemplate=f"%{{y}} · {name}: %{{x}} fields<extra></extra>"))
    fig.update_layout(barmode="stack", showlegend=True,
                      legend={"orientation": "h", "y": -0.2, "font": {"color": c["text"]}, "traceorder": "normal"})
    fig.update_xaxes(title_text="fields", title_font={"size": 12, "color": c["text_2"]})
    out = _layout(fig, title, mode, height=150 + 52 * len(groups))
    out.update_layout(showlegend=True)
    return out
