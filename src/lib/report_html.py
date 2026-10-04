"""
report_html.py - self-contained HTML report writer.

write_report(sections, path) renders one HTML file: a block per section, each
with a title, a row of KPI cards, and its charts below. The layout borrows the
dark "trading terminal" look (KPI card strip + bordered chart cards) from the
owner's backtrader framework at
_framework/gqh-webull-backtrader-starter/webull_bt/visualize.py, recolored to
this project's validated dark chart palette (dataviz skill) so it lines up
with plots.py's PNGs instead of introducing a second, unrelated color scheme.

"Self-contained" means everything except the plotly.js library itself (loaded
once from a CDN, same as the borrowed framework does) is inlined into the one
HTML file: PNGs are embedded as base64 data URIs, so the report can be
emailed or moved on its own with no sibling "images/" folder.
"""
from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------- theme
# Dark-mode slots, validated default palette (dataviz skill) -- the same
# system plots.py's light-mode PNGs draw from, just the dark steps.
_THEME = {
    "bg": "#1a1a19",
    "panel": "#232322",
    "border": "#383835",
    "text": "#ffffff",
    "muted": "#c3c2b7",
    "good": "#0ca30c",
    "critical": "#d03b3b",
}


def _fmt_kpi(value: Any) -> str:
    """Generic KPI value formatting. Pass an already-formatted string (e.g.
    '12.3%', '-4.1 bps') for anything that needs a unit -- this only
    prettifies bare numbers (thousands separators / 4 significant figures)."""
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, float):
        return f"{value:,.4g}"
    return str(value)


def _kpi_class(value: Any) -> str:
    """Color a KPI green/red by sign when the value is numeric; blank otherwise
    (text KPIs, or a pre-formatted string the caller chose not to color)."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return ""
    if v == 0:
        return ""
    return "pos" if v > 0 else "neg"


def _kpi_cards_html(kpis: dict) -> str:
    if not kpis:
        return ""
    cards = [
        f'<div class="kpi-card"><div class="kpi-label">{label}</div>'
        f'<div class="kpi-value {_kpi_class(value)}">{_fmt_kpi(value)}</div></div>'
        for label, value in kpis.items()
    ]
    return f'<div class="kpi-grid">{"".join(cards)}</div>'


def _image_to_data_uri(src) -> str:
    """Load a PNG (file path or raw bytes) and return a base64 data: URI."""
    raw = bytes(src) if isinstance(src, (bytes, bytearray)) else Path(src).read_bytes()
    return "data:image/png;base64," + base64.b64encode(raw).decode("ascii")


def _plot_fragment(item, first_plotly: list) -> str:
    """Render one plot item to an HTML fragment: a plotly Figure (duck-typed
    via `to_html`), or a PNG path/bytes. `first_plotly` is a 1-element
    mutable flag so only the FIRST plotly figure in the whole report pulls in
    plotly.js (via CDN) -- every later figure reuses it, instead of
    repeating the library once per chart."""
    if hasattr(item, "to_html"):
        html = item.to_html(include_plotlyjs=("cdn" if first_plotly[0] else False), full_html=False)
        first_plotly[0] = False
        return html
    uri = _image_to_data_uri(item)
    return f'<img src="{uri}" alt="" style="max-width:100%;height:auto;display:block;" />'


def _section_html(section: dict, first_plotly: list) -> str:
    title = section.get("title", "")
    kpis = section.get("kpis") or {}
    # "plots" is the primary field; "figures"/"images" are accepted synonyms
    # so a caller may keep plotly figures and PNG paths in separate lists.
    plots = list(section.get("plots") or []) + list(section.get("figures") or []) + list(section.get("images") or [])
    cards = "\n".join(
        f'<div class="chart-card"><div class="chart-card-body">{_plot_fragment(p, first_plotly)}</div></div>'
        for p in plots
    )
    return f"""<div class="section">
  <div class="section-title">{title}</div>
  {_kpi_cards_html(kpis)}
  {cards}
</div>"""


def _page_html(title: str, sections_html: str) -> str:
    t = _THEME
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>{title}</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 24px; background: {t['bg']}; color: {t['text']};
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  }}
  .report-title {{ font-size: 22px; font-weight: 600; margin: 0 0 20px; }}
  .section {{ margin-bottom: 34px; }}
  .section-title {{
    font-size: 16px; font-weight: 600; margin: 0 0 12px; padding-bottom: 8px;
    border-bottom: 1px solid {t['border']};
  }}
  .kpi-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
    gap: 12px; margin-bottom: 18px;
  }}
  .kpi-card {{ background: {t['panel']}; border: 1px solid {t['border']}; border-radius: 10px; padding: 12px 14px; }}
  .kpi-label {{ color: {t['muted']}; font-size: 12px; margin-bottom: 6px; letter-spacing: .3px; }}
  .kpi-value {{ font-size: 17px; font-weight: 600; }}
  .kpi-value.pos {{ color: {t['good']}; }}
  .kpi-value.neg {{ color: {t['critical']}; }}
  .chart-card {{
    background: {t['panel']}; border: 1px solid {t['border']}; border-radius: 12px;
    padding: 10px; margin-bottom: 14px;
  }}
</style>
</head>
<body>
  <div class="report-title">{title}</div>
  {sections_html}
</body>
</html>"""


def write_report(sections: list, path, title: str = "Backtest Report") -> Path:
    """Write a self-contained HTML report to `path`. Returns the Path written.

    sections : list of {"title": str, "kpis": dict, "plots": list}.
        - "kpis": label -> value (numbers are auto-formatted; pass a
          pre-formatted string, e.g. "12.3%", when a unit matters).
        - "plots": each item is a plotly Figure OR a PNG path/bytes (e.g. a
          Path returned by plots.py). "figures"/"images" are accepted as
          synonyms for "plots" and merged in.
    """
    first_plotly = [True]
    sections_html = "\n".join(_section_html(s, first_plotly) for s in sections)
    page = _page_html(title, sections_html)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page, encoding="utf-8")
    return path
