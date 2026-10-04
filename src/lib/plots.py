"""
plots.py - matplotlib chart helpers for the backtest report.

Headless (Agg backend) PNG renderers used by report_html.py and by ad-hoc
scripts under src/. Every function takes plain pandas objects (no file I/O
besides the one PNG it writes), creates `path`'s parent directories as
needed, and returns `path` as a pathlib.Path -- so a caller can chain the
return value straight into report_html.write_report()'s "plots" list.

Colors are the project's validated chart palette (dataviz skill,
references/palette.md, light-mode slots) kept as module constants so every
chart here -- and report_html.py's dark-mode plotly charts -- draws from the
same hues; nothing is invented ad hoc per chart. Categorical colors are
assigned by fixed position (never recycled/reordered per chart), diverging
scales always run blue<->gray<->red with gray at the meaningful zero
midpoint, and chrome (gridlines, axis ink) stays muted so the data carries
the ink.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless: these scripts never run with a display attached
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd

# ---------------------------------------------------------------- palette
# Light-mode slots, validated default palette (see the dataviz skill).
CATEGORICAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
DIVERGING_NEG, DIVERGING_MID, DIVERGING_POS = "#e34948", "#f0efec", "#2a78d6"  # red <-> gray <-> blue
INK, INK_SECONDARY, INK_MUTED = "#0b0b0b", "#52514e", "#898781"
SURFACE, GRID, BASELINE = "#fcfcfb", "#e1e0d9", "#c3c2b7"


def _style_axes(ax) -> None:
    """Shared, recessive chrome: light gridlines, muted ticks, no top/right spine."""
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(BASELINE)
    ax.tick_params(colors=INK_SECONDARY, labelsize=9)
    ax.title.set_color(INK)
    ax.xaxis.label.set_color(INK_SECONDARY)
    ax.yaxis.label.set_color(INK_SECONDARY)


def _save(fig, path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.patch.set_facecolor(SURFACE)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    return path


def equity_and_drawdown(daily_ret_dict: dict, title: str, path) -> Path:
    """Cumulative-return + drawdown chart for one or more daily return series.

    daily_ret_dict : {label: pd.Series of daily simple returns, indexed by date}.
        Each series is plotted on its own date axis range (no reindexing/join
        is forced), so series of different length/start are fine.
    title : chart title.
    path  : PNG output path (parent dirs created).

    Two stacked panels sharing the x-axis: growth of $1 on top (one line per
    series, legend only shown for >1 series per the dataviz rule -- a single
    series needs no legend box, the title already names it), and that same
    series' own drawdown (%) below, in the same color, lightly filled.
    """
    if not daily_ret_dict:
        raise ValueError("equity_and_drawdown: daily_ret_dict is empty")

    fig, (ax_eq, ax_dd) = plt.subplots(
        2, 1, figsize=(9, 6), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]}
    )
    for i, (label, ret) in enumerate(daily_ret_dict.items()):
        ret = ret.fillna(0.0).sort_index()
        color = CATEGORICAL[i % len(CATEGORICAL)]
        cum = (1.0 + ret).cumprod()
        # Running peak never drops below the starting $1 (see metrics.drawdown_series): a loss on
        # day 1 must show as a real drawdown, not get a free pass just because it's also day 1's max.
        dd = cum / cum.cummax().clip(lower=1.0) - 1.0
        ax_eq.plot(cum.index, cum.values, color=color, linewidth=1.6, label=label)
        ax_dd.fill_between(dd.index, dd.values * 100.0, 0.0, color=color, alpha=0.25, linewidth=0)
        ax_dd.plot(dd.index, dd.values * 100.0, color=color, linewidth=1.0)

    ax_eq.axhline(1.0, color=BASELINE, linewidth=0.8, linestyle="--")
    ax_eq.set_ylabel("Growth of $1")
    ax_eq.set_title(title)
    if len(daily_ret_dict) > 1:
        ax_eq.legend(loc="upper left", frameon=False, labelcolor=INK_SECONDARY, fontsize=9)
    ax_dd.set_ylabel("Drawdown %")
    ax_dd.set_xlabel("Date")
    _style_axes(ax_eq)
    _style_axes(ax_dd)
    fig.tight_layout()
    return _save(fig, path)


def event_study(event_returns: pd.DataFrame, path, title: str = "Event study",
                 xlabel: str = "Periods relative to release", ci: float = 1.0) -> Path:
    """Mean reaction path around an information release, individual events faint behind it.

    event_returns : DataFrame indexed by relative time (e.g. hours or trading
        days relative to the release, 0 = release), one COLUMN per event
        (release date / id); values = that event's return (cumulative or
        per-period -- caller's choice, just be consistent across columns).
        NaNs allowed (uneven windows across events); ignored per-offset.
    ci : shaded band half-width in standard errors of the cross-event mean
        (default 1 SE). HANDOFF Step 1's |t|<1.5 gate check is a separate
        regression, not this plot -- this is "when does the move happen".
    """
    if event_returns.shape[1] == 0:
        raise ValueError("event_study: event_returns has no event columns")

    x = event_returns.index.values
    mean = event_returns.mean(axis=1, skipna=True)
    n = event_returns.count(axis=1).clip(lower=1)
    se = event_returns.std(axis=1, ddof=1, skipna=True) / np.sqrt(n)

    fig, ax = plt.subplots(figsize=(8, 5))
    for col in event_returns.columns:
        ax.plot(x, event_returns[col].values, color=INK_MUTED, alpha=0.18, linewidth=0.8)
    ax.fill_between(x, (mean - ci * se).values, (mean + ci * se).values,
                     color=CATEGORICAL[0], alpha=0.18, linewidth=0)
    ax.plot(x, mean.values, color=CATEGORICAL[0], linewidth=2.0,
            label=f"mean (n={event_returns.shape[1]})")
    ax.axvline(0, color=BASELINE, linewidth=1.0, linestyle="--")
    ax.axhline(0, color=BASELINE, linewidth=0.8)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Return")
    ax.legend(loc="best", frameon=False, labelcolor=INK_SECONDARY, fontsize=9)
    _style_axes(ax)
    fig.tight_layout()
    return _save(fig, path)


def capacity(df: pd.DataFrame, path, title: str = "Capacity curve",
             notional_col: str = "notional", sharpe_col: str = "sharpe") -> Path:
    """Net Sharpe vs notional-per-trade (metrics.capacity_curve's output).

    df : DataFrame with at least [notional_col, sharpe_col]; any other
        columns summarize() adds (ann_return, max_drawdown, ...) are ignored.
    """
    missing = [c for c in (notional_col, sharpe_col) if c not in df.columns]
    if missing:
        raise ValueError(f"capacity: df is missing column(s) {missing}; has {list(df.columns)}")

    d = df.sort_values(notional_col)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(d[notional_col], d[sharpe_col], color=CATEGORICAL[0], linewidth=1.8,
            marker="o", markersize=5)
    ax.axhline(0, color=BASELINE, linewidth=0.8, linestyle="--")
    ax.set_xscale("log")
    ax.set_xlabel("Notional per trade ($, log scale)")
    ax.set_ylabel("Net Sharpe (annualized)")
    ax.set_title(title)
    _style_axes(ax)
    fig.tight_layout()
    return _save(fig, path)


def corr_heatmap(df: pd.DataFrame, path, title: str = "Correlation") -> Path:
    """Correlation heatmap.

    Pass either a wide return frame (columns=series, rows=dates -- the
    correlation is computed here) or an already-square correlation matrix
    (detected when df's columns equal its index); either way the cells shown
    are the pairwise Pearson correlations, annotated, on a fixed [-1, 1]
    blue<->gray<->red diverging scale (never a rainbow, never a hue at the
    zero midpoint).
    """
    is_corr_matrix = list(df.columns) == list(df.index)
    corr = df if is_corr_matrix else df.corr()

    cmap = LinearSegmentedColormap.from_list("diverging", [DIVERGING_NEG, DIVERGING_MID, DIVERGING_POS])
    n = len(corr.columns)
    fig, ax = plt.subplots(figsize=(0.7 * n + 2.5, 0.7 * n + 2))
    im = ax.imshow(corr.values, cmap=cmap, vmin=-1, vmax=1)
    ax.set_xticks(range(n)); ax.set_xticklabels(corr.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(corr.index))); ax.set_yticklabels(corr.index)
    for i in range(corr.shape[0]):
        for j in range(corr.shape[1]):
            v = corr.values[i, j]
            txt_color = INK if abs(v) < 0.6 else "#ffffff"
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", color=txt_color, fontsize=8)
    ax.set_title(title, color=INK)
    ax.tick_params(colors=INK_SECONDARY, labelsize=9)
    for spine in ax.spines.values():
        spine.set_visible(False)
    cbar = fig.colorbar(im, ax=ax, shrink=0.8)
    cbar.ax.tick_params(colors=INK_SECONDARY, labelsize=8)
    fig.tight_layout()
    return _save(fig, path)
