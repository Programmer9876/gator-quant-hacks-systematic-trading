"""
step4_metrics.py -- HANDOFF Step 4: per-sleeve metrics, capacity curve, and the sleeve
combination. See HANDOFF.md "Step 4", notes/ANALYSIS_PLAN.md "Step 4", notes/ENGINE_SPEC.md.

Owned files: this script, tests/test_step4_metrics.py, src/step4_blend_framework.py (separate
file, see its own docstring).

Design (why the pure functions never import engine/prices/costs/sleeves):
    src/lib/{engine,prices,costs,metrics,calendar,signals,runlog}.py are STILL BEING FIXED by a
    parallel workflow (see HANDOFF/engine-spec notes at the top of this project) -- we must import
    them by their spec names but never edit them, and we must NOT run a real backtest yet (its
    numbers would be provisional). So every function that does the actual Step-4 MATH below
    (`sleeve_metrics_row`, `sleeve_metrics_table`, `capacity_table_for_sleeve`,
    `combined_portfolio`, `build_results_summary`) takes already-computed data -- a
    `BacktestResult`-SHAPED object (duck-typed: just needs `.trades` / `.daily` DataFrames with
    the columns notes/ENGINE_SPEC.md documents) or plain Series/DataFrames -- as an argument. They
    only ever call `src.lib.metrics` (summarize/capacity_curve/vol_target/newey_west_t), a small,
    self-contained, already spec-complete module (see notes/ENGINE_SPEC.md "Integration notes":
    the core/data-layer/viz_bt smoke tests already passed together as of the spec writeup). This
    makes every pure function here fully testable today with a FAKE engine/prices (synthetic
    BacktestResult-shaped fixtures in tests/test_step4_metrics.py), independent of whether
    engine.py/prices.py themselves currently import cleanly.

    `main()` is the only place that imports src.lib.engine/prices/costs/sleeves (defensively, see
    `_LIVE_IMPORT_ERROR` below) and is the only thing a later "run on real data" stage needs to
    call: `python -m src.step4_metrics`.

Outputs (written by main(), once the real engine passes):
    results/tables/results_summary.csv   -- every sleeve/variant (primary spec highlighted) +
                                             everything already logged to results/runs.csv
    results/tables/capacity_curve_<key>.csv, results/plots/capacity_curve_<key>.png
    results/tables/combined_daily_returns.csv   -- consumed by src/step4_blend_framework.py
    results/tables/mgm_bid_comparison.csv       -- with vs without the MGM People Inc. bid period
    results/plots/combined_equity_drawdown.png
    results/checkpoint_step4.md
    results/runs.csv  -- one logged row per primary-spec sleeve and MGM-bid variant (src.lib.runlog)

Fix log (round 2, review tests/test_step4_review.py):
    - main() now also logs the with/without-MGM-bid rows to results/runs.csv via runlog.log_run
      (HANDOFF rule 2: log every variant tried), not just results/tables/mgm_bid_comparison.csv.
      Each row is primary=False (it's a robustness check on the primary spec, not the spec itself).
    - results_summary.csv now includes the with/without-MGM-bid rows on the FIRST run too.
      build_results_summary() was only ever handed `sleeve_table`, so the summary's own
      ("source"=="step4_metrics") rows never had an "mgm_bid" variant until a later run carried
      them in from runs.csv (REVIEW R2 DEFECT, test_r2_results_summary_lists_mgm_bid_variants_on_
      first_run). Fix: pass `pd.concat([sleeve_table, mgm_table])` instead of `sleeve_table` alone
      -- mgm_table's rows are already primary=False (sleeve_metrics_row's default), so no flag
      juggling is needed, and both tables share identical columns (both built via
      sleeve_metrics_row), so the concat is a plain stack.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.config import CORE, DEV_END, HEDGE_PRIMARY, PLOTS, RESULTS, TABLES

# metrics.py is small, self-contained, and already spec-complete (see module docstring) -- used
# directly, not behind the defensive try/except below.
from src.lib import metrics as metrics_mod

# Everything below touches real trade simulation and is mid-fix elsewhere; import defensively
# (same pattern src/lib/sleeves.py already uses for the same reason) so this module -- and every
# pure function in it -- stays importable/testable regardless of their current state. Only main()
# requires these to actually be present.
try:
    from src.lib import engine as engine_mod
    from src.lib import prices as prices_mod
    from src.lib import costs as costs_mod
    from src.lib import sleeves as sleeves_mod
    from src.lib import runlog as runlog_mod
    _LIVE_IMPORT_ERROR = None
except Exception as _exc:  # pragma: no cover -- exercised only while those modules are mid-fix
    engine_mod = prices_mod = costs_mod = sleeves_mod = runlog_mod = None
    _LIVE_IMPORT_ERROR = _exc


# HANDOFF primary spec: Sleeve A, Sleeve B "live" timing assumption (the ADS-B-matches-TFMSC
# assumption HANDOFF's Sleeve B note calls out), Sleeve C with a 20-trading-day hold. Keys match
# src.lib.sleeves._PLANNED_SPECS so results line up with results/tables/trades_planned_<key>.csv.
# Every other key sleeves.py builds (B_cons, B_lrshare, C5) is a robustness variant, primary=False.
PRIMARY_SLEEVE_KEYS = ("A", "B_live", "C20")
ALL_SLEEVE_KEYS = ("A", "B_live", "B_cons", "B_lrshare", "C20", "C5")

NOTIONALS = (1e5, 2.5e5, 5e5, 1e6, 2e6, 5e6, 1e7, 2e7)


# =================================================================================================
# Per-sleeve metrics (HANDOFF: "annualized Sharpe, max drawdown, Calmar, hit rate, n trades, mean
# trade gross/net, trade t-stat and Newey-West t")
# =================================================================================================
def _turnover_of(trades) -> dict:
    """metrics.turnover on a trade table; NaN (not an error) when the table lacks the columns (duck-typed fakes)."""
    need = {"d0", "d1", "weight", "hedge_ratio", "skipped_reason"}
    if trades is None or len(trades) == 0 or not need <= set(trades.columns):
        return {"turnover": np.nan, "one_sided": np.nan, "n_trades": 0, "years": np.nan}
    return metrics_mod.turnover(trades)


def sleeve_metrics_row(result, sleeve: str, variant: str = "", primary: bool = False,
                        sample: str = "dev", nw_lags: int = 5) -> dict:
    """One results-table row from a BacktestResult-SHAPED `result` (duck-typed: `.trades` with at
    least sleeve/gross_ret/net_ret/skipped_reason, `.daily` with at least net_ret -- see
    notes/ENGINE_SPEC.md's TRADE_COLUMNS/DAILY_COLUMNS). All stats are on NET returns except
    `mean_trade_gross`, kept for the HANDOFF "mean trade gross/net" pairing.
    """
    trades = result.trades
    daily = result.daily
    if len(trades):
        ok = trades["skipped_reason"] == ""
        net_trade = trades.loc[ok, "net_ret"]
        gross_trade = trades.loc[ok, "gross_ret"]
    else:
        net_trade = pd.Series(dtype=float)
        gross_trade = pd.Series(dtype=float)
    daily_net = daily["net_ret"] if len(daily) else pd.Series(dtype=float)

    stats = metrics_mod.summarize(daily_net, net_trade)
    mean_trade_gross = float(gross_trade.mean()) if len(gross_trade.dropna()) else np.nan
    nw_t = metrics_mod.newey_west_t(net_trade, lags=nw_lags)
    t_stat = stats.get("trade_t_stat", np.nan)

    return {
        "sleeve": sleeve, "variant": variant, "primary": bool(primary), "sample": sample,
        "n_trades": stats.get("n_trades", 0),
        "sharpe": stats["sharpe"], "max_drawdown": stats["max_drawdown"], "calmar": stats["calmar"],
        "hit_rate": stats.get("hit_rate", np.nan),
        "mean_trade_gross": mean_trade_gross, "mean_trade_net": stats.get("mean_trade", np.nan),
        # below about 50 trades read trade_p_value, not the Newey-West t (metrics.trade_p_value)
        "trade_t_stat": t_stat, "trade_p_value": metrics_mod.trade_p_value(t_stat, stats.get("n_trades", 0)), "trade_t_stat_nw": nw_t,
        "ann_return": stats["ann_return"], "ann_vol": stats["ann_vol"],
        "exposure_share": stats.get("exposure_share", np.nan),
        # turnover = 2 x sum |w| x (1 + hedge ratio) x base notional per year / base notional (metrics.turnover)
        "turnover": _turnover_of(trades)["turnover"],
    }


def sleeve_metrics_table(results: dict, primary_keys=PRIMARY_SLEEVE_KEYS, sample: str = "dev") -> pd.DataFrame:
    """{key: BacktestResult-shaped} -> one row per key via `sleeve_metrics_row`, primary flag set
    for keys in `primary_keys`. `key` doubles as both the sleeve letter and the variant label
    (e.g. "B_live"); callers who want A/B/C grouped separately from their variant name can split
    on the first "_" themselves -- kept as one column here to match results/runs.csv's own
    (sleeve, variant) pair as closely as possible without guessing a split rule that doesn't hold
    for "A" (no underscore) and "B_lrshare" (two components) alike.
    """
    rows = [sleeve_metrics_row(result, key, variant=key, primary=(key in primary_keys), sample=sample)
            for key, result in results.items()]
    return pd.DataFrame(rows)


# =================================================================================================
# With / without the MGM People Inc. bid period (HANDOFF rule 5)
# =================================================================================================
def mgm_bid_comparison_table(results_with: dict, results_without: dict, sample: str = "dev") -> pd.DataFrame:
    """Two {key: BacktestResult}-shaped dicts -- one run WITH every trade (the normal primary-spec
    run), one with MGM-bid-overlapping trades excluded (sleeves.py already tags each Trade's
    `meta["flags"]["mgm_bid_overlap"]`; the live wiring in `main()` filters on that before calling
    `engine.run_trades` a second time) -- stacked into one table tagged by `variant`.
    """
    rows = [sleeve_metrics_row(r, key, variant="with_mgm_bid", sample=sample) for key, r in results_with.items()]
    rows += [sleeve_metrics_row(r, key, variant="without_mgm_bid", sample=sample) for key, r in results_without.items()]
    return pd.DataFrame(rows)


# =================================================================================================
# Capacity curve (HANDOFF: "net Sharpe vs base notional [...] re-running the engine with costs")
# =================================================================================================
def find_liquidity_limit(tables_dir=TABLES) -> dict | None:
    """Look for results/tables/liquidity_deployable*.csv (D14's liquidity study, never required). Returns
    {"path", "limit_usd", "by_plan"} for the first file with a column whose name suggests a limit in dollars
    (a flag, a share or a percentage is not one), else None.

    A table with one row per stock: `limit_usd` is the tightest stock. The study's own table has one row per way to
    trade (column `rule`: auction, patient, immediate_10bps, ...). Those are alternatives, not limits that all have to
    hold: `by_plan` keeps one limit for each, and `limit_usd` is the largest, the most that can be traded at all. (The
    minimum was used until December 2026: it was the $0 of the most demanding plan.)
    """
    candidates = sorted(Path(tables_dir).glob("liquidity_deployable*.csv"))
    for path in candidates:
        try:
            df = pd.read_csv(path)
        except Exception:
            continue
        limit_cols = [c for c in df.columns
                      if any(tag in c.lower() for tag in ("deployable", "max_notional", "capacity_limit"))
                      and not any(word in c.lower() for word in ("share", "pct", "percent", "frac", "ratio"))
                      and pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])]
        limits = df[limit_cols[0]].dropna() if limit_cols else pd.Series(dtype=float)
        if len(limits):
            by_plan = {str(df.at[i, "rule"]): float(v) for i, v in limits.items()} if "rule" in df.columns else {}
            return {"path": str(path), "limit_usd": max(by_plan.values()) if by_plan else float(limits.min()), "by_plan": by_plan}
    return None


def capacity_table_for_sleeve(run_fn, notionals=NOTIONALS, liquidity_limit: dict | None = None) -> pd.DataFrame:
    """`src.lib.metrics.capacity_curve(run_fn, notionals)` plus an optional
    `within_liquidity_limit` column marking rows at/under the liquidity study's deployable limit
    (see `find_liquidity_limit`), and `within_<plan>_limit` for each way to trade -- HANDOFF: "mark where the
    liquidity study's deployable limits bind if results/tables/liquidity_deployable*.csv exists".
    """
    table = metrics_mod.capacity_curve(run_fn, notionals=notionals)
    if liquidity_limit is not None:
        table["within_liquidity_limit"] = table["notional"] <= liquidity_limit["limit_usd"]
        table["liquidity_limit_usd"] = liquidity_limit["limit_usd"]
        table["liquidity_limit_source"] = liquidity_limit["path"]
        for plan, limit in liquidity_limit.get("by_plan", {}).items():
            table[f"within_{plan}_limit"] = table["notional"] <= limit
            table[f"{plan}_limit_usd"] = limit
    return table


# =================================================================================================
# Combined portfolio (HANDOFF: "equal-average of the sleeves' daily net returns, vol-targeted to
# 10% annual with 60-day trailing vol lagged one day [...] Sharpe, MDD, Calmar, correlation
# between sleeves")
# =================================================================================================
def combined_portfolio(daily_net_by_sleeve: dict, target: float = 0.10, lookback: int = 60) -> dict:
    """{sleeve_key: daily net-return Series} -> the combined-portfolio bundle.

    Each input series is 0-filled on days it isn't present, matching the engine's own `daily`
    table convention ("daily: ... covering every session from first trade entry to last exit
    (zeros when flat)" -- see notes/ENGINE_SPEC.md): a sleeve absent from the union index on a
    given day was simply flat that day, not missing data, so 0 is the correct fill, not NaN/drop.
    `metrics.vol_target` already lags its own realized-vol estimate by one day (no look-ahead);
    rows before 60 days of equal-average history exist come back NaN and are dropped from the
    reported stats (kept in the written daily-returns CSV as NaN so the date index isn't silently
    shortened for downstream readers).
    """
    aligned = pd.DataFrame(daily_net_by_sleeve).sort_index().fillna(0.0)
    equal_avg = aligned.mean(axis=1)
    scale = metrics_mod.vol_target(equal_avg, target=target, lookback=lookback)
    vol_targeted = equal_avg * scale
    stats = metrics_mod.summarize(vol_targeted.dropna())
    return {
        "daily_equal_avg": equal_avg,
        "daily_vol_targeted": vol_targeted,       # as registered: the costs of the scaling are not charged
        "scale": scale,
        "sharpe": stats["sharpe"], "max_drawdown": stats["max_drawdown"], "calmar": stats["calmar"],
        "ann_return": stats["ann_return"], "ann_vol": stats["ann_vol"],
        "correlation": aligned.corr(),
    }


# =================================================================================================
# D51: half-Kelly sizing next to the 10% vol target, for the combined book and each sleeve
# =================================================================================================
def sizing_comparison(daily_net_by_book: dict, trades_by_book: dict | None = None, target: float = 0.10,
                      lookback: int = 60, kelly_multiple: float = 0.5, cap: float = 4.0,
                      legs_by_book: dict | None = None, costs=None) -> pd.DataFrame:
    """One row per book ("combined" = the equal average of the sleeves, plus each sleeve) and per sizing rule:

      base        the returns as run (base_notional capital, weight-1 trades)
      vol_target  D29: scale = target / 60-day realised vol, lagged one day (metrics.vol_target)
      half_kelly  D51: scale = 0.5 x max(0, mu)/sigma^2 from the book's PAST daily net returns only (expanding),
                  base sizing during the 12-month / 10-trade warm-up, capped at `cap` (metrics.half_kelly_scale)

    Columns: sharpe, ann_return, ann_vol, max_drawdown, avg_scale, max_scale, and `implied_kelly_fraction`
    = target volatility / Sharpe of the base book (the fraction of FULL Kelly the vol target amounts to; half-Kelly
    <=> target vol = Sharpe/2) -- reported on every row of the book for comparison, from the full-sample base
    Sharpe (descriptive only, never used for sizing).  `trades_by_book` {book: trades DataFrame} supplies the
    trade exit days for the warm-up count; omitted -> completed non-zero runs stand in.

    These numbers are as registered: the costs of the scaling are not charged.  With `legs_by_book` {book: (table of
    metrics.trade_legs, capital in dollars)} and the cost model, sharpe / ann_return / max_drawdown are repeated as
    `*_scaling_costs_charged` (metrics.scaling_costs)."""
    rows = []
    for book, ret in daily_net_by_book.items():
        ret = ret.astype(float).fillna(0.0)
        closes = None
        if trades_by_book and book in trades_by_book and len(trades_by_book[book]):
            tb = trades_by_book[book]
            closes = pd.to_datetime(tb.loc[tb["skipped_reason"].fillna("") == "", "d1"]).dropna()
        base_stats = metrics_mod.summarize(ret)
        implied = metrics_mod.implied_kelly_fraction(target, base_stats["sharpe"])
        scales = {
            "base": pd.Series(1.0, index=ret.index),
            "vol_target": metrics_mod.vol_target(ret, target=target, lookback=lookback),
            "half_kelly": metrics_mod.half_kelly_scale(ret, kelly_multiple=kelly_multiple, cap=cap,
                                                       trade_close_dates=closes),
        }
        for rule, scale in scales.items():
            scaled = (ret * scale).dropna()
            st = metrics_mod.summarize(scaled)
            paid = {}
            if legs_by_book and book in legs_by_book:
                table, capital = legs_by_book[book]
                p = metrics_mod.summarize((ret * scale - metrics_mod.scaling_costs(table, scale, costs, capital)).dropna())
                paid = {f"{k}_scaling_costs_charged": p[k] for k in ("sharpe", "ann_return", "max_drawdown")}
            rows.append({"book": book, "sizing": rule, "n_days": int(len(scaled)),
                         "sharpe": st["sharpe"], "ann_return": st["ann_return"], "ann_vol": st["ann_vol"],
                         "max_drawdown": st["max_drawdown"],
                         "avg_scale": float(scale.dropna().mean()) if scale.notna().any() else np.nan,
                         "max_scale": float(scale.max()) if scale.notna().any() else np.nan,
                         "implied_kelly_fraction": implied, **paid})
    return pd.DataFrame(rows)


# =================================================================================================
# Results summary table (HANDOFF: "results table [...] with the PRIMARY spec highlighted (primary
# flag) and ALL variants from results/runs.csv")
# =================================================================================================
def build_results_summary(sleeve_rows: pd.DataFrame, runs_csv_path=None) -> pd.DataFrame:
    """This step's own per-sleeve rows (from `sleeve_metrics_table`) concatenated with every row
    ever logged to results/runs.csv (every earlier step's primary spec + every variant it tried),
    tagged by `source` so a reader can tell which rows this script computed directly vs. which
    were carried over from the append-only experiment log. `runs.csv` rows keep their own
    `primary` flag exactly as logged (never recomputed here).
    """
    runs_csv_path = Path(runs_csv_path) if runs_csv_path is not None else (RESULTS / "runs.csv")
    if runs_csv_path.exists():
        runs = pd.read_csv(runs_csv_path)
        runs["source"] = "runs.csv"
    else:
        runs = pd.DataFrame()
    sleeve_rows = sleeve_rows.copy()
    sleeve_rows["source"] = "step4_metrics"
    return pd.concat([sleeve_rows, runs], ignore_index=True, sort=False)


# =================================================================================================
# Checkpoint markdown
# =================================================================================================
def _as_table_block(df: pd.DataFrame) -> str:
    """Plain fixed-width rendering in a fenced code block -- `DataFrame.to_markdown()` needs the
    optional `tabulate` package, which isn't in this project's dependency list (python 3.13,
    pandas, numpy, scipy, statsmodels, matplotlib, plotly, backtrader, pandas_market_calendars),
    and RULES says not to install anything new."""
    with pd.option_context("display.float_format", lambda x: f"{x:.4f}"):
        return "```\n" + df.to_string(index=False) + "\n```"


def render_checkpoint(sleeve_table: pd.DataFrame, mgm_table: pd.DataFrame, combined: dict,
                       capacity_tables: dict, sizing: pd.DataFrame | None = None) -> str:
    """results/checkpoint_step4.md body. Plain markdown, no plotting here (main() saves the PNGs
    separately and just links to them)."""
    lines = ["# Step 4 checkpoint -- metrics, capacity, combination", ""]
    lines.append("## Per-sleeve metrics (net; `primary=True` is the HANDOFF pre-registered spec)")
    lines.append("`trade_p_value` belongs to the plain `trade_t_stat`; below about 50 trades read it and not `trade_t_stat_nw`.")
    lines.append(_as_table_block(sleeve_table))
    lines.append("")
    lines.append("## With vs without the MGM People Inc. bid period")
    lines.append(_as_table_block(mgm_table))
    lines.append("")
    lines.append("## Combined portfolio (equal-average of sleeves, 10% volatility target, leverage up to 5x)")
    lines.append(f"- As registered, scaling costs not charged: Sharpe: {combined['sharpe']:.3f}  Max DD: {combined['max_drawdown']:.3f}  "
                 f"Calmar: {combined['calmar']:.3f}  Ann. return: {combined['ann_return']:.3f}  "
                 f"Ann. vol: {combined['ann_vol']:.3f}")
    paid = combined.get("scaling_costs_charged")
    if paid is not None:
        lines.append(f"- Scaling costs charged: Sharpe: {paid['sharpe']:.3f}  Max DD: {paid['max_drawdown']:.3f}  "
                     f"Calmar: {paid['calmar']:.3f}  Ann. return: {paid['ann_return']:.3f}  Ann. vol: {paid['ann_vol']:.3f}")
    lines.append("- Flat days count as returns of 0 in the volatility, so after a long flat spell (2022-01-03, after the COVID "
                 "pause) the book restarts at the full 5x.")
    lines.append("")
    lines.append("Sleeve correlation matrix:")
    lines.append(_as_table_block(combined["correlation"].round(3).reset_index(names="sleeve")))
    lines.append("")
    if sizing is not None and len(sizing):
        lines.append("## Sizing: base vs 10% vol target (D29) vs half-Kelly (D51, past-only, 4x cap)")
        lines.append("`implied_kelly_fraction` = target vol / Sharpe = the fraction of full Kelly the vol target is.")
        lines.append(_as_table_block(sizing))
        lines.append("")
    lines.append("## Capacity curves")
    for key, table in capacity_tables.items():
        lines.append(f"### {key}")
        lines.append(_as_table_block(table))
        lines.append("")
    lines.append("See results/plots/capacity_curve_*.png and combined_equity_drawdown.png.")
    return "\n".join(lines) + "\n"


# =================================================================================================
# Live wiring -- only this needs the real engine/prices/costs/sleeves
# =================================================================================================
def _default_universe_filter(sym: str, date) -> bool:
    """Per notes/ENGINE_SPEC.md's "Integration notes" callout ("no shared universe_filter helper
    exists yet ... build it from CZR_LAST_DAY and LVS_NO_VEGAS_FROM directly"): drop CZR after its
    takeover date, drop LVS always (HANDOFF rule 5)."""
    from src.config import CZR_LAST_DAY, LVS_NO_VEGAS_FROM
    if sym == "LVS":
        return False
    if sym == "CZR" and pd.Timestamp(date) > pd.Timestamp(CZR_LAST_DAY):
        return False
    return True


def _engine_inputs():
    legs = engine_mod.LegSpec(long_basket=list(CORE), hedge=list(HEDGE_PRIMARY), hedge_mode="dollar",
                               universe_filter=_default_universe_filter)
    return legs, prices_mod.PriceStore(), costs_mod.CostModel(half_spread_bps=costs_mod.load_half_spreads())


def _run_sleeve(trades, base_notional=1_000_000.0, sample="dev"):
    legs, prices, costs = _engine_inputs()
    return engine_mod.run_trades(trades, legs, prices, costs, base_notional=base_notional, sample=sample)


def main() -> None:
    if engine_mod is None:
        raise SystemExit(
            f"src.lib.engine/prices/costs/sleeves not importable yet ({_LIVE_IMPORT_ERROR!r}). "
            "step4_metrics.py's live run needs the real engine -- re-run once it passes "
            "(the pure functions are already covered by tests/test_step4_metrics.py with a fake "
            "engine, independent of this)."
        )

    md = sleeves_mod.load_model_data()
    trades_by_key, _skip_log = sleeves_mod.build_all_sleeves(md)

    results = {key: _run_sleeve(trades_by_key[key]) for key in ALL_SLEEVE_KEYS if key in trades_by_key}
    sleeve_table = sleeve_metrics_table(results, primary_keys=PRIMARY_SLEEVE_KEYS)

    results_without = {}
    for key in PRIMARY_SLEEVE_KEYS:
        kept = [t for t in trades_by_key[key] if not t.meta.get("flags", {}).get("mgm_bid_overlap")]
        results_without[key] = _run_sleeve(kept)
    results_with = {key: results[key] for key in PRIMARY_SLEEVE_KEYS}
    mgm_table = mgm_bid_comparison_table(results_with, results_without)

    daily_net_by_sleeve = {key: results[key].daily["net_ret"] for key in PRIMARY_SLEEVE_KEYS if len(results[key].daily)}
    combined = combined_portfolio(daily_net_by_sleeve)

    books = {"combined": combined["daily_equal_avg"], **daily_net_by_sleeve}
    trades_books = {key: results[key].trades for key in PRIMARY_SLEEVE_KEYS if key in results}
    legs, prices, costs = _engine_inputs()
    legs_books = None
    if daily_net_by_sleeve and hasattr(prices, "sigma_adv"):          # (the tests' stand-in stores have no prices)
        tables = {key: metrics_mod.trade_legs(results[key].trades, legs, prices) for key in daily_net_by_sleeve}
        capital = 1_000_000.0 * len(tables)
        legs_books = {"combined": (pd.concat(tables.values(), ignore_index=True), capital),
                      **{key: (table, 1_000_000.0) for key, table in tables.items()}}
        paid = combined["daily_vol_targeted"] - metrics_mod.scaling_costs(legs_books["combined"][0], combined["scale"], costs, capital)
        combined["daily_vol_targeted_scaling_costs_charged"] = paid
        combined["scaling_costs_charged"] = metrics_mod.summarize(paid.dropna())
    sizing = sizing_comparison(books, trades_books, legs_by_book=legs_books, costs=costs)

    liquidity_limit = find_liquidity_limit()
    capacity_tables = {}
    for key in PRIMARY_SLEEVE_KEYS:
        run_fn = lambda notional, key=key: _run_sleeve(trades_by_key[key], base_notional=notional)
        capacity_tables[key] = capacity_table_for_sleeve(run_fn, liquidity_limit=liquidity_limit)

    TABLES.mkdir(parents=True, exist_ok=True)
    PLOTS.mkdir(parents=True, exist_ok=True)
    # Fixed in review round 2: the summary's own rows must include the with/without-MGM-bid
    # variants too (HANDOFF: "ALL variants [...] with/without MGM bid period"), not just the
    # per-sleeve rows -- otherwise they only showed up a run later, carried in from runs.csv.
    own_rows = pd.concat([sleeve_table, mgm_table], ignore_index=True, sort=False)
    build_results_summary(own_rows).to_csv(TABLES / "results_summary.csv", index=False)
    mgm_table.to_csv(TABLES / "mgm_bid_comparison.csv", index=False)
    series = ("daily_equal_avg", "daily_vol_targeted", "daily_vol_targeted_scaling_costs_charged")
    pd.DataFrame({k: combined[k] for k in series if k in combined}).to_csv(
        TABLES / "combined_daily_returns.csv", index_label="date")
    combined["correlation"].to_csv(TABLES / "sleeve_correlation.csv")
    sizing.to_csv(TABLES / "sizing_comparison.csv", index=False)
    for key, table in capacity_tables.items():
        table.to_csv(TABLES / f"capacity_curve_{key}.csv", index=False)

    try:
        from src.lib import plots as plots_mod
        for key, table in capacity_tables.items():
            plots_mod.capacity(table, PLOTS / f"capacity_curve_{key}.png")
        plots_mod.equity_and_drawdown(
            {"combined": combined["daily_vol_targeted"].dropna()},
            "Combined book, 10% volatility target, leverage up to 5x (as registered, scaling costs not charged)",
            PLOTS / "combined_equity_drawdown.png")
    except Exception as exc:  # pragma: no cover -- plotting is best-effort, never blocks the run
        print(f"NOTE: plotting failed/skipped: {exc!r}")

    (RESULTS / "checkpoint_step4.md").write_text(
        render_checkpoint(sleeve_table, mgm_table, combined, capacity_tables, sizing), encoding="utf-8")

    for _, row in sleeve_table.iterrows():
        runlog_mod.log_run(step="step4", sleeve=row["sleeve"][0], variant=row["variant"],
                            params={}, sample="dev", metrics=row.to_dict(),
                            notes="step4_metrics primary-spec logging", primary=bool(row["primary"]))

    # HANDOFF rule 2 ("log every variant tried"): the MGM-People-Inc.-bid with/without comparison
    # rows go to mgm_bid_comparison.csv above, but must also land in results/runs.csv like any
    # other variant -- always primary=False, since these are robustness checks on the primary
    # sleeves, not the pre-registered spec itself.
    for _, row in mgm_table.iterrows():
        runlog_mod.log_run(step="step4", sleeve=row["sleeve"][0], variant=row["variant"],
                            params={}, sample="dev", metrics=row.to_dict(),
                            notes="step4_metrics MGM People Inc. bid-period variant logging",
                            primary=False)

    print(f"Wrote {TABLES / 'results_summary.csv'}, capacity curves, combined returns, "
          f"and {RESULTS / 'checkpoint_step4.md'}.")


if __name__ == "__main__":
    main()
