"""
step4_execution.py -- Step 4 execution layer: the injectable price source (free-data mode), the D46 risk
overlays RM1 / RM2, and the book-level extras (turnover, D51 half-Kelly) for the combined book.

Why this file exists
--------------------
* FREE-DATA EXECUTION MODE (docs/DECISIONS.md D45).  The headline numbers must be reproducible without a
  paid licence, so the engine must be able to run on a price source other than the Databento minute bars.
  `make_price_source("free", frame=...)` returns a src.lib.prices.PriceStore built on FREE daily prices
  (src/lib/free_prices.py): every order fills at the OPEN of the first session that starts at/after the moment
  the information is public (PriceStore.entry_price's daily-open fallback: never an open that has already
  passed, never before the information time).  `make_price_source("databento")` is the execution-realism
  check (minute bars, needs the licensed files).  Both go through the same engine (`run_trades`), so the two
  modes differ only in the price source.  A D48 forced exit uses the daily OPEN of the exit session in both modes.

* D46 RISK OVERLAYS (pre-registered before any real P&L; both are variants and count as trials):
    RM1  drawdown circuit breaker.  While the combined book's net equity is more than 15% below its running peak
         (past data only), NEW positions are sized at 50%.  The monitored book is the equal average of the
         sleeves' daily net returns as actually run (the overlay's own scaling included), equity = cumprod(1 + r)
         through the close BEFORE the entry session, peak >= 1.  Open positions are never resized.  Thresholds
         10% / 20% are the pre-registered sensitivity.  The 10% vol target (D29) and D51 half-Kelly are applied
         AFTER the overlay to the resulting book (step4_metrics.sizing_comparison).
    RM2  earnings blackout.  No ENTRY from 2 trading days before to 1 trading day after a scheduled earnings
         release of any name the trade holds (basket or hedge); the date counts only once it was publicly scheduled
         (announced_date at 17:00 ET <= the trade's information time).  Needs an earnings calendar with columns
         ticker, earnings_date, announced_date (data/earnings_calendar.csv); the project has none yet, so RM2
         raises FileNotFoundError until it is built.  Positions already open are not touched.

* TURNOVER (src/lib/metrics.turnover): 2 x sum |w| x (1 + hedge ratio) x base notional per year / base notional.

Nothing here runs by itself on import; main() is the next stage's entry point (RULES: do not run Steps 2-4
until the retrain stage).
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd

from src.config import DATA, DEV_END, TABLES
from src.lib import calendar as calendar_lib
from src.lib import engine as engine_mod
from src.lib import metrics as metrics_mod

EARNINGS_CSV = DATA / "earnings_calendar.csv"
BASE_NOTIONAL = 1_000_000.0

RM1_DRAWDOWN = 0.15          # D46: breaker when the book is > 15% below its running peak
RM1_DRAWDOWN_GRID = (0.10, 0.15, 0.20)   # D46 sensitivity
RM1_SCALE = 0.5              # new positions at 50% while the breaker is on
RM2_DAYS_BEFORE = 2          # no entry from 2 trading days before ...
RM2_DAYS_AFTER = 1           # ... to 1 trading day after a scheduled earnings release


# =================================================================================================
# 1. Price source (the injectable hook for the free-data mode)
# =================================================================================================
def make_price_source(mode: str = "free", frame: Optional[pd.DataFrame] = None, last_date=None,
                      tickers=None, cache_dir=None, refresh: bool = False):
    """The PriceStore the engine runs on.

    mode "free"      FREE daily prices (Yahoo via src/lib/free_prices.py).  Pass `frame` (a free_prices cache frame)
                     or `tickers` (downloaded / read from the cache).  `last_date` cuts the data off (in-sample
                     runs cut at config.DEV_END so no later price can reach a dev number).
    mode "databento" the standard files (data/ohlcv_daily.csv + Databento minute parquet): execution realism."""
    from src.lib import free_prices
    from src.lib.prices import PriceStore
    if mode == "databento":
        return PriceStore()
    if mode != "free":
        raise ValueError(f"mode must be 'free' or 'databento', got {mode!r}")
    if frame is None:
        if not tickers:
            raise ValueError("free mode needs frame= or tickers=")
        frame = free_prices.fetch_prices(tickers, cache_dir=cache_dir or free_prices.CACHE_DIR, refresh=refresh,
                                         need_through=last_date or DEV_END)
    return free_prices.make_price_store(frame, last_date=last_date)


# =================================================================================================
# 2. RM2 -- earnings blackout
# =================================================================================================
def load_earnings(path: Optional[Path] = None) -> pd.DataFrame:
    """data/earnings_calendar.csv -> DataFrame(ticker, earnings_date, announced_date) with parsed dates."""
    path = Path(path or EARNINGS_CSV)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found: RM2 (D46 earnings blackout) needs a calendar with columns ticker, earnings_date, "
            f"announced_date (the day the date was publicly scheduled). Build it from the companies' own press "
            f"releases / 8-K filings before running RM2.")
    e = pd.read_csv(path)
    for c in ("earnings_date", "announced_date"):
        e[c] = pd.to_datetime(e[c])
    return e


def rm2_blocked(entry_day, info_ts, symbols, earnings: pd.DataFrame,
                days_before: int = RM2_DAYS_BEFORE, days_after: int = RM2_DAYS_AFTER) -> Optional[dict]:
    """None if the entry is allowed; else {ticker, earnings_date} of the first blocking release.
    Blocked when `entry_day` lies in [E - days_before, E + days_after] (trading days) for a release E of any of
    `symbols` that was already scheduled at `info_ts` (announced_date 17:00 ET <= info_ts)."""
    entry_day = pd.Timestamp(entry_day).normalize()
    info = pd.Timestamp(info_ts)
    info = info.tz_localize("America/New_York") if info.tzinfo is None else info.tz_convert("America/New_York")
    mine = earnings[earnings["ticker"].isin(list(symbols))]
    for _, r in mine.iterrows():
        announced = pd.Timestamp(f"{pd.Timestamp(r['announced_date']).date()} 17:00", tz="America/New_York")
        if announced > info:
            continue                                    # not yet scheduled when the trade was decided
        e = pd.Timestamp(r["earnings_date"]).normalize()
        lo = calendar_lib.shift_trading_days(calendar_lib.next_trading_day(e, include_self=True), -days_before)
        hi = calendar_lib.shift_trading_days(calendar_lib.next_trading_day(e, include_self=True), days_after)
        if lo <= entry_day <= hi:
            return {"ticker": r["ticker"], "earnings_date": e}
    return None


# =================================================================================================
# 3. RM1 -- drawdown circuit breaker (sequential, past-only)
# =================================================================================================
def _entry_day(trade) -> pd.Timestamp:
    """The session the trade enters (calendar arithmetic from info_ts, as the engine's rule)."""
    from src.step2_sleeves import trade_window
    return trade_window(trade)[0]


def _legs_for(legs, sleeve_key):
    return legs[sleeve_key] if isinstance(legs, dict) else legs


def _book_drawdown(daily_pnl_sum: pd.Series, n_sleeves: int, before_day) -> float:
    """Drawdown of the equal-average book's equity through the close BEFORE `before_day` (0 if no history)."""
    if daily_pnl_sum is None or len(daily_pnl_sum) == 0:
        return 0.0
    r = daily_pnl_sum[daily_pnl_sum.index < pd.Timestamp(before_day)] / float(n_sleeves)
    if len(r) == 0:
        return 0.0
    eq = (1.0 + r).cumprod()
    peak = eq.cummax().clip(lower=1.0)
    return float((eq / peak - 1.0).iloc[-1])


def run_book_with_overlays(trades_by_sleeve: dict, legs, price_source, cost_model, *,
                           rm1: bool = False, rm1_drawdown: float = RM1_DRAWDOWN, rm1_scale: float = RM1_SCALE,
                           rm2: bool = False, earnings: Optional[pd.DataFrame] = None,
                           base_notional: float = BASE_NOTIONAL, sample: str = "dev",
                           run_trades_fn: Callable = engine_mod.run_trades) -> dict:
    """Run every sleeve's trades through the engine with the D46 overlays.

    trades_by_sleeve {key: [Trade]}; legs = one LegSpec for all sleeves or {key: LegSpec}.
    Trades are processed in ENTRY order.  For each trade: RM2 may veto it; RM1 reads the book's drawdown from the
    P&L of the trades entered before it (through the close before its entry session) and sets its size multiplier
    (rm1_scale while the book is more than rm1_drawdown under its peak, else 1).  Each trade is priced alone by
    the real engine at its final weight (exact costs), so the result equals one engine run on the resized trades.

    Returns {"results": {key: BacktestResult}, "combined_daily": Series (equal average of the sleeves' net
    returns, zero-filled), "decisions": DataFrame (one row per trade: entry day, drawdown, multiplier, veto)}."""
    keys = list(trades_by_sleeve)
    queue = []
    for key in keys:
        for t in trades_by_sleeve[key]:
            queue.append((_entry_day(t), pd.Timestamp(t.info_ts), key, t))
    queue.sort(key=lambda q: (q[0], q[1], q[2]))

    earnings_df = None
    if rm2:
        earnings_df = earnings if earnings is not None else load_earnings()

    per_trade_pnl: list = []                       # daily net P&L (fraction of base notional) of processed trades
    pnl_sum = pd.Series(dtype=float)
    final_trades = {k: [] for k in keys}
    rows = []
    for entry_day, info_ts, key, trade in queue:
        legs_k = _legs_for(legs, key)
        row = {"sleeve": key, "signal_month": trade.signal_month, "entry_day": entry_day, "weight": trade.weight,
               "book_drawdown": np.nan, "rm1_multiplier": 1.0, "rm2_veto": "", "kept": True}
        if rm2:
            hit = rm2_blocked(entry_day, info_ts, list(legs_k.long_basket) + list(legs_k.hedge), earnings_df)
            if hit is not None:
                row.update(rm2_veto=f"{hit['ticker']}@{hit['earnings_date'].date()}", kept=False)
                rows.append(row)
                continue
        mult = 1.0
        if rm1:
            dd = _book_drawdown(pnl_sum, len(keys), entry_day)
            row["book_drawdown"] = dd
            if dd < -float(rm1_drawdown):
                mult = float(rm1_scale)
        row["rm1_multiplier"] = mult
        sized = replace(trade, weight=trade.weight * mult, meta={**trade.meta, "rm1_multiplier": mult})
        one = run_trades_fn([sized], legs_k, price_source, cost_model, base_notional=base_notional, sample=sample)
        if len(one.daily):
            day_ret = one.daily["net_ret"].astype(float)
            pnl_sum = pnl_sum.add(day_ret, fill_value=0.0).sort_index()
        final_trades[key].append(sized)
        rows.append(row)

    results = {}
    for key in keys:
        results[key] = run_trades_fn(final_trades[key], _legs_for(legs, key), price_source, cost_model,
                                     base_notional=base_notional, sample=sample)
    book = combined_book_returns({k: r.daily["net_ret"] for k, r in results.items() if len(r.daily)}, n_sleeves=len(keys))
    return {"results": results, "combined_daily": book, "decisions": pd.DataFrame(rows)}


def combined_book_returns(daily_net_by_sleeve: dict, n_sleeves: Optional[int] = None) -> pd.Series:
    """Equal average of the sleeves' daily net returns, a flat sleeve counting as 0 (step4_metrics.combined_portfolio)."""
    if not daily_net_by_sleeve:
        return pd.Series(dtype=float)
    aligned = pd.DataFrame(daily_net_by_sleeve).sort_index().fillna(0.0)
    n = n_sleeves or aligned.shape[1]
    return aligned.sum(axis=1) / float(n)


# =================================================================================================
# 4. Book summary (net metrics + turnover + D51 half-Kelly) for one run
# =================================================================================================
def summarize_book(results: dict, combined_daily: pd.Series, target: float = 0.10,
                   base_notional: float = BASE_NOTIONAL, legs=None, price_source=None, cost_model=None) -> pd.DataFrame:
    """One row per sleeve and for the combined book: net Sharpe, ann return, max drawdown, trades, turnover; the
    combined row also has the vol-target and half-Kelly Sharpes.  Turnover of the combined book = the sum of the
    sleeves' traded notional / (n_sleeves x base notional) (each sleeve carries 1/n of the capital).
    Those two Sharpes are as registered: the costs of the scaling are not charged.  With the run's legs, price_source
    and cost_model they are repeated with those costs as *_scaling_costs_charged (metrics.scaling_costs)."""
    from src.step4_metrics import sizing_comparison
    rows = []
    for key, res in results.items():
        daily = res.daily["net_ret"] if len(res.daily) else pd.Series(dtype=float)
        st = metrics_mod.summarize(daily)
        tv = metrics_mod.turnover(res.trades, base_notional)
        rows.append({"book": key, "n_trades": tv["n_trades"], "sharpe": st["sharpe"], "ann_return": st["ann_return"],
                     "max_drawdown": st["max_drawdown"], "turnover": tv["turnover"]})
    all_trades = pd.concat([r.trades for r in results.values() if len(r.trades)], ignore_index=True) \
        if any(len(r.trades) for r in results.values()) else pd.DataFrame()
    st = metrics_mod.summarize(combined_daily)
    tv = metrics_mod.turnover(all_trades, base_notional)
    rows.append({"book": "combined", "n_trades": tv["n_trades"], "sharpe": st["sharpe"], "ann_return": st["ann_return"],
                 "max_drawdown": st["max_drawdown"],
                 "turnover": tv["turnover"] / max(len(results), 1) if np.isfinite(tv["turnover"]) else np.nan})
    out = pd.DataFrame(rows)
    legs_by_book = None
    if price_source is not None and tv["n_trades"]:
        tables = [metrics_mod.trade_legs(r.trades, _legs_for(legs, k), price_source, base_notional) for k, r in results.items()]
        legs_by_book = {"combined": (pd.concat(tables, ignore_index=True), base_notional * len(results))}
    sz = sizing_comparison({"combined": combined_daily}, None, target=target, legs_by_book=legs_by_book, costs=cost_model)
    for rule in ("vol_target", "half_kelly"):
        r = sz[sz["sizing"] == rule]
        out.loc[out["book"] == "combined", f"sharpe_{rule}"] = float(r["sharpe"].iloc[0]) if len(r) else np.nan
        if legs_by_book:
            out.loc[out["book"] == "combined", f"sharpe_{rule}_scaling_costs_charged"] = float(r["sharpe_scaling_costs_charged"].iloc[0])
    out.loc[out["book"] == "combined", "implied_kelly_fraction"] = float(sz["implied_kelly_fraction"].iloc[0]) if len(sz) else np.nan
    return out


# =================================================================================================
# 5. CLI (next stage -- not run during the engine-fix stage)
# =================================================================================================
def main(argv=None) -> None:
    from src.config import CORE, HEDGE_PRIMARY
    from src.lib.costs import CostModel, load_half_spreads
    from src import step2_sleeves
    from src.lib.sleeves import load_model_data

    ap = argparse.ArgumentParser(description="Step 4 execution: price source + D46 overlays on the primary sleeves.")
    ap.add_argument("--price-source", choices=("free", "databento"), default="databento")
    ap.add_argument("--rm1", action="store_true", help="D46 RM1 drawdown circuit breaker")
    ap.add_argument("--rm1-drawdown", type=float, default=RM1_DRAWDOWN)
    ap.add_argument("--rm2", action="store_true", help="D46 RM2 earnings blackout (needs data/earnings_calendar.csv)")
    ap.add_argument("--out", default=str(TABLES / "step4_execution"))
    args = ap.parse_args(argv)

    md = load_model_data()
    cfgs = {c["name"]: c for c in step2_sleeves.CONFIGS if c["primary"]}
    trades = {k: step2_sleeves.build_trades(c, md) for k, c in cfgs.items()}
    legs = {k: step2_sleeves.build_legs(c) for k, c in cfgs.items()}
    tickers = sorted(set(CORE) | set(HEDGE_PRIMARY))
    store = make_price_source(args.price_source, tickers=tickers, last_date=DEV_END)
    costs = CostModel(half_spread_bps=load_half_spreads())
    run = run_book_with_overlays(trades, legs, store, costs, rm1=args.rm1, rm1_drawdown=args.rm1_drawdown, rm2=args.rm2)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{args.price_source}{'_rm1' if args.rm1 else ''}{'_rm2' if args.rm2 else ''}"
    summarize_book(run["results"], run["combined_daily"], legs=legs, price_source=store, cost_model=costs
                   ).to_csv(out / f"book_summary_{tag}.csv", index=False)
    run["decisions"].to_csv(out / f"overlay_decisions_{tag}.csv", index=False)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
