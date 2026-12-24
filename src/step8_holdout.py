"""
step8_holdout.py -- the 12-cell sizing/entry grid (D53, D54, D55, D56) and the one-time holdout run (D44, D52).

PLAIN-ENGLISH SUMMARY
---------------------
The three primary sleeves (A, B_live, C20) and the combined book are run in 12 "cells":
    base per side   {$1,000,000, $250,000}                                     (D56)
    sizing          plain | D53 | D54+D53                                      (see below)
    entry           next-session open (current)  |  close (D55)
Nothing about the SIGNALS changes. Only the dollar size of each leg, and the moment of entry, change.

    plain     today's rule: each side is |weight| x base, split 50/50 across its two stocks.
    D53       each STOCK may be at most 10% of ITS OWN trailing 30-session average daily dollar volume
              (sessions strictly before entry). What a capped stock cannot take goes to the other stock on the same
              side (up to its own cap). A side shrinks only when BOTH its stocks are capped; the other side then
              shrinks too, so the trade stays dollar-neutral. The cap holds per sleeve and BEFORE the combined book's
              volatility-target factor (up to 5x): the levered book can hold more than 10% of a stock's daily volume.
    D54+D53   the trade size is first multiplied by  clip(median of the spread's 60-session volatility over the
              prior 252 sessions / its current 60-session volatility, 0.5, 2.0);  inside each side the two stocks are
              weighted by 1/(60-session volatility) instead of 50/50;  then the D53 cap above is applied.
    open      fill at the open of the first session that starts at/after the information time (the current rule).
    close     fill at the CLOSE of the first session whose close is at/after the information time (free daily close).
              Exits stay at the close (or the D48 forced exit at an open) exactly as now.

Costs are recomputed at the ACTUAL size with the project's cost model (src/lib/costs.py: fee + measured half-spread
+ 0.7 x sigma x sqrt(N/ADV) impact + borrow). Returns are always on the BASE capital (daily = P&L / base per side).
The combined book's volatility target multiplies the finished net returns (as registered: the costs of that scaling are
not charged). The *_scaling_costs_charged columns were added after the holdout run: they also charge the larger orders
and the daily re-sizing (src/lib/metrics.py scaling_costs).

STAGES (run one per python process; memory guard):
    python -m src.step8_holdout --stage insample      2016-2024 grid -> results/holdout/grid_insample.csv + equality check
    python -m src.step8_holdout --stage rehearsal     the holdout code path on IN-SAMPLE trades (crash test; writes results/tmp only)
    python -m src.step8_holdout --stage freeze        results/frozen_spec.json (grid, model selections, sha256 of all code)
    RUN_HOLDOUT=1 python -m src.step8_holdout --stage holdout     ONE time only (D44): grid + PNGs + order-book view
After the freeze the holdout stage refuses to run if any src/*.py or src/lib/*.py file or any frozen data file (the cached
prices included) changed, or if it was started before (results/holdout/holdout_started.json). Once it has been started, no
new freeze can be written.

This file does NOT change the engine, the sleeves or the cost model; it re-uses their helpers (src/lib/engine.py,
src/lib/prices.py, src/step2_sleeves.py, src/lib/free_prices.py).
"""
import src  # noqa: F401  (installs the memory guard - project rule)

import argparse
import hashlib
import json
import os
import warnings
from collections import defaultdict
from contextlib import contextmanager
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from src.config import DATA, DEV_END, HOLDOUT_START, RESULTS, ROOT, TABLES, allow_holdout
from src.lib import calendar as cal
from src.lib import engine as eng
from src.lib import metrics as met
from src.lib import sleeves as sleeves_lib

# ------------------------------------------------------------------------------------------------ the grid
PRIMARY = ("A", "B_live", "C20")
BASES = (1_000_000.0, 250_000.0)                  # D56
SIZINGS = ("plain", "D53", "D54+D53")             # D53 / D54
ENTRIES = ("open", "close")                       # D55
PRIMARY_CELL = (1_000_000.0, "plain", "open")     # pre-registered primary spec
REALISTIC_CELL = (250_000.0, "D54+D53", "close")  # owner's "most realistic" cell; also the "best-capacity" cell for the PNGs

CAP_SHARE = 0.10        # D53: at most 10% of a stock's own average daily dollar volume
ADV_DAYS = 30           # D53: trailing 30 sessions, strictly before entry
VOL_DAYS = 60           # D54: 60-session volatility
MEDIAN_DAYS = 252       # D54: prior 252 sessions for the median
MIN_MEDIAN_OBS = 60     # D54: fewer than this many past volatility values -> multiplier 1.0 (early 2016 trades only)
MULT_MIN, MULT_MAX = 0.5, 2.0
VOL_TARGET, VOL_LOOKBACK = 0.10, 60               # combined book: 10% vol target, 60-day lag (D29)
HOLDOUT_END = "2026-09-30"                        # last day of the holdout window (D44 / D52)

OUT_DIR = RESULTS / "holdout"
GRID_INSAMPLE = OUT_DIR / "grid_insample.csv"
GRID_HOLDOUT = OUT_DIR / "grid_holdout.csv"
HOLDOUT_STARTED = OUT_DIR / "holdout_started.json"       # written just before the holdout grid runs: from then on its numbers may have been seen
INSAMPLE_DAILY = OUT_DIR / "insample_daily_net.csv"      # dev daily returns per cell and sleeve (warm-up for the holdout vol target)
EQUALITY_CSV = OUT_DIR / "grid_insample_check.csv"
ORDERBOOK_CSV = OUT_DIR / "orderbook_costs.csv"
FROZEN_SPEC = RESULTS / "frozen_spec.json"
STEP_GRID, STEP_HOLDOUT = "step8_grid", "step8_holdout"


def cell_name(base, sizing, entry) -> str:
    return f"${base / 1000:.0f}k|{sizing}|{entry}"


def all_cells():
    return [(b, s, e) for b in BASES for s in SIZINGS for e in ENTRIES]


# ================================================================================================ sizing rules (pure)
def split_with_caps(total, weights, caps):
    """Split `total` dollars over names in proportion to `weights`, but no name may take more than its cap.
    A capped name's excess goes to the others (again in proportion to their weights, up to their own caps).
    Returns (amounts, placed). `placed` is smaller than `total` only when EVERY name is capped."""
    w = np.asarray(weights, dtype=float)
    c = np.asarray(caps, dtype=float)
    amt = np.zeros(len(w))
    free = np.ones(len(w), dtype=bool)
    left = float(total)
    while free.any():
        share = left * w * free / (w * free).sum()
        over = free & (share > c + 1e-9)
        if not over.any():
            amt[free] = share[free]
            return amt, float(amt.sum())
        amt[over] = c[over]                       # these names are full
        free &= ~over
        left = float(total) - amt.sum()
    return amt, float(amt.sum())                  # everything is capped


def side_weights(syms, vol60, inverse_vol):
    """50/50, or proportional to 1/(60-session volatility) (D54). Falls back to 50/50 if a volatility is missing."""
    if inverse_vol:
        v = np.array([vol60.get(s, np.nan) for s in syms], dtype=float)
        if np.all(np.isfinite(v)) and np.all(v > 0):
            return (1.0 / v) / (1.0 / v).sum()
    return np.full(len(syms), 1.0 / len(syms))


def plan_amounts(side_total, long_syms, short_syms, sizing, vol60=None, adv30=None):
    """Dollar amount per stock (all positive) for one trade.
    side_total = what each side should hold before caps (|weight| x base x multiplier).
    Returns ({sym: dollars}, long_total, short_total). Both totals are always equal (dollar-neutral)."""
    vol60, adv30 = vol60 or {}, adv30 or {}
    inverse_vol = sizing == "D54+D53"
    capped = sizing in ("D53", "D54+D53")
    plan = {}
    for side, syms in (("long", long_syms), ("short", short_syms)):
        w = side_weights(syms, vol60, inverse_vol)
        if capped:
            caps = [CAP_SHARE * adv30[s] if np.isfinite(adv30.get(s, np.nan)) and adv30[s] > 0 else np.inf for s in syms]
        else:
            caps = [np.inf] * len(syms)
        plan[side] = (w, caps)
    if not capped:
        # plain: exactly the engine's rule (equal split, nothing capped)
        amounts = {s: side_total / len(long_syms) for s in long_syms}
        amounts.update({s: side_total / len(short_syms) for s in short_syms})
        return amounts, float(side_total), float(side_total)
    totals = {}
    for side, syms in (("long", long_syms), ("short", short_syms)):
        totals[side] = split_with_caps(side_total, plan[side][0], plan[side][1])[1]
    final = min(totals.values())                  # a side shrinks only if capped; the other follows to stay neutral
    amounts = {}
    for side, syms in (("long", long_syms), ("short", short_syms)):
        amt, _ = split_with_caps(final, plan[side][0], plan[side][1])
        amounts.update({s: float(a) for s, a in zip(syms, amt)})
    return amounts, float(final), float(final)


# ================================================================================================ volatility multiplier (past only)
def spread_returns(prices, long_syms, short_syms) -> pd.Series:
    """Daily return of the long-short spread: equal-weight long names minus equal-weight short names."""
    a = pd.concat([prices.daily_returns(s) for s in long_syms], axis=1, sort=True).mean(axis=1)
    b = pd.concat([prices.daily_returns(s) for s in short_syms], axis=1, sort=True).mean(axis=1)
    return a - b


def rolling_spread_vol(spread: pd.Series) -> pd.Series:
    """60-session volatility of the spread, one value per session (uses that session and the 59 before it)."""
    return spread.rolling(VOL_DAYS, min_periods=VOL_DAYS).std(ddof=1)


def vol_multiplier(vol60: pd.Series, d0) -> float:
    """D54 trade multiplier at entry session d0, from sessions STRICTLY BEFORE d0 only:
    clip(median of the last 252 values of the 60-session vol / the latest 60-session vol, 0.5, 2.0)."""
    past = vol60[vol60.index < pd.Timestamp(d0).normalize()].dropna()
    if len(past) < MIN_MEDIAN_OBS:
        return 1.0
    current = float(past.iloc[-1])
    typical = float(past.iloc[-MEDIAN_DAYS:].median())
    if not (np.isfinite(current) and current > 0 and np.isfinite(typical)):
        return 1.0
    return float(np.clip(typical / current, MULT_MIN, MULT_MAX))


# ================================================================================================ entry timing
def close_entry_session(info_ts) -> pd.Timestamp:
    """D55: the first session whose CLOSE is at or after the information time (never before it)."""
    ts = pd.Timestamp(info_ts)
    ts = ts.tz_localize("America/New_York") if ts.tzinfo is None else ts.tz_convert("America/New_York")
    day = ts.tz_localize(None).normalize()
    if cal.is_trading_day(day) and ts <= cal.session_open_close(day)[1]:
        return day
    return cal.next_trading_day(day, include_self=False)


# ================================================================================================ one cell run
TRADE_EXTRA = ["base_total", "multiplier", "side_total", "planned_side_total", "capped"]


def run_cell(trades, legs, prices, costs, base, sizing, entry, sample, vol_cache=None):
    """Run a trade list in one cell. Mirrors engine.run_trades (same fills, marks and cost formulas), but the leg sizes
    come from plan_amounts() and entry can be the close. Returns (BacktestResult, legs_table).
    sample 'dev'     : only trades whose whole window (every fill and the exit) is <= DEV_END; others are dropped (as the engine).
    sample 'holdout' : only trades NOT fully inside dev and ending <= HOLDOUT_END; needs RUN_HOLDOUT=1."""
    if sample not in ("dev", "holdout"):
        raise ValueError("sample must be 'dev' or 'holdout'")
    if sample == "holdout" and not allow_holdout():
        raise PermissionError("the holdout is locked: set RUN_HOLDOUT=1 (src.config.allow_holdout)")
    if sizing not in SIZINGS or entry not in ENTRIES:
        raise ValueError(f"unknown sizing/entry: {sizing!r}/{entry!r}")
    vol_cache = {} if vol_cache is None else vol_cache
    dev_end, hold_end = pd.Timestamp(DEV_END), pd.Timestamp(HOLDOUT_END)
    rows, leg_rows = [], []
    daily_acc = defaultdict(lambda: [0.0, 0.0, 0.0])        # date -> gross pnl, cost pnl, exposure

    for t_idx, trade in enumerate(trades):
        row = {"sleeve": trade.sleeve, "signal_month": trade.signal_month, "info_ts": trade.info_ts,
               "entry_ts": pd.NaT, "d0": pd.NaT, "d1": pd.NaT, "weight": trade.weight, "gross_ret": np.nan,
               "cost_ret": np.nan, "net_ret": np.nan, "basket_ret": np.nan, "hedge_ret": np.nan, "hedge_ratio": np.nan,
               "fill_source": "", "skipped_reason": "", "exit_at": "", "base_total": np.nan, "multiplier": np.nan,
               "side_total": np.nan, "planned_side_total": np.nan, "capped": False}
        if trade.weight == 0 or not np.isfinite(trade.weight):
            row["skipped_reason"] = "zero_weight"
            rows.append(row)
            continue
        if sample == "dev" and eng._earliest_fill_session(trade.info_ts) > dev_end:
            continue                                       # can never be a development trade (engine item 6)
        info_day = eng._to_naive_date(trade.info_ts)
        basket = eng._active_symbols(legs.long_basket, legs.universe_filter, info_day)
        hedge = eng._active_symbols(legs.hedge, legs.universe_filter, info_day)
        if not basket:
            row["skipped_reason"] = "no_active_basket"
            rows.append(row)
            continue

        # ---- fills: next-session open (engine rule) or the first close at/after the information time (D55)
        fills, late, missing = {}, [], None
        if entry == "open":
            fills, late, missing = eng._entry_fills(prices, basket + hedge, trade.info_ts, dev_end if sample == "dev" else None)
            if basket[0] in late:
                continue                                   # entry after DEV_END: no trace in a development result
            d0 = eng._to_naive_date(fills[basket[0]][1]) if missing is None else None
        else:
            d0 = close_entry_session(trade.info_ts)
            close_ts = cal.session_open_close(d0)[1]
            try:
                for sym in basket + hedge:
                    fills[sym] = (prices.close(sym, d0), close_ts, "daily_close")
            except eng.MissingPriceData as exc:
                missing = exc
        if missing is not None:
            row["skipped_reason"] = "missing_price_data"
            rows.append(row)
            continue
        anchor_ts, anchor_src = fills[basket[0]][1], fills[basket[0]][2]
        row.update(entry_ts=anchor_ts, d0=d0, fill_source=anchor_src)
        d1 = eng._resolve_exit_date(d0, trade.exit_rule)
        row["d1"] = d1

        # ---- which sample does this trade belong to?
        last_fill = max(eng._to_naive_date(f[1]) for f in fills.values())
        fully_dev = d0 <= dev_end and d1 <= dev_end and last_fill <= dev_end and not late
        if sample == "dev":
            if d0 > dev_end:
                continue
            if not fully_dev:
                row["skipped_reason"] = "straddles_holdout"
                rows.append(row)
                continue
        else:
            if fully_dev:
                continue                                   # belongs to the in-sample run
            if d1 > hold_end:
                row["skipped_reason"] = "beyond_holdout_end"
                rows.append(row)
                continue
        if any((eng._to_naive_date(f[1]), f[2]) != (d0, anchor_src) for f in fills.values()):
            row["skipped_reason"] = "leg_fill_mismatch"
            rows.append(row)
            continue
        if d1 <= d0:
            row["skipped_reason"] = "exit_before_entry"
            rows.append(row)
            continue
        session_days = cal.trading_days(d0, d1)

        # ---- sizes (all inputs from sessions strictly before d0)
        sign = 1.0 if trade.weight > 0 else -1.0
        long_syms, short_syms = (basket, hedge) if sign > 0 else (hedge, basket)
        vol60 = {s: prices.sigma_adv(s, d0, lookback=VOL_DAYS)[0] for s in basket + hedge}
        adv30 = {s: prices.sigma_adv(s, d0, lookback=ADV_DAYS)[1] for s in basket + hedge}
        mult = 1.0
        if sizing == "D54+D53":
            key = (id(prices), tuple(sorted(long_syms)), tuple(sorted(short_syms)))
            if key not in vol_cache:
                vol_cache[key] = rolling_spread_vol(spread_returns(prices, long_syms, short_syms))
            mult = vol_multiplier(vol_cache[key], d0)
        planned = abs(trade.weight) * base * mult
        amounts, long_total, short_total = plan_amounts(planned, long_syms, short_syms, sizing, vol60, adv30)
        leg_notional = {s: (amounts[s] if s in long_syms else -amounts[s]) for s in basket + hedge}

        # ---- daily mark-to-market, leg by leg (engine helpers; no daily rebalancing)
        exit_at = "open" if trade.exit_rule[0] == "open_on" else "close"
        leg_pnl, bad = eng._mark_legs(prices, fills, leg_notional, session_days, exit_at == "open")
        if bad is not None:
            stop = eng._early_exit_date(prices, list(leg_notional), d0, d1)
            if stop is not None:                           # one leg stops trading: close every leg at its last bar (engine rule)
                session_days = session_days[session_days <= stop]
                d1, exit_at = session_days[-1], "last_bar"
                leg_pnl, bad = eng._mark_legs(prices, fills, leg_notional, session_days, False)
        if bad is not None:
            row["skipped_reason"] = eng._missing_data_reason(prices, bad, d0, d1)
            rows.append(row)
            continue
        if exit_at == "last_bar":                          # no output file shows it, and a price file cut short looks the same
            warnings.warn(f"run_cell: {trade.sleeve} {trade.signal_month} is closed on {d1.date()} instead of {row['d1'].date()}, because one of "
                          "its stocks has no prices after that day. Right if it stopped trading, wrong if its price file is cut short.")
        row["d1"], row["exit_at"] = d1, exit_at

        # ---- P&L and costs at the actual size (cost model: fee + half-spread + impact; borrow on shorts)
        basket_pnl = hedge_pnl = total_cost = 0.0
        for sym in basket + hedge:
            pnl_by_day = leg_pnl[sym]
            if sym in basket:
                basket_pnl += sum(pnl_by_day.values())
            else:
                hedge_pnl += sum(pnl_by_day.values())
            for d, pnl in pnl_by_day.items():
                daily_acc[d][0] += pnl
            sigma_daily, adv_dollars = prices.sigma_adv(sym, d0)
            notional = abs(leg_notional[sym])
            side_frac = costs.side_cost(sym, notional, sigma_daily, adv_dollars)
            cost = 2.0 * side_frac * notional                  # entry + exit
            daily_acc[d0][1] -= side_frac * notional
            daily_acc[d1][1] -= side_frac * notional
            if leg_notional[sym] < 0:
                borrow = costs.borrow_cost(notional, (d1 - d0).days)
                cost += borrow
                daily_acc[d1][1] -= borrow
            total_cost += cost
            leg_rows.append({"trade": t_idx, "sleeve": trade.sleeve, "signal_month": trade.signal_month, "symbol": sym,
                             "side": "long" if leg_notional[sym] > 0 else "short", "notional": notional,
                             "d0": d0, "d1": d1, "exit_at_open": exit_at == "open", "model_side_frac": side_frac,
                             "is_hedge": sym in hedge, "sigma_daily": sigma_daily, "adv_dollars": adv_dollars})
        for d in session_days:
            daily_acc[d][2] += long_total / base
        base_total = abs(trade.weight) * base
        row.update(gross_ret=(basket_pnl + hedge_pnl) / base_total, cost_ret=-total_cost / base_total,
                   basket_ret=basket_pnl / base_total, hedge_ret=hedge_pnl / base_total,
                   hedge_ratio=(short_total / long_total) if long_total > 0 else 0.0, base_total=base_total,
                   multiplier=mult, side_total=long_total, planned_side_total=planned,
                   capped=bool(long_total < planned - 1e-6))
        row["net_ret"] = row["gross_ret"] + row["cost_ret"]
        rows.append(row)

    trades_df = pd.DataFrame(rows, columns=eng.TRADE_COLUMNS + TRADE_EXTRA)
    legs_df = pd.DataFrame(leg_rows, columns=["trade", "sleeve", "signal_month", "symbol", "side", "notional", "d0", "d1",
                                              "exit_at_open", "model_side_frac", "is_hedge", "sigma_daily", "adv_dollars"])
    done = trades_df[(trades_df["skipped_reason"] == "") & trades_df["d0"].notna()]
    if len(done) == 0:
        return eng.BacktestResult(trades=trades_df, daily=pd.DataFrame(columns=eng.DAILY_COLUMNS)), legs_df
    sessions = cal.trading_days(done["d0"].min(), done["d1"].max())
    daily = pd.DataFrame(0.0, index=sessions, columns=["gross_pnl", "cost_pnl", "exposure"])
    for d, (g, c, x) in daily_acc.items():
        if d in daily.index:
            daily.loc[d] = [g, c, x]
    daily["net_pnl"] = daily["gross_pnl"] + daily["cost_pnl"]
    daily["gross_ret"] = daily["gross_pnl"] / base
    daily["net_ret"] = daily["net_pnl"] / base
    return eng.BacktestResult(trades=trades_df, daily=daily[eng.DAILY_COLUMNS]), legs_df


# ================================================================================================ combined book
def combine_book(daily_by_sleeve: dict, warm: dict | None = None) -> dict:
    """Equal average of the sleeves' daily net returns (0 on flat days), then the 10% vol target with the 60-day lag.
    warm = the in-sample daily series of the same sleeves: used ONLY as past history for the vol-target window (the
    holdout book would of course know its own past)."""
    mine = pd.DataFrame(daily_by_sleeve).sort_index().fillna(0.0)
    eq = mine.mean(axis=1)
    if warm is None:
        scale = met.vol_target(eq, target=VOL_TARGET, lookback=VOL_LOOKBACK)
    else:
        past = pd.DataFrame(warm).sort_index().fillna(0.0).mean(axis=1)
        both = past.add(eq, fill_value=0.0)
        both = both.reindex(cal.trading_days(both.index.min(), both.index.max()), fill_value=0.0)   # flat sessions count
        scale = met.vol_target(both, target=VOL_TARGET, lookback=VOL_LOOKBACK).reindex(eq.index)
    return {"eq": eq, "scale": scale, "vt": eq * scale}


def turnover_of(legs_df, trades_df, base, scale=None, years=None) -> float:
    """Annual two-sided turnover = 2 x traded notional per year / base (same definition as metrics.turnover, but on the
    ACTUAL leg sizes). scale = optional leverage series looked up at each trade's entry day (last value on/before it).
    Entries and exits only: the daily re-sizing of open positions is not counted."""
    done = trades_df[(trades_df["skipped_reason"] == "") & trades_df["d0"].notna()]
    if len(done) == 0 or len(legs_df) == 0:
        return float("nan")
    if years is None:
        years = (pd.to_datetime(done["d1"]).max() - pd.to_datetime(done["d0"]).min()).days / 365.25
    mult = np.ones(len(legs_df))
    if scale is not None:
        s_ = scale.sort_index()
        pos = s_.index.searchsorted(pd.to_datetime(legs_df["d0"]).to_numpy(), side="right") - 1
        vals = s_.to_numpy(dtype=float)
        mult = np.where(pos >= 0, vals[np.clip(pos, 0, None)], 1.0)
        mult = np.where(np.isfinite(mult), mult, 1.0)
    traded = 2.0 * float((legs_df["notional"].to_numpy() * mult).sum())
    return traded / years / base if years > 0 else float("nan")


def size_columns(legs_df, trades_df) -> dict:
    """Average dollars per stock, the realised hedge mix (BYD vs RRR) and sizing diagnostics."""
    out = {}
    out["avg_usd_per_stock"] = float(legs_df["notional"].mean()) if len(legs_df) else np.nan
    for sym in ("MGM", "WYNN", "RRR", "BYD"):
        sub = legs_df[legs_df["symbol"] == sym]
        out[f"avg_usd_{sym}"] = float(sub["notional"].mean()) if len(sub) else np.nan
    h = legs_df[legs_df["symbol"].isin(["BYD", "RRR"])]
    out["byd_share_hedge_side"] = float(h.loc[h["symbol"] == "BYD", "notional"].sum() / h["notional"].sum()) if h["notional"].sum() > 0 else np.nan
    s = h[h["side"] == "short"]                       # trades where the hedge names are the SHORT side
    out["byd_share_short_side"] = float(s.loc[s["symbol"] == "BYD", "notional"].sum() / s["notional"].sum()) if s["notional"].sum() > 0 else np.nan
    done = trades_df[trades_df["skipped_reason"] == ""]
    out["share_trades_capped"] = float(done["capped"].astype(bool).mean()) if len(done) else np.nan
    out["avg_multiplier"] = float(done["multiplier"].mean()) if len(done) else np.nan
    out["avg_side_usd"] = float(done["side_total"].mean()) if len(done) else np.nan
    return out


def skipped_text(trades_df) -> str:
    s = trades_df.loc[trades_df["skipped_reason"] != "", "skipped_reason"].value_counts()
    return ";".join(f"{k}:{v}" for k, v in sorted(s.items()))


def approx_sharpe_se(sharpe, n_days) -> float:
    """Rough standard error of an annualised Sharpe of daily returns: sqrt((1 + SR^2 / (2 x 252)) / years) (SR^2 / 2 is for
    the DAILY Sharpe). A guide to how little a short sample says."""
    years = n_days / 252.0
    return float(np.sqrt((1.0 + 0.5 * sharpe ** 2 / 252.0) / years)) if years > 0 and np.isfinite(sharpe) else np.nan


def span_columns(daily_index) -> dict:
    if len(daily_index) == 0:
        return {"span_start": "", "span_end": "", "n_days": 0}
    return {"span_start": str(pd.Timestamp(daily_index.min()).date()), "span_end": str(pd.Timestamp(daily_index.max()).date()), "n_days": int(len(daily_index))}


def sleeve_row(res, legs_df, sleeve, base, sizing, entry, sample) -> dict:
    """One output row for one sleeve in one cell (metrics from the project's own sleeve_metrics_row)."""
    from src import step4_metrics as s4m
    m = s4m.sleeve_metrics_row(res, sleeve=sleeve, variant=cell_name(base, sizing, entry), primary=False, sample=sample)
    row = {"sample": sample, "sleeve": sleeve, "base_usd": base, "sizing": sizing, "entry": entry,
           "n_trades": m["n_trades"], "n_skipped": int((res.trades["skipped_reason"] != "").sum()), "skipped": skipped_text(res.trades),
           "sharpe": m["sharpe"], "sharpe_equal_avg": np.nan, "max_drawdown": m["max_drawdown"], "calmar": m["calmar"],
           "ann_return": m["ann_return"], "ann_vol": m["ann_vol"],
           "turnover": turnover_of(legs_df, res.trades, base), "hit_rate": m["hit_rate"],
           "mean_trade_gross": m["mean_trade_gross"], "mean_trade_net": m["mean_trade_net"],
           "trade_t_stat": m["trade_t_stat"]}
    row.update(span_columns(res.daily.index))
    row["sharpe_se_approx"] = approx_sharpe_se(m["sharpe"], row["n_days"])
    row["gross_pnl_usd"] = float(res.daily["gross_pnl"].sum()) if len(res.daily) else np.nan
    row["cost_usd"] = float(res.daily["cost_pnl"].sum()) if len(res.daily) else np.nan
    row["net_pnl_usd"] = float(res.daily["net_pnl"].sum()) if len(res.daily) else np.nan
    row.update(size_columns(legs_df, res.trades))
    return row


def combined_row(results, legs, book, base, sizing, entry, sample) -> dict:
    """Row for the combined book. Sharpe etc. are for the 10%-vol-targeted book as registered (scaling costs not charged);
    sharpe_equal_avg is without the target; *_scaling_costs_charged = the vol-targeted book with those costs charged."""
    trades_all = pd.concat([results[k].trades for k in PRIMARY], ignore_index=True)
    legs_all = pd.concat([legs[k] for k in PRIMARY], ignore_index=True)
    done = trades_all[trades_all["skipped_reason"] == ""]
    vt = book["vt"].dropna()
    st = met.summarize(vt, done["net_ret"])
    eq_st = met.summarize(book["eq"])
    gross = done["gross_ret"]
    # turnover: mean over sleeves, each under the vol-target leverage of its entry day (step4_final's turnover_without_resizing)
    years_all = (pd.to_datetime(done["d1"]).max() - pd.to_datetime(done["d0"]).min()).days / 365.25 if len(done) else np.nan
    tv = [turnover_of(legs[k], results[k].trades, base, scale=book["scale"], years=years_all) for k in PRIMARY]
    row = {"sample": sample, "sleeve": "combined", "base_usd": base, "sizing": sizing, "entry": entry,
           "n_trades": int(len(done)), "n_skipped": int((trades_all["skipped_reason"] != "").sum()), "skipped": skipped_text(trades_all),
           "sharpe": st["sharpe"], "sharpe_equal_avg": eq_st["sharpe"], "max_drawdown": st["max_drawdown"], "calmar": st["calmar"],
           "ann_return": st["ann_return"], "ann_vol": st["ann_vol"], "turnover": float(np.nansum(tv) / len(PRIMARY)) if np.isfinite(tv).any() else np.nan,
           "hit_rate": st.get("hit_rate", np.nan), "mean_trade_gross": float(gross.mean()) if len(gross) else np.nan,
           "mean_trade_net": st.get("mean_trade", np.nan), "trade_t_stat": st.get("trade_t_stat", np.nan)}
    row.update(span_columns(vt.index))
    row["sharpe_se_approx"] = approx_sharpe_se(st["sharpe"], row["n_days"])
    row.update(size_columns(legs_all, trades_all))
    paid = met.summarize(book["vt_paid"].dropna())
    row.update({f"{k}_scaling_costs_charged": paid[k] for k in ("sharpe", "ann_return", "max_drawdown")})
    return row


def run_grid(trades_by_sleeve, legs_by_sleeve, prices, costs, sample, warm=None, cells=None, log=print):
    """All cells x (3 sleeves + combined). warm = {cell_name: {sleeve: dev daily Series}} for the holdout vol target.
    Returns rows, daily {cell: {...}}, results {(cell, sleeve): BacktestResult}, legs {(cell, sleeve): legs_df}."""
    rows, daily, results, legs_out = [], {}, {}, {}
    vol_cache = {}
    for base, sizing, entry in (cells or all_cells()):
        name = cell_name(base, sizing, entry)
        res_c, leg_c, day_c = {}, {}, {}
        for k in PRIMARY:
            res_c[k], leg_c[k] = run_cell(trades_by_sleeve[k], legs_by_sleeve[k], prices, costs, base, sizing, entry, sample, vol_cache)
            day_c[k] = res_c[k].daily["net_ret"] if len(res_c[k].daily) else pd.Series(dtype=float, index=pd.DatetimeIndex([]))
            rows.append(sleeve_row(res_c[k], leg_c[k], k, base, sizing, entry, sample))
            results[(name, k)], legs_out[(name, k)] = res_c[k], leg_c[k]
        book = combine_book(day_c, warm=None if warm is None else warm[name])
        book["vt_paid"] = book["vt"] - met.scaling_costs(pd.concat(leg_c.values(), ignore_index=True), book["scale"], costs, base * len(PRIMARY))
        rows.append(combined_row(res_c, leg_c, book, base, sizing, entry, sample))
        daily[name] = {**day_c, "combined_eq": book["eq"], "combined_vt": book["vt"],
                       "combined_vt_scaling_costs_charged": book["vt_paid"], "scale": book["scale"]}
        log(f"  [{sample}] {name}: " + ", ".join(f"{r['sleeve']} n={r['n_trades']} SR={r['sharpe']:.2f}" for r in rows[-4:])
            + f" (scaling costs charged: {rows[-1]['sharpe_scaling_costs_charged']:.2f})")
    return rows, daily, results, legs_out


# ================================================================================================ trades and prices
def price_tickers() -> list:
    """The stocks whose daily prices the grid reads."""
    from src.config import CORE, HEDGE_PRIMARY, HEDGE_ROBUST
    return sorted(set(CORE) | set(HEDGE_PRIMARY) | set(HEDGE_ROBUST))


def make_store(last_date):
    """Free daily prices (Yahoo, cached) -> PriceStore with NO minute bars (fills at daily opens/closes)."""
    from src import step4_execution as s4x
    return s4x.make_price_source("free", tickers=price_tickers(), last_date=last_date)


def primary_configs():
    from src import step2_sleeves as s2
    return {c["name"]: c for c in s2.CONFIGS if c["name"] in PRIMARY}


def dev_trades(md):
    """The three primary trade lists exactly as Steps 2-4 built them (development sample)."""
    from src import step2_sleeves as s2
    cfgs = primary_configs()
    return ({k: s2.build_trades(cfgs[k], md) for k in PRIMARY}, {k: s2.build_legs(cfgs[k]) for k in PRIMARY})


@contextmanager
def extended_sample(end=HOLDOUT_END):
    """The sleeve builders stop at config.DEV_END. For the holdout we move that wall to the end of the holdout window
    (inside this process only; no file is edited), then put it back."""
    old = (sleeves_lib.DEV_END_MONTH, sleeves_lib.DEV_END_TS)
    sleeves_lib.DEV_END_MONTH = pd.Timestamp(end).strftime("%Y-%m")
    sleeves_lib.DEV_END_TS = pd.Timestamp(end)
    try:
        yield
    finally:
        sleeves_lib.DEV_END_MONTH, sleeves_lib.DEV_END_TS = old


def holdout_trades(end=HOLDOUT_END, month_limit=None):
    """Trade lists for the holdout. Builds with the extended wall, then keeps the trades that are NOT fully inside the
    development sample (D20: entry and exit both <= 2024-12-31 means dev; everything else is holdout). Returns
    (holdout lists, dev-part lists, skip logs)."""
    from src import step2_sleeves as s2
    cfgs = primary_configs()
    hold, dev, skips = {}, {}, {}
    with extended_sample(end):
        md = sleeves_lib.load_model_data()
        if month_limit is not None:
            md = md[md["month"] <= month_limit].reset_index(drop=True)
        for k in PRIMARY:
            skip_log = []
            kwargs = s2._config_build_kwargs(cfgs[k])
            built = cfgs[k]["build"](md, skip_log=skip_log, **kwargs)
            hold[k], dev[k] = split_by_window(built)
            skips[k] = skip_log
    return hold, dev, skips


def split_by_window(trades):
    """(holdout part, dev part): dev = the builder's entry and exit sessions are both <= DEV_END (D20)."""
    dev_end = pd.Timestamp(DEV_END)
    hold, dev = [], []
    for t in trades:
        inside = pd.Timestamp(t.meta["entry_session"]) <= dev_end and pd.Timestamp(t.meta["exit_session"]) <= dev_end
        (dev if inside else hold).append(t)
    return hold, dev


# ================================================================================================ order-book view (D52)
_BOOK_CACHE = {}


def _day_books(date_str, window):
    from src import step3d_holdout_liquidity as liq
    key = (date_str, window)
    if key not in _BOOK_CACHE:
        if len(_BOOK_CACHE) > 6:
            _BOOK_CACHE.pop(next(iter(_BOOK_CACHE)))
        _BOOK_CACHE[key] = {v: liq.load_levels(date_str, window, v) for v in liq.VENUES}
    return _BOOK_CACHE[key]


def book_walk(date, at_open, sym, notional, side):
    """Walk the real two-venue (XNAS + XNYS) top-10 book for a marketable order of `notional` dollars.
    at_open=True  -> the book at the end of the first minute (09:30:59), the closest sample to the open
    at_open=False -> the book at 15:59:59 (or 12:59:59 on early closes), the last sample before the closing auction
    Returns (cost_bps or nan, mid or nan, note). cost = average fill price vs mid, in bps."""
    from src import step3d_holdout_liquidity as liq
    date = pd.Timestamp(date).normalize()
    date_str = date.strftime("%Y-%m-%d")
    window = "am" if at_open else "pm"
    close_ny = cal.session_open_close(date)[1].strftime("%H:%M")
    books = _day_books(date_str, window)
    if all(b is None for b in books.values()):
        return np.nan, np.nan, "no_book"                          # no file for that day (e.g. before 2025)
    mark = liq.window_marks(date_str, window, close_ny)[0 if at_open else -1]
    empty = (np.full(10, np.nan), np.zeros(10), np.full(10, np.nan), np.zeros(10))
    parts = []
    for venue in liq.VENUES:                                      # a venue with no quotes in that name simply adds no levels
        if books[venue] is None or sym not in books[venue]:
            parts.append(empty)
            continue
        ts, bp, bs, ap, az = books[venue][sym]
        i = int(np.searchsorted(ts, mark, side="right")) - 1
        parts.append((bp[i], bs[i], ap[i], az[i]) if i >= 0 else empty)
    bpx, bsz = np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
    apx, asz = np.concatenate([p[2] for p in parts]), np.concatenate([p[3] for p in parts])
    bok, aok = (bsz > 0) & np.isfinite(bpx) & (bpx > 0), (asz > 0) & np.isfinite(apx) & (apx > 0)
    if not bok.any() or not aok.any():
        return np.nan, np.nan, "empty_book"
    best_bid, best_ask = bpx[bok].max(), apx[aok].min()
    if best_ask <= best_bid:
        return np.nan, np.nan, "crossed_book"
    mid = (best_bid + best_ask) / 2.0
    if side == "buy":
        cost = liq.walk_cost_bps(apx, asz, mid, notional, "buy")
    else:
        cost = liq.walk_cost_bps(bpx, bsz, mid, notional, "sell")
    return (np.nan, mid, "too_thin_to_fill") if cost is None else (float(cost), float(mid), "ok")


def orderbook_costs(legs_df, entry, cell, sleeve, costs, prices, fee_bps=None) -> pd.DataFrame:
    """Every leg's entry and exit of one cell, costed by walking the real 2025-26 book. Model cost (fee excluded) is
    shown next to it: spread + impact from the project's model at the same size (`model_bps`)."""
    out = []
    fee = costs.fee_bps if fee_bps is None else fee_bps
    for _, r in legs_df.iterrows():
        buy_entry = r["side"] == "long"
        model_bps = (r["model_side_frac"] * 1e4) - fee                 # spread + impact only (the fee is common to both views)
        for event, day, at_open, side in (("entry", r["d0"], entry == "open", "buy" if buy_entry else "sell"),
                                          ("exit", r["d1"], bool(r["exit_at_open"]), "sell" if buy_entry else "buy")):
            bps, mid, note = book_walk(day, at_open, r["symbol"], r["notional"], side)
            out.append({"cell": cell, "sleeve": sleeve, "signal_month": r["signal_month"], "symbol": r["symbol"],
                        "leg_side": r["side"], "event": event, "date": pd.Timestamp(day).date(),
                        "time": "09:30" if at_open else "close", "order_side": side, "notional": r["notional"], "mid": mid,
                        "book_bps": bps, "book_note": note, "model_bps": model_bps, "fee_bps": fee,
                        "book_usd": bps / 1e4 * r["notional"] if np.isfinite(bps) else np.nan,
                        "model_usd": model_bps / 1e4 * r["notional"]})
    return pd.DataFrame(out)


def orderbook_summary(ob: pd.DataFrame) -> pd.DataFrame:
    """Book vs model per cell, event and stock: dollar-weighted mean bps over the orders the displayed book could fill,
    the share it could NOT fill, and the dollar totals (filled orders only). Fee is left out of both (it is common)."""
    if len(ob) == 0:
        return pd.DataFrame()
    rows = []
    for (cell, event, sym), g in ob.groupby(["cell", "event", "symbol"]):
        ok = g[np.isfinite(g["book_bps"])]
        w = ok["notional"]
        rows.append({"cell": cell, "event": event, "symbol": sym, "n_orders": len(g), "n_unfillable": int(len(g) - len(ok)),
                     "share_unfillable": (len(g) - len(ok)) / len(g), "avg_order_usd": float(g["notional"].mean()),
                     "book_bps_wavg": float(np.average(ok["book_bps"], weights=w)) if len(ok) and w.sum() > 0 else np.nan,
                     "model_bps_wavg": float(np.average(ok["model_bps"], weights=w)) if len(ok) and w.sum() > 0 else np.nan,
                     "book_usd_total": float(ok["book_usd"].sum()), "model_usd_total_same_orders": float(ok["model_usd"].sum())})
    out = pd.DataFrame(rows)
    allrows = []
    for (cell, event), g in ob.groupby(["cell", "event"]):
        ok = g[np.isfinite(g["book_bps"])]
        w = ok["notional"]
        allrows.append({"cell": cell, "event": event, "symbol": "ALL", "n_orders": len(g), "n_unfillable": int(len(g) - len(ok)),
                        "share_unfillable": (len(g) - len(ok)) / len(g), "avg_order_usd": float(g["notional"].mean()),
                        "book_bps_wavg": float(np.average(ok["book_bps"], weights=w)) if len(ok) and w.sum() > 0 else np.nan,
                        "model_bps_wavg": float(np.average(ok["model_bps"], weights=w)) if len(ok) and w.sum() > 0 else np.nan,
                        "book_usd_total": float(ok["book_usd"].sum()), "model_usd_total_same_orders": float(ok["model_usd"].sum())})
    return pd.concat([out, pd.DataFrame(allrows)], ignore_index=True)


def side_by_side(insample: pd.DataFrame, holdout: pd.DataFrame) -> pd.DataFrame:
    """In-sample next to out-of-sample for every sleeve and cell (the columns a reader compares first)."""
    keys = ["sleeve", "base_usd", "sizing", "entry"]
    cols = ["n_trades", "sharpe", "sharpe_se_approx", "max_drawdown", "ann_return", "hit_rate", "mean_trade_gross", "mean_trade_net",
            "turnover", "avg_usd_per_stock", "byd_share_hedge_side"]
    cols += [c for c in ("sharpe_scaling_costs_charged",) if c in insample.columns and c in holdout.columns]     # not in older files
    a = insample[keys + cols].add_suffix("_insample").rename(columns={f"{k}_insample": k for k in keys})
    b = holdout[keys + cols].add_suffix("_holdout").rename(columns={f"{k}_holdout": k for k in keys})
    return a.merge(b, on=keys, how="outer")


# ================================================================================================ freeze
def sha256_file(path) -> str:
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def code_hashes() -> dict:
    """sha256 of every src/*.py and src/lib/*.py file (relative path -> hash)."""
    files = sorted((ROOT / "src").glob("*.py")) + sorted((ROOT / "src" / "lib").glob("*.py"))
    return {str(p.relative_to(ROOT)).replace("\\", "/"): sha256_file(p) for p in files}


def grid_definition() -> dict:
    return {
        "cells": [cell_name(*c) for c in all_cells()],
        "bases_usd_per_side": list(BASES), "sizings": list(SIZINGS), "entries": list(ENTRIES),
        "primary_cell": cell_name(*PRIMARY_CELL), "realistic_cell_and_best_capacity_cell": cell_name(*REALISTIC_CELL),
        "sleeves": list(PRIMARY),
        "combined": "equal average of the three sleeves, 10% vol target, leverage up to 5x, 60-day lag, 0 on flat days; "
                    "net as registered: the costs of the scaling are not charged",
        "D53": f"each stock <= {CAP_SHARE:.0%} of its own trailing {ADV_DAYS}-session average daily dollar volume (sessions before entry), "
               "per sleeve and before the combined book's vol-target factor; "
               "excess spills to the other stock on the same side up to its own cap; a side shrinks only if both stocks are capped, "
               "then the other side shrinks to stay dollar-neutral",
        "D54": f"multiplier = clip(median over the prior {MEDIAN_DAYS} sessions of the long-short spread's {VOL_DAYS}-session vol / "
               f"its current {VOL_DAYS}-session vol, {MULT_MIN}, {MULT_MAX}); inverse-{VOL_DAYS}-day-vol weights inside each side; then D53. "
               f"Spread = equal-weight long names minus equal-weight short names. Fewer than {MIN_MEDIAN_OBS} past values -> multiplier 1.",
        "D55": "close entry = fill at the close of the first session whose close is at/after the information time; exits as now",
        "costs": "src/lib/costs.py CostModel via src.step3_costs.default_cost_model(): fee 1 bp + measured half-spread (3 bp default) + 0.7 sigma60 sqrt(N/ADV60) + 0.5%/yr borrow, at the actual size",
        "returns_basis": "daily return = P&L / base per side; trade return = P&L / (|weight| x base)",
        "holdout_window": f"{HOLDOUT_START}..{HOLDOUT_END}; trades not fully inside 2016-2024 (D20), exit <= {HOLDOUT_END}; "
                          "builders run with the wall moved to the holdout end, signal z-scores use past data only",
        "holdout_vol_target": "the combined book's vol-target window is warmed up with the in-sample daily returns of the same cell",
        "orderbook_view_D52": {"cells": [cell_name(*PRIMARY_CELL), cell_name(*REALISTIC_CELL)],
                               "method": "walk the two-venue (XNAS+XNYS) top-10 book at 09:30:59 (open fills, forced open exits) or "
                                         "15:59:59 (close fills and exits) for the actual leg size; cost = average price vs mid in bps; "
                                         "book too thin -> reported as unfillable"},
        "extra_disclosed": "ex-MGM-bid copy of the primary and realistic cells (HANDOFF rule 5)",
        "model_scoring": "NOT run in this job: step7_train drops 2025+ rows by design and needs holdout engine targets (which exist only "
                         "after this run); scoring means re-running the trainer, i.e. a separate pre-registered job. Rule B1 (= sleeve A) IS scored.",
        "boundary_trades": "trades entered in Dec 2024 and exited in Jan 2025 or later (signal months 2024-10/11/12) belong to the holdout (D20)",
    }


def data_hashes() -> dict:
    """sha256 of the data files the grid reads (relative path -> hash); a file that is not there is left out. The daily
    returns of the in-sample stage count too: they are the past of the holdout book's volatility target."""
    files = [DATA / "model_data.csv", DATA / "regime" / "regime_daily.csv", DATA / "half_spread.csv", DATA / "corporate_events.csv",
             DATA / "public_prices" / "manifest.json", INSAMPLE_DAILY]
    files += [DATA / "public_prices" / f"{t}.csv" for t in price_tickers()]          # the manifest does not change when one of these is edited
    return {str(p.relative_to(ROOT)).replace("\\", "/"): sha256_file(p) for p in files if p.exists()}


def write_frozen_spec() -> dict:
    model_path = RESULTS / "frozen_model_v1.json"
    model = json.loads(model_path.read_text(encoding="utf-8"))
    spec = {"schema": "frozen_spec_step8", "written_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "dev_end": DEV_END, "holdout_start": HOLDOUT_START, "holdout_end": HOLDOUT_END,
            "grid": grid_definition(),
            "model": {"file": "results/frozen_model_v1.json", "file_sha256": sha256_file(model_path), "tag": model.get("tag"),
                      "headline_variant": model.get("headline_variant"), "verdict": model.get("ml_beats_rules_primary"),
                      "selections": model["selections"], "holdout_protocol": model.get("holdout_protocol")},
            "code_sha256": code_hashes(),
            "data_sha256": data_hashes()}
    FROZEN_SPEC.write_text(json.dumps(spec, indent=2), encoding="utf-8")
    return spec


def check_frozen_code() -> list:
    """Names of source files that changed since the freeze (empty list = identical)."""
    spec = json.loads(FROZEN_SPEC.read_text(encoding="utf-8"))
    now = code_hashes()
    return [k for k, v in spec["code_sha256"].items() if now.get(k) != v] + [k for k in now if k not in spec["code_sha256"]]


def check_frozen_data() -> list:
    """Names of data files that changed, disappeared or are new since the freeze (empty list = identical), and the frozen
    model if it is not the one that was frozen."""
    spec = json.loads(FROZEN_SPEC.read_text(encoding="utf-8"))
    frozen, now = dict(spec.get("data_sha256", {})), data_hashes()
    model = spec.get("model", {})
    if model.get("file_sha256") and (ROOT / model["file"]).exists():
        frozen[model["file"]], now[model["file"]] = model["file_sha256"], sha256_file(ROOT / model["file"])
    return sorted(k for k in set(frozen) | set(now) if frozen.get(k) != now.get(k))


# ================================================================================================ stages
def stage_insample():
    from src import step3_costs as s3
    from src.lib.runlog import log_run
    from src.lib.sleeves import load_model_data
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    store = make_store(DEV_END)
    costs = s3.default_cost_model()
    trades, legs = dev_trades(load_model_data())
    rows, daily, results, _legs = run_grid(trades, legs, store, costs, "dev")
    grid = pd.DataFrame(rows)
    grid.to_csv(GRID_INSAMPLE, index=False)
    # dev daily series per cell and sleeve (warm-up for the holdout vol target; past data only)
    cols = {}
    for name, d in daily.items():
        for k in PRIMARY:
            cols[f"{name}::{k}"] = d[k]
    pd.DataFrame(cols).sort_index().to_csv(INSAMPLE_DAILY, index_label="date")
    check = equality_check(grid, results, trades, legs, store, costs)
    check.to_csv(EQUALITY_CSV, index=False)
    print(check.to_string())
    for r in rows:                                     # every time: readers of runs.csv take the last row of a variant
        name = cell_name(r["base_usd"], r["sizing"], r["entry"])
        log_run(step=STEP_GRID, sleeve=r["sleeve"], variant=name, params={"cell": name, "sample": "dev"}, sample="dev",
                metrics={k: r[k] for k in ("n_trades", "sharpe", "max_drawdown", "calmar", "hit_rate", "mean_trade_gross",
                                           "mean_trade_net", "ann_return", "ann_vol")},
                notes="step8 in-sample grid (before the holdout)", primary=False)
    print("wrote", GRID_INSAMPLE)


def equality_check(grid, results, trades, legs, store, costs) -> pd.DataFrame:
    """The $1M / plain / open cell must equal results_summary.csv (and the engine itself) to within rounding."""
    summ = pd.read_csv(TABLES / "results_summary.csv").set_index("config")
    name = cell_name(*PRIMARY_CELL)
    rows = []
    for k in PRIMARY:
        mine = grid[(grid["sleeve"] == k) & (grid["base_usd"] == PRIMARY_CELL[0]) & (grid["sizing"] == "plain") & (grid["entry"] == "open")].iloc[0]
        for col in ("n_trades", "sharpe", "max_drawdown", "calmar", "hit_rate", "mean_trade_gross", "mean_trade_net", "ann_return", "ann_vol", "turnover"):
            ref = float(summ.loc[k, col])
            rows.append({"item": f"{k}:{col}", "this_script": float(mine[col]), "reference": ref, "abs_diff": abs(float(mine[col]) - ref), "source": "results_summary.csv"})
        engine_res = eng.run_trades(trades[k], legs[k], store, costs, base_notional=PRIMARY_CELL[0], sample="dev")
        diff = (engine_res.daily["net_ret"] - results[(name, k)].daily["net_ret"]).abs().max()
        rows.append({"item": f"{k}:daily_net_ret_vs_engine", "this_script": float(diff), "reference": 0.0, "abs_diff": float(diff), "source": "engine.run_trades"})
    comb = pd.read_csv(TABLES / "combined_daily_returns.csv", index_col=0, parse_dates=True)["daily_vol_targeted"].dropna()
    sizing = pd.read_csv(TABLES / "combined_sizing.csv")
    sizing = sizing[(sizing["book"] == "combined") & (sizing["sizing"] == "vol_target")].iloc[0]
    mine = grid[(grid["sleeve"] == "combined") & (grid["base_usd"] == PRIMARY_CELL[0]) & (grid["sizing"] == "plain") & (grid["entry"] == "open")].iloc[0]
    st = met.summarize(comb)
    for col, ref in (("sharpe", st["sharpe"]), ("max_drawdown", st["max_drawdown"]), ("ann_return", st["ann_return"]), ("ann_vol", st["ann_vol"]),
                     ("turnover", float(sizing.get("turnover_without_resizing", sizing["turnover"])))):      # older files: one column
        rows.append({"item": f"combined:{col}", "this_script": float(mine[col]), "reference": float(ref), "abs_diff": abs(float(mine[col]) - float(ref)),
                     "source": "combined_daily_returns.csv / combined_sizing.csv"})
    return pd.DataFrame(rows)


def stage_freeze():
    for marker in (GRID_HOLDOUT, HOLDOUT_STARTED):
        if marker.exists():
            raise RuntimeError(f"the holdout has already been run or started ({marker}): the freeze it ran on is its record and is not overwritten (D44)")
    spec = write_frozen_spec()
    print("wrote", FROZEN_SPEC, "| code files hashed:", len(spec["code_sha256"]), "| cells:", len(spec["grid"]["cells"]))


def holdout_pipeline(sample, trades, legs, store, costs, warm, out_dir, tag, extra_notes=None, write_runs=False):
    """Grid + ex-MGM-bid copy + order-book view + equity PNGs + files (+ runs.csv rows). ALL numbers are computed first and
    files are written at the very end. The same function runs the real holdout (sample='holdout') and the rehearsal on
    in-sample data (sample='dev', tag='rehearsal', nothing logged) so crashes are found before the real run."""
    from src import step2_sleeves as s2
    from src.lib import plots
    from src.lib.runlog import log_run
    rows, daily, results, legs_out = run_grid(trades, legs, store, costs, sample, warm=warm)

    # disclosed extra: the same two key cells without the trades that overlap MGM's take-private bid window (HANDOFF rule 5)
    nobid = {k: s2.exclude_mgm_bid(trades[k]) for k in PRIMARY}
    extra_rows, _d, _r, _l = run_grid(nobid, legs, store, costs, sample, warm=warm, cells=[PRIMARY_CELL, REALISTIC_CELL])
    for r in extra_rows:
        r["sample"] = f"{sample}_ex_mgm_bid"

    # order-book view (D52): the primary cell and the realistic cell, every leg's entry and exit
    ob = []
    for cell in (PRIMARY_CELL, REALISTIC_CELL):
        name = cell_name(*cell)
        for k in PRIMARY:
            ob.append(orderbook_costs(legs_out[(name, k)], cell[2], name, k, costs, store))
    ob = pd.concat(ob, ignore_index=True)

    # ---- everything is computed: now write
    out_dir.mkdir(parents=True, exist_ok=True)
    grid = pd.DataFrame(rows)
    pd.DataFrame(extra_rows).to_csv(out_dir / f"grid_{tag}_ex_mgm_bid.csv", index=False)
    ob.to_csv(out_dir / ("orderbook_costs.csv" if tag == "holdout" else f"orderbook_costs_{tag}.csv"), index=False)
    orderbook_summary(ob).to_csv(out_dir / f"orderbook_summary_{tag}.csv", index=False)
    if tag == "holdout":
        side_by_side(pd.read_csv(GRID_INSAMPLE), grid).to_csv(out_dir / "side_by_side.csv", index=False)
    cols = {}
    for name, d in daily.items():
        for key in list(PRIMARY) + ["combined_eq", "combined_vt", "combined_vt_scaling_costs_charged"]:
            cols[f"{name}::{key}"] = d[key]
    pd.DataFrame(cols).sort_index().to_csv(out_dir / f"{tag}_daily_net.csv", index_label="date")
    for label, cell in (("primary_cell", PRIMARY_CELL), ("best_capacity_cell", REALISTIC_CELL)):
        d = daily[cell_name(*cell)]
        series = {k: d[k] for k in PRIMARY}
        series["combined, 10% vol target up to 5x, scaling costs not charged"] = d["combined_vt"].dropna()
        series["same, scaling costs charged"] = d["combined_vt_scaling_costs_charged"].dropna()
        series = {k: v for k, v in series.items() if len(v.dropna())}          # a sleeve with no trades has nothing to draw
        plots.equity_and_drawdown(series, f"{tag}: net, {cell_name(*cell)}", out_dir / f"equity_{tag}_{label}.png")
    if extra_notes is not None:
        (out_dir / f"{tag}_build_notes.json").write_text(json.dumps(extra_notes, indent=2, default=str), encoding="utf-8")
    if write_runs:
        for r in rows:
            name = cell_name(r["base_usd"], r["sizing"], r["entry"])
            log_run(step=STEP_HOLDOUT, sleeve=r["sleeve"], variant=name,
                    params={"cell": name, "sample": "holdout", "frozen_spec": "results/frozen_spec.json"}, sample="holdout",
                    metrics={k: r[k] for k in ("n_trades", "sharpe", "max_drawdown", "calmar", "hit_rate", "mean_trade_gross",
                                               "mean_trade_net", "ann_return", "ann_vol")},
                    notes="one-time holdout 2025-01..2026-09 (D44), frozen grid, free daily prices",
                    primary=(r["sleeve"] != "combined" and (r["base_usd"], r["sizing"], r["entry"]) == PRIMARY_CELL))
    grid.to_csv(out_dir / f"grid_{tag}.csv", index=False)          # written LAST: its existence means "the holdout ran" (run-once guard)
    return grid


def stage_rehearsal():
    """Dress rehearsal of the holdout code path on IN-SAMPLE trades (no holdout data is read, nothing is logged)."""
    from src import step2_sleeves as s2
    from src import step3_costs as s3
    from src.lib.sleeves import load_model_data
    store = make_store(DEV_END)
    trades, legs = dev_trades(load_model_data())
    grid = holdout_pipeline("dev", trades, legs, store, s3.default_cost_model(), None, RESULTS / "tmp" / "holdout_rehearsal", "rehearsal")
    print(grid[grid["sleeve"] == "combined"][["base_usd", "sizing", "entry", "n_trades", "sharpe", "sharpe_scaling_costs_charged"]].to_string())


def stage_holdout():
    """The ONE holdout run (D44). Refuses to run twice, after an unfinished run, or if any source or data file changed
    since the freeze."""
    from src import step2_sleeves as s2
    from src import step3_costs as s3
    from src.lib.sleeves import load_model_data
    if not allow_holdout():
        raise PermissionError("set RUN_HOLDOUT=1 to run the holdout (D44)")
    if not FROZEN_SPEC.exists():
        raise RuntimeError("run --stage freeze first")
    changed = check_frozen_code()
    if changed:
        raise RuntimeError(f"source files changed since the freeze: {changed}")
    changed = check_frozen_data()                           # before make_store(): a price download rewrites the hashed manifest
    if changed:
        raise RuntimeError(f"data files changed since the freeze: {changed}")
    runs = pd.read_csv(RESULTS / "runs.csv")
    if GRID_HOLDOUT.exists() or (runs["step"] == STEP_HOLDOUT).any():
        raise RuntimeError("the holdout was already run once (D44): nothing is run again")
    if HOLDOUT_STARTED.exists():
        raise RuntimeError(f"a holdout run was started before and did not finish ({HOLDOUT_STARTED}); its results may have been seen (D44): nothing is run again")

    store = make_store(HOLDOUT_END)
    costs = s3.default_cost_model()
    hold, dev_part, skips = holdout_trades()
    dev_built, _ = dev_trades(load_model_data())
    key = lambda lst: [(t.signal_month, round(t.weight, 12)) for t in lst]
    same_dev = {k: key(dev_part[k]) == key(dev_built[k]) for k in PRIMARY}
    print("dev part of the extended build equals the Steps 2-4 trade lists:", same_dev)
    cfgs = primary_configs()
    legs = {k: s2.build_legs(cfgs[k]) for k in PRIMARY}
    warm_all = pd.read_csv(INSAMPLE_DAILY, index_col=0, parse_dates=True)
    warm = {cell_name(*c): {k: warm_all[f"{cell_name(*c)}::{k}"].dropna() for k in PRIMARY} for c in all_cells()}
    print({k: len(v) for k, v in hold.items()}, "holdout trades built")
    notes = {"dev_part_equals_steps_2_4": same_dev, "n_holdout_trades_built": {k: len(v) for k, v in hold.items()},
             "builder_skips_from_2024-09": {k: [x for x in v if x["signal_month"] >= "2024-09"] for k, v in skips.items()}}
    # The grid prints its results while it runs and the marker file is written last. This file keeps a crash in between from
    # leaving the holdout looking unused. Not a runs.csv row: those are the 48 results.
    with open(HOLDOUT_STARTED, "x", encoding="utf-8") as fh:
        json.dump({"started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "frozen_spec_sha256": sha256_file(FROZEN_SPEC)}, fh, indent=2)
    grid = holdout_pipeline("holdout", hold, legs, store, costs, warm, OUT_DIR, "holdout", extra_notes=notes, write_runs=True)
    print(grid[grid["sleeve"] == "combined"][["base_usd", "sizing", "entry", "n_trades", "sharpe", "sharpe_scaling_costs_charged",
                                              "max_drawdown", "ann_return"]].to_string())
    print("wrote", GRID_HOLDOUT)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("insample", "rehearsal", "freeze", "holdout"), required=True)
    a = ap.parse_args(argv)
    {"insample": stage_insample, "rehearsal": stage_rehearsal, "freeze": stage_freeze, "holdout": stage_holdout}[a.stage]()


if __name__ == "__main__":
    main()
