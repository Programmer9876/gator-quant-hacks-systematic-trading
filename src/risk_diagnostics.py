"""
risk_diagnostics.py -- risk numbers for the risk management plan (rubric criterion 3, decision D46).

What this file does, in plain words
  1. PRICE-ONLY DIAGNOSTICS (default run, no strategy P&L is used):
       python -m src.risk_diagnostics
     Reads data/ohlcv_daily.csv (daily prices), keeps only dates <= 2024-12-31 (D20) and writes
     results/tables/risk_*.csv: betas of every leg and of the long-short spread to SPY, leg
     correlations, spread volatility, hedge effectiveness, tail risk (VaR / CVaR), stress scenarios,
     worst days, dividends and borrow drag on the short leg, position size versus daily volume,
     the exposure the planned trades create by construction, the cost of the regime switches, the
     release-timing risk, a controls table, and a flat key table for the quant note.
  2. REFERENCE CODE FOR THE TWO PRE-REGISTERED OVERLAYS (D46), as small pure functions with tests:
       RM1 drawdown circuit breaker  -> rm1_multiplier(), rm1_state(), rm1_fixed_point()
       RM2 earnings blackout         -> rm2_blocked(), rm2_blackout_sessions()
     The final retrain uses these as the written-down specification (docs/thesis_sections/risk_management.md,
     section 7). Nothing in the engine is changed by this file.
  3. STRATEGY-LEVEL STRESS TABLES for AFTER the final retrain:
       python -m src.risk_diagnostics --strategy
     Reads the combined daily net returns that Step 4 writes and the primary sleeves' trades net of costs that
     `python -m src.reproduce` writes, and
     reports CVaR, drawdown in the stress windows, worst trades, beta to SPY and the volatility-target scale.
     It does nothing useful until those files exist, and it only reads dates <= 2024-12-31
     (the holdout needs RUN_HOLDOUT=1, decision D44).
  4. python -m src.risk_diagnostics --refresh-doc
     Rewrites the numbers that are tagged  <!--k:key-->value<!--/k-->  in
     docs/thesis_sections/risk_management.md from results/tables/risk_note_keys.csv, so the long
     write-up always matches the tables (tests/test_risk_diagnostics.py checks this).

Conventions
  * Returns are close-to-close from adj_close (dividends included, so a short pays the dividend).
  * "Unit spread" = long $1 of the equal-weight MGM+WYNN basket, short $1 of the equal-weight RRR+BYD
    hedge (dollar-neutral, the primary spec). Weight +1 = long spread, weight -1 = short spread.
  * Multi-day figures are buy-and-hold (positions drift, no rebalancing), like the engine.
  * Percent columns are in percent units (5.2 means 5.2 %). USD columns are dollars at the base
    notional of $1,000,000 per side (weight 1) or at the |z| cap of 2 (x2).
  * Overlapping multi-day windows are used for VaR / CVaR, so those numbers are descriptive only:
    neighbouring windows share days and the effective sample is about n / horizon.
"""
from __future__ import annotations

import argparse
import glob
import inspect
import json
import math
import os
import re
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (COVID_END, COVID_START, CORE, DATA, DEV_END, HEDGE_PRIMARY, HEDGE_ROBUST, ROOT,
                        TABLES, allow_holdout)

# --------------------------------------------------------------------------------------------
# constants (every value is a pre-registered rule or a convention, not a result)
# --------------------------------------------------------------------------------------------
SPY = HEDGE_ROBUST[0]                       # "SPY"
BASKET = list(CORE)                         # ["MGM", "WYNN"]  (Strip-heavy, long side at weight > 0)
HEDGE = list(HEDGE_PRIMARY)                 # ["RRR", "BYD"]   (locals, short side at weight > 0)
LEGS = BASKET + HEDGE
BASE_NOTIONAL = 1_000_000.0                 # D6: $1M per side at weight 1
Z_CAP = 2.0                                 # D6: weight = z capped at +-2
ROLL_WINDOW = 252                           # sessions; same lookback as PriceStore.beta (engine)
HORIZONS = (1, 5, 10, 20)                   # sessions; Sleeve A holds 3-9, B about 20, C 20
ALPHAS = (0.95, 0.99)
BORROW_RATES = (0.005, 0.02, 0.05, 0.10, 0.25)   # per year; 0.005 is the cost model's assumption
A1_START = pd.Period(COVID_START, "M").start_time.normalize()   # 2020-03-01 (D32 / D43 window)
A1_END = pd.Period(COVID_END, "M").end_time.normalize()         # 2022-06-30
RM1_THRESHOLD = 0.15                        # D46: more than 15 % below the running peak
RM1_FACTOR = 0.5                            # D46: new positions at 50 %
RM1_SENSITIVITY = (0.10, 0.20)              # D46: sensitivity thresholds
RM1_TOL = 1e-12                             # float noise: 0.85 / 1.0 - 1 is -0.15000000000000002, which must NOT count as 'more than 15 %'
RM2_BEFORE, RM2_AFTER = 2, 1                # D46: 2 sessions before to 1 session after the release
PRIMARY_SLEEVES = ("A", "B_live", "C20")    # keys of results/tables/trades_planned_<key>.csv
BOT_GROSS_CAP_MULT = 4.0                    # src/lib/ledger.py RiskLimits default (read again below)
KEYS_CSV = "risk_note_keys.csv"
EARNINGS_CSV = "risk_earnings_calendar.csv"
# SEC EDGAR company numbers of the four traded names (they appear in data/corporate_events.csv sources)
EDGAR_CIKS = {"MGM": "0000789570", "WYNN": "0001174922", "BYD": "0000906553", "RRR": "0001653653"}
R2_CHANGE_WINDOW_DAYS = 3                   # TSA values are posted up to two days after the day they describe: how close an entry may be to an R2 change
RM2_LEAD_DAYS = (0, 3, 7, 14)               # sensitivity: how many calendar days before the release its date was public
LONG_DOC = ROOT / "docs" / "thesis_sections" / "risk_management.md"

# Events that are used as single-name stress scenarios. The dates come from data/corporate_events.csv
# (matched by a word in the event text); BOYD_Q1_2024 is the one event typed here, with its sources
# in docs/thesis_sections/risk_management.md (Boyd press release of 2024-04-25, call at 17:00 ET).
EVENT_WORDS = {"wynn_scandal": "sexual-misconduct", "mgm_cyberattack": "cyberattack", "mgm_route91": "Route 91"}
BOYD_REACTION_DAY = "2024-04-26"


# --------------------------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------------------------
def _dev_end(end=None) -> pd.Timestamp:
    """The last date any function here may read. Past DEV_END only with RUN_HOLDOUT=1 (D44)."""
    end = pd.Timestamp(DEV_END if end is None else end)
    if end > pd.Timestamp(DEV_END) and not allow_holdout():
        raise PermissionError("risk_diagnostics: dates after %s belong to the holdout, which is locked "
                              "until RUN_HOLDOUT=1 (decision D44)" % DEV_END)
    return end


def _safe_read(path, **kw):
    """read_csv that returns None when the file does not exist (other workflows write some inputs)."""
    p = Path(path)
    return pd.read_csv(p, **kw) if p.exists() else None


def _ann_vol(x) -> float:
    x = pd.Series(x).dropna()
    return float(x.std(ddof=1) * math.sqrt(252)) if len(x) > 2 else float("nan")


def _date_str(ts) -> str:
    return "" if ts is None or pd.isna(ts) else pd.Timestamp(ts).strftime("%Y-%m-%d")


# --------------------------------------------------------------------------------------------
# 1. loading prices and building the books
# --------------------------------------------------------------------------------------------
def load_prices(daily: pd.DataFrame | None = None, end=None, path=None) -> dict:
    """Wide tables (date x ticker) for adj_close, close and dollar_volume, dates <= end (dev only).

    `daily` may be injected (tests); otherwise data/ohlcv_daily.csv is read. A duplicated
    (date, ticker) row raises, like PriceStore does.
    """
    end = _dev_end(end)
    if daily is None:
        daily = pd.read_csv(path or DATA / "ohlcv_daily.csv",
                            usecols=["date", "ticker", "open", "low", "close", "adj_close", "dollar_volume"], parse_dates=["date"])
    daily = daily.loc[daily["ticker"].isin(LEGS + [SPY]) & (pd.to_datetime(daily["date"]) <= end)]
    out = {}
    for col in ("adj_close", "close", "dollar_volume", "open", "low"):          # open / low are optional (short-sale rule table)
        if col in daily.columns:
            out[col] = daily.pivot(index="date", columns="ticker", values=col).sort_index()
    return out


def simple_returns(adj: pd.DataFrame) -> pd.DataFrame:
    """Close-to-close simple returns from adjusted closes (first row NaN)."""
    return adj / adj.shift(1) - 1.0


def common_returns(adj: pd.DataFrame) -> pd.DataFrame:
    """Returns on the dates where every leg and SPY have a price (RRR starts in 2016, so this is 2016-04-28 on)."""
    r = simple_returns(adj[LEGS + [SPY]])
    return r.dropna(how="any")


def make_books(rets: pd.DataFrame) -> pd.DataFrame:
    """Daily-rebalanced equal-weight books: basket (MGM, WYNN), hedge (RRR, BYD) and the unit spread."""
    b = rets[BASKET].mean(axis=1, skipna=False)
    h = rets[HEDGE].mean(axis=1, skipna=False)
    return pd.DataFrame({"basket": b, "hedge": h, "spread": b - h}, index=rets.index)


def period_masks(index) -> dict:
    """Boolean masks (by return date) for the whole sample and the COVID-window split used by D32 / D43."""
    idx = pd.DatetimeIndex(index)
    pre, post = idx < A1_START, idx > A1_END
    return {"full": np.ones(len(idx), dtype=bool), "pre_covid": np.asarray(pre),
            "covid_window": np.asarray((idx >= A1_START) & (idx <= A1_END)),
            "post_covid": np.asarray(post), "ex_covid": np.asarray(pre | post)}


# --------------------------------------------------------------------------------------------
# 2. regression, betas, correlations
# --------------------------------------------------------------------------------------------
def ols(y, x) -> dict:
    """y = alpha + beta * x with heteroskedasticity-robust (HC1) standard error of beta. Plain formulas."""
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    ok = np.isfinite(y) & np.isfinite(x)
    y, x = y[ok], x[ok]
    n = len(y)
    nan = float("nan")
    if n < 3:
        return dict(n=n, beta=nan, alpha=nan, se=nan, t=nan, r2=nan, corr=nan)
    xm, ym = x.mean(), y.mean()
    sxx = float(((x - xm) ** 2).sum())
    syy = float(((y - ym) ** 2).sum())
    sxy = float(((x - xm) * (y - ym)).sum())
    if sxx <= 0 or syy <= 0:
        return dict(n=n, beta=nan, alpha=nan, se=nan, t=nan, r2=nan, corr=nan)
    beta = sxy / sxx
    alpha = ym - beta * xm
    e = y - alpha - beta * x
    se = math.sqrt(n / (n - 2) * float(((x - xm) ** 2 * e ** 2).sum())) / sxx      # HC1
    return dict(n=n, beta=beta, alpha=alpha, se=se, t=beta / se if se > 0 else nan,
                r2=1.0 - float((e ** 2).sum()) / syy, corr=sxy / math.sqrt(sxx * syy))


def beta_table(rets: pd.DataFrame, books: pd.DataFrame) -> pd.DataFrame:
    """Beta of every leg, both books and the spread to SPY, for the whole sample and the sub-periods."""
    series = {t: rets[t] for t in LEGS}
    series.update({"basket": books["basket"], "hedge": books["hedge"], "spread": books["spread"]})
    rows = []
    for pname, mask in period_masks(rets.index).items():
        spy = rets[SPY].to_numpy()[mask]
        for name, s in series.items():
            fit = ols(s.to_numpy()[mask], spy)
            rows.append(dict(period=pname, series=name, n=fit["n"], beta_spy=fit["beta"], se_hc1=fit["se"],
                             t=fit["t"], r2=fit["r2"], corr_spy=fit["corr"],
                             vol_ann=_ann_vol(s.to_numpy()[mask])))
    return pd.DataFrame(rows)


def corr_table(rets: pd.DataFrame, books: pd.DataFrame) -> pd.DataFrame:
    """Pairwise correlations of the legs, SPY and the two books, in long format, by period."""
    data = rets[LEGS + [SPY]].copy()
    data["basket"], data["hedge"], data["spread"] = books["basket"], books["hedge"], books["spread"]
    names = list(data.columns)
    rows = []
    for pname, mask in period_masks(rets.index).items():
        sub = data.loc[mask]
        c = sub.corr()
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                rows.append(dict(period=pname, a=a, b=b, corr=float(c.loc[a, b]), n=int(len(sub))))
    return pd.DataFrame(rows)


def rolling_beta(y: pd.Series, x: pd.Series, window: int = ROLL_WINDOW) -> pd.Series:
    """Rolling OLS beta of y on x, LAGGED one session: the value on day t uses days t-window .. t-1 only
    (the engine's beta hedge also uses sessions strictly before the entry)."""
    return (y.rolling(window).cov(x) / x.rolling(window).var()).shift(1)


def rolling_beta_table(rets: pd.DataFrame, books: pd.DataFrame) -> pd.DataFrame:
    """Distribution of the 252-session lagged beta to SPY (overall and by calendar year) for the books."""
    rows = []
    for name in ("basket", "hedge", "spread"):
        rb = rolling_beta(books[name], rets[SPY]).dropna()
        groups = [("overall", rb)] + [("%d" % yr, g) for yr, g in rb.groupby(rb.index.year)]
        for scope, g in groups:
            rows.append(dict(series=name, scope=scope, n=len(g), min=g.min(), p05=g.quantile(0.05),
                             median=g.median(), mean=g.mean(), p95=g.quantile(0.95), max=g.max()))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------------
# 3. hedge effectiveness and spread summary
# --------------------------------------------------------------------------------------------
def hedge_effectiveness(rets: pd.DataFrame, books: pd.DataFrame) -> dict:
    """How much risk the dollar-neutral locals hedge removes, versus the minimum-variance ratio and a
    SPY beta hedge (rolling, lagged, like the engine's robustness variant)."""
    b, h, s, spy = books["basket"], books["hedge"], books["spread"], rets[SPY]
    out = {"n_obs": int(len(b)), "first_date": _date_str(b.index[0]), "last_date": _date_str(b.index[-1])}
    out["corr_basket_hedge"] = float(b.corr(h))
    out["var_removed_by_hedge"] = float(1.0 - s.var(ddof=1) / b.var(ddof=1))
    h_star = float(b.cov(h) / h.var(ddof=1))                      # minimum-variance hedge notional per $1 of basket
    out["min_var_hedge_ratio"] = h_star
    out["vol_ann_basket"], out["vol_ann_hedge"], out["vol_ann_spread"] = _ann_vol(b), _ann_vol(h), _ann_vol(s)
    out["vol_ann_spread_minvar"] = _ann_vol(b - h_star * h)
    beta_lag = rolling_beta(b, spy)
    spy_hedged = (b - beta_lag * spy).dropna()
    out["vol_ann_spread_spyhedge"] = _ann_vol(spy_hedged)
    out["ratio_vol_spyhedge_to_dollar_neutral"] = out["vol_ann_spread_spyhedge"] / _ann_vol(s.reindex(spy_hedged.index))   # same sessions
    out["beta_spyhedged_to_spy"] = ols(spy_hedged.to_numpy(), spy.reindex(spy_hedged.index).to_numpy())["beta"]
    out["skew_spread"], out["excess_kurtosis_spread"] = float(s.skew()), float(s.kurt())
    down, up = spy < 0, spy > 0                                    # asymmetry of the spread's market exposure
    out["beta_spread_spy_down_days"] = ols(s[down].to_numpy(), spy[down].to_numpy())["beta"]
    out["beta_spread_spy_up_days"] = ols(s[up].to_numpy(), spy[up].to_numpy())["beta"]
    return out


def spread_summary_table(rets, books, adj) -> pd.DataFrame:
    """One row per metric (metric, value) for the unit spread: hedge quality, tails, vol by period."""
    eff = hedge_effectiveness(rets, books)
    s = books["spread"]
    rows = [(k, v) for k, v in eff.items()]
    for pname, mask in period_masks(rets.index).items():
        rows.append(("vol_ann_spread_" + pname, _ann_vol(s.to_numpy()[mask])))
    for sign, series in (("long_spread", s), ("short_spread", -s)):
        v, c = var_cvar(series.to_numpy(), 0.95)
        rows += [("var95_1d_%s_pct" % sign, 100 * v), ("cvar95_1d_%s_pct" % sign, 100 * c),
                 ("worst_day_%s_pct" % sign, 100 * float(series.min())), ("worst_day_%s_date" % sign, _date_str(series.idxmin()))]
    for leg in LEGS:
        r = rets[leg]
        rows += [("worst_day_%s_pct" % leg.lower(), 100 * float(r.min())), ("worst_day_%s_date" % leg.lower(), _date_str(r.idxmin())),
                 ("best_day_%s_pct" % leg.lower(), 100 * float(r.max())), ("best_day_%s_date" % leg.lower(), _date_str(r.idxmax()))]
    return pd.DataFrame(rows, columns=["metric", "value"])


# --------------------------------------------------------------------------------------------
# 4. tails: VaR / CVaR over the holding horizons
# --------------------------------------------------------------------------------------------
def var_cvar(pnl, alpha: float = 0.95) -> tuple:
    """Empirical VaR and CVaR of a P&L sample, both returned as positive LOSS fractions.

    k = ceil((1 - alpha) * n); the k worst outcomes are the tail. VaR = the k-th worst loss (the mildest
    tail loss); CVaR = the mean of the k worst losses, so CVaR >= VaR always (Rockafellar-Uryasev).
    """
    x = np.sort(np.asarray(pnl, dtype=float)[np.isfinite(np.asarray(pnl, dtype=float))])
    n = len(x)
    if n == 0:
        return float("nan"), float("nan")
    k = max(1, int(math.ceil((1.0 - alpha) * n - 1e-12)))
    return float(-x[k - 1]), float(-x[:k].mean())


def forward_spread(adj: pd.DataFrame, h: int) -> pd.Series:
    """h-session buy-and-hold unit spread starting at each close t: mean(basket legs) - mean(hedge legs),
    each leg's return from the close of t to the close of t+h (adjusted closes)."""
    fwd = adj[LEGS].shift(-h) / adj[LEGS] - 1.0
    s = fwd[BASKET].mean(axis=1, skipna=False) - fwd[HEDGE].mean(axis=1, skipna=False)
    return s.dropna()


def horizon_tail_table(adj: pd.DataFrame, horizons=HORIZONS) -> pd.DataFrame:
    """VaR / CVaR (95, 99) of the long and the short unit spread at each holding horizon.

    Two samples: 'full' (every start date) and 'ex_covid' (start dates whose whole holding window lies outside
    the A1 window of 2020-03-01..2022-06-30), because the March 2020 days dominate the full-sample tail.
    """
    start = adj[LEGS].dropna(how="any").index[0]          # first date where all four legs exist
    sub = adj.loc[start:]
    rows = []
    for h in horizons:
        s = forward_spread(sub, h)
        ends = pd.Series(sub.index, index=sub.index).shift(-h).reindex(s.index)       # close date of each window
        outside = (ends < A1_START) | (s.index > A1_END)
        for sample, part in (("full", s), ("ex_covid", s[outside.to_numpy()])):
            for side, pnl in (("long_spread", part), ("short_spread", -part)):
                row = dict(sample=sample, horizon_sessions=h, side=side, n=len(pnl), mean_pct=100 * pnl.mean(),
                           std_pct=100 * pnl.std(ddof=1), worst_pct=100 * pnl.min(), worst_start=_date_str(pnl.idxmin()))
                for a in ALPHAS:
                    v, c = var_cvar(pnl.to_numpy(), a)
                    tag = int(round(a * 100))
                    row["var%d_pct" % tag], row["cvar%d_pct" % tag] = 100 * v, 100 * c
                row["cvar95_usd_base"] = row["cvar95_pct"] / 100 * BASE_NOTIONAL
                row["cvar95_usd_cap"] = row["cvar95_usd_base"] * Z_CAP
                rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------------
# 5. stress scenarios and worst days (price-only, both signs)
# --------------------------------------------------------------------------------------------
def _prev_session(index, date):
    """Last session strictly before `date`."""
    pos = index.searchsorted(pd.Timestamp(date), side="left") - 1
    return index[pos] if pos >= 0 else None


def _last_session_on_or_before(index, date):
    pos = index.searchsorted(pd.Timestamp(date), side="right") - 1
    return index[pos] if pos >= 0 else None


def _peak_to_trough(spy: pd.Series, peak_from, peak_to, trough_to):
    """Dates of the SPY high inside [peak_from, peak_to] and of the low between that high and trough_to."""
    seg = spy.loc[peak_from:peak_to]
    peak = seg.idxmax()
    trough = spy.loc[peak:trough_to].idxmin()
    return peak, trough


def build_scenarios(adj: pd.DataFrame, events: pd.DataFrame | None) -> list:
    """Scenario windows as dicts (name, entry, exit, why). Entry and exit are CLOSE dates: the position is
    opened at the entry close and valued at the exit close. Market windows are found from the data."""
    spy = adj[SPY].dropna()
    idx = spy.index
    sc = []
    p, t = _peak_to_trough(spy, "2020-01-01", "2020-03-31", "2020-06-30")
    sc.append(dict(name="covid_crash_spy_peak_to_trough", entry=p, exit=t, why="SPY high before the crash to its low"))
    sc.append(dict(name="nv_closure_r1", entry=_prev_session(idx, "2020-03-17"), exit=_last_session_on_or_before(idx, "2020-06-03"),
                   why="Nevada casino closure window (R1, D38)"))
    p, t = _peak_to_trough(spy, "2021-10-01", "2022-03-31", "2022-12-31")
    sc.append(dict(name="bear_2022_spy_peak_to_trough", entry=p, exit=t, why="SPY high of late 2021 / early 2022 to the 2022 low"))
    p, t = _peak_to_trough(spy, "2018-08-01", "2018-10-31", "2019-01-31")
    sc.append(dict(name="selloff_q4_2018_spy_peak_to_trough", entry=p, exit=t, why="SPY autumn 2018 high to the December 2018 low"))
    for name, word in EVENT_WORDS.items():
        if events is None or "event" not in events.columns:
            continue
        hit = events.loc[events["event"].astype(str).str.contains(word, regex=False)]
        if len(hit) == 0:
            continue
        row = hit.iloc[0]
        start = pd.Timestamp(row["start_date"])
        end = pd.Timestamp(row["end_date"]) if pd.notna(row.get("end_date")) else start
        if end > pd.Timestamp(idx[-1]):
            continue
        sc.append(dict(name=name + "_window", entry=_prev_session(idx, start), exit=_last_session_on_or_before(idx, end),
                       why="data/corporate_events.csv: " + str(row["event"])[:70]))
        sc.append(dict(name=name + "_first_day", entry=_prev_session(idx, start), exit=idx[idx.searchsorted(start)],
                       why="first trading day of the same event"))
    day = pd.Timestamp(BOYD_REACTION_DAY)
    if day in idx:
        sc.append(dict(name="locals_shock_boyd_q1_2024_day", entry=_prev_session(idx, day), exit=day,
                       why="Boyd Q1 2024 results after the close of 2024-04-25; locals names fall the next session"))
    out, seen = [], set()
    for s in sc:                                              # drop empty windows and exact duplicates
        if s["entry"] is None or s["exit"] is None or pd.Timestamp(s["exit"]) <= pd.Timestamp(s["entry"]):
            continue
        key = (pd.Timestamp(s["entry"]), pd.Timestamp(s["exit"]))
        if key in seen:
            continue
        seen.add(key)
        out.append(s)
    return out


def scenario_table(adj: pd.DataFrame, scenarios: list) -> pd.DataFrame:
    """Buy-and-hold return of every leg between the entry and exit close, the P&L of the long and short spread at the
    exit, and the WORST point of that P&L on the way (the path matters: a position can be far under water mid-window)."""
    rows = []
    for s in scenarios:
        e, x = pd.Timestamp(s["entry"]), pd.Timestamp(s["exit"])
        seg = adj.loc[e:x, LEGS + [SPY]]
        rel = seg / seg.iloc[0] - 1.0
        leg = rel.iloc[-1]
        basket, hedge = float(leg[BASKET].mean()), float(leg[HEDGE].mean())
        spread = basket - hedge
        path = (rel[BASKET].mean(axis=1) - rel[HEDGE].mean(axis=1)).iloc[1:]       # P&L of the long spread, day by day
        worst_long, worst_short = float(path.min()), float((-path).min())
        rows.append(dict(scenario=s["name"], entry_close=_date_str(e), exit_close=_date_str(x),
                         sessions=int(len(seg) - 1),
                         spy_pct=100 * leg[SPY], mgm_pct=100 * leg["MGM"], wynn_pct=100 * leg["WYNN"],
                         rrr_pct=100 * leg["RRR"], byd_pct=100 * leg["BYD"],
                         basket_pct=100 * basket, hedge_pct=100 * hedge,
                         long_spread_pct=100 * spread, short_spread_pct=-100 * spread,
                         worst_path_long_pct=100 * worst_long, worst_path_short_pct=100 * worst_short,
                         long_spread_usd_base=spread * BASE_NOTIONAL, short_spread_usd_base=-spread * BASE_NOTIONAL,
                         worst_path_long_usd_base=worst_long * BASE_NOTIONAL, worst_path_short_usd_base=worst_short * BASE_NOTIONAL,
                         why=s["why"]))
    return pd.DataFrame(rows)


def event_tags(events: pd.DataFrame | None, index) -> dict:
    """date -> list of event names. A short event (15 days or less) tags every day of its window plus one day each
    side; a long one (the Nevada closure, a dividend suspension) tags only its first and last days (+-1 day)."""
    tags = {}
    if events is None or "start_date" not in events.columns:
        return tags
    idx = pd.DatetimeIndex(index)
    one = pd.Timedelta(days=1)
    for _, r in events.iterrows():
        a = pd.Timestamp(r["start_date"])
        b = pd.Timestamp(r["end_date"]) if pd.notna(r.get("end_date")) else a
        if (b - a).days <= 15:
            hit = idx[(idx >= a - one) & (idx <= b + one)]
        else:
            hit = idx[((idx >= a - one) & (idx <= a + one)) | ((idx >= b - one) & (idx <= b + one))]
        for d in hit:
            tags.setdefault(d, []).append(str(r["event"])[:40])
    return tags


def worst_days_table(rets: pd.DataFrame, books: pd.DataFrame, events: pd.DataFrame | None, k: int = 10) -> pd.DataFrame:
    """The k worst days for the long spread and for the short spread, with every leg's return and a tag."""
    tags = event_tags(events, rets.index)
    tags.setdefault(pd.Timestamp(BOYD_REACTION_DAY), []).append("Boyd Q1 2024 results reaction")
    rows = []
    for side, pnl in (("long_spread", books["spread"]), ("short_spread", -books["spread"])):
        worst = pnl.sort_values().head(k)
        for rank, (d, v) in enumerate(worst.items(), start=1):
            rows.append(dict(side=side, rank=rank, date=_date_str(d), pnl_pct=100 * v,
                             pnl_usd_base=v * BASE_NOTIONAL, basket_pct=100 * books.loc[d, "basket"],
                             hedge_pct=100 * books.loc[d, "hedge"], spy_pct=100 * rets.loc[d, SPY],
                             mgm_pct=100 * rets.loc[d, "MGM"], wynn_pct=100 * rets.loc[d, "WYNN"],
                             rrr_pct=100 * rets.loc[d, "RRR"], byd_pct=100 * rets.loc[d, "BYD"],
                             in_a1_window=int(A1_START <= d <= A1_END), tag="; ".join(tags.get(d, []))))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------------
# 6. dividends, borrow, position size versus volume
# --------------------------------------------------------------------------------------------
def dividend_table(actions: pd.DataFrame, close: pd.DataFrame, end) -> pd.DataFrame:
    """Per name: ex-dividend dates up to `end`, yield per ex-date (dividend / previous unadjusted close)."""
    end = _dev_end(end)
    a = actions.loc[actions["ticker"].isin(LEGS) & (actions["dividend"] > 0) & (pd.to_datetime(actions["date"]) <= end)].copy()
    a["date"] = pd.to_datetime(a["date"])
    rows = []
    for t in LEGS:
        x = a.loc[a["ticker"] == t].sort_values("date")
        ylds = []
        for _, r in x.iterrows():
            prev = _prev_session(close.index, r["date"])
            px = close.loc[prev, t] if prev is not None else float("nan")
            ylds.append(100 * r["dividend"] / px if px and np.isfinite(px) else float("nan"))
        y = pd.Series(ylds, index=x["date"].to_numpy(), dtype=float)
        years = max((close[t].dropna().index[-1] - close[t].dropna().index[0]).days / 365.25, 1e-9)
        rows.append(dict(ticker=t, n_ex_dates=len(x), first_ex=_date_str(x["date"].min()) if len(x) else "",
                         last_ex=_date_str(x["date"].max()) if len(x) else "",
                         median_yield_pct=float(y.median()) if len(y) else float("nan"),
                         max_yield_pct=float(y.max()) if len(y) else float("nan"),
                         max_yield_date=_date_str(y.idxmax()) if len(y) else "",
                         n_ge_1pct=int((y >= 1.0).sum()), avg_annual_yield_pct=float(y.sum() / years)))
    return pd.DataFrame(rows)


def trade_dividends(weight: float, entry, exit_, actions: pd.DataFrame, close: pd.DataFrame) -> tuple:
    """Dividends PAID by the short legs and RECEIVED by the long legs of one trade, as a fraction of one side's
    notional. A holder of record on the evening before the ex-date owes / gets it, so the window is
    entry < ex-date <= exit. Each of the two names on a side carries half of the side's notional."""
    longs, shorts = (BASKET, HEDGE) if weight > 0 else (HEDGE, BASKET)
    entry, exit_ = pd.Timestamp(entry), pd.Timestamp(exit_)
    a = actions.loc[actions["ticker"].isin(LEGS) & (actions["dividend"] > 0)]
    paid = received = 0.0
    for _, r in a.iterrows():
        d = pd.Timestamp(r["date"])
        if not (entry < d <= exit_):
            continue
        prev = _prev_session(close.index, d)
        px = close.loc[prev, r["ticker"]] if prev is not None else float("nan")
        if not np.isfinite(px) or px <= 0:
            continue
        yld = r["dividend"] / px / 2.0
        if r["ticker"] in shorts:
            paid += yld
        elif r["ticker"] in longs:
            received += yld
    return paid, received


def hold_calendar_days(entry, exit_) -> int:
    return int((pd.Timestamp(exit_) - pd.Timestamp(entry)).days)


def borrow_dividend_tables(planned: dict, actions: pd.DataFrame, close: pd.DataFrame) -> tuple:
    """(borrow drag table, dividend drag table) per planned sleeve, from entry / exit dates and weights only."""
    borrow_rows, div_rows = [], []
    for key, tr in planned.items():
        if tr is None or len(tr) == 0:
            continue
        hold = np.array([hold_calendar_days(e, x) for e, x in zip(tr["entry_session"], tr["exit_session"])], dtype=float)
        for rate in BORROW_RATES:
            borrow_rows.append(dict(sleeve=key, borrow_rate_per_year=rate, n_trades=len(tr),
                                    mean_hold_days=hold.mean(), max_hold_days=hold.max(),
                                    drag_mean_bps=1e4 * rate * hold.mean() / 365.0, drag_max_bps=1e4 * rate * hold.max() / 365.0))
        paid, rec = [], []
        for w, e, x in zip(tr["weight"], tr["entry_session"], tr["exit_session"]):
            p, r = trade_dividends(float(w), e, x, actions, close)
            paid.append(p), rec.append(r)
        paid, rec = np.array(paid), np.array(rec)
        absw = tr["weight"].abs().to_numpy()
        div_rows.append(dict(sleeve=key, n_trades=len(tr), n_paid_on_short=int((paid > 0).sum()),
                             mean_paid_bps=1e4 * paid.mean(), max_paid_bps=1e4 * paid.max(),
                             mean_received_bps=1e4 * rec.mean(), mean_net_bps=1e4 * (rec - paid).mean(),
                             total_paid_usd_base=float((paid * absw).sum() * BASE_NOTIONAL),
                             total_received_usd_base=float((rec * absw).sum() * BASE_NOTIONAL)))
    return pd.DataFrame(borrow_rows), pd.DataFrame(div_rows)


def adv_table(dollar_volume: pd.DataFrame, max_net_w: float, bot_name_cap_mult: float) -> pd.DataFrame:
    """60-session average dollar volume (known the day before) and the share of it one name's position takes.
    'w1' / 'w2' = one trade at weight 1 / at the |z| cap; 'book_max' = the largest netted book the planned trades
    build (what a forced unwind would have to sell); 'bot_cap' = the bot's per-name cap."""
    rows = []
    for t in LEGS:
        adv = dollar_volume[t].rolling(60).mean().shift(1).dropna()
        q05, q50, q95 = adv.quantile(0.05), adv.median(), adv.quantile(0.95)
        row = dict(ticker=t, adv60_p05_usd=q05, adv60_median_usd=q50, adv60_p95_usd=q95, adv60_last_usd=adv.iloc[-1])
        # one name carries half of one side's notional
        for label, wt in (("w1", 1.0), ("w2", Z_CAP), ("book_max", max_net_w), ("bot_cap", 2 * bot_name_cap_mult)):
            order = wt * BASE_NOTIONAL / 2.0
            row["order_usd_" + label] = order
            row["pct_of_adv_median_" + label] = 100 * order / q50
            row["pct_of_adv_p05_" + label] = 100 * order / q05
        rows.append(row)
    return pd.DataFrame(rows)


def ssr_days(px: dict) -> pd.DataFrame:
    """Sessions on which the SEC short-sale circuit breaker (Rule 201) restricts NEW short sales, per name.

    Rule 201 is triggered when a stock trades 10 % or more below the PREVIOUS DAY'S CLOSE; the restriction then
    lasts for the rest of that day and the whole next day. Only the next-day effect is certain at an entry made at
    the open, so a session counts as restricted at the open when (a) the previous session triggered the breaker, or
    (b) the stock opened at least 10 % below the previous close. Needs unadjusted open / low / close.
    """
    close, low, opn = px["close"][LEGS], px["low"][LEGS], px["open"][LEGS]
    prev_close = close.shift(1)
    trigger = low <= 0.90 * prev_close                                 # breaker triggered at some time that day
    gap = opn <= 0.90 * prev_close                                     # triggered by the opening price itself
    restricted_at_open = trigger.shift(1, fill_value=False) | gap
    return restricted_at_open.where(prev_close.notna(), False).astype(bool), trigger.where(prev_close.notna(), False).astype(bool)


def ssr_table(px: dict, planned: dict | None) -> pd.DataFrame:
    """How often Rule 201 bites: per name (trigger days, sessions restricted at the open) and, for the planned
    trades, how many short sales at entry would have been restricted."""
    restricted, trigger = ssr_days(px)
    start = px["adj_close"][LEGS].dropna(how="any").index[0]
    restricted, trigger = restricted.loc[start:], trigger.loc[start:]
    rows = [dict(scope="all_sessions", item=t, n_total=len(restricted), n_flagged=int(restricted[t].sum()),
                 n_trigger_days=int(trigger[t].sum()), share_flagged=float(restricted[t].mean())) for t in LEGS]
    for key, tr in (planned or {}).items():
        n_hit = 0
        for w, e in zip(tr["weight"], tr["entry_session"]):
            shorts = HEDGE if w > 0 else BASKET
            if e in restricted.index and bool(restricted.loc[e, shorts].any()):
                n_hit += 1
        rows.append(dict(scope="planned_entries", item=key, n_total=len(tr), n_flagged=n_hit, n_trigger_days=np.nan,
                         share_flagged=n_hit / len(tr) if len(tr) else float("nan")))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------------
# 7. planned trades: exposure by construction, regime cost, release timing
# --------------------------------------------------------------------------------------------
def load_planned(tables_dir=TABLES, end=None, keys=PRIMARY_SLEEVES) -> dict:
    """results/tables/trades_planned_<key>.csv (signal-built trade lists: dates and weights only, no prices)."""
    end = _dev_end(end)
    out = {}
    for k in keys:
        df = _safe_read(Path(tables_dir) / ("trades_planned_%s.csv" % k), parse_dates=["entry_session", "exit_session"])
        if df is None:
            continue
        df = df.loc[(df["weight"].abs() > 0) & (df["exit_session"] <= end)].reset_index(drop=True)
        out[k] = df
    return out


def exposure_series(planned: dict, sessions: pd.DatetimeIndex) -> pd.DataFrame:
    """Per session, positions HELD AT THE CLOSE (entry session counts, exit session does not, because the exit is
    at that session's close): the sum of |weights| and the signed sum of weights, in units of one side's base notional.

    All trades use the same four stocks, so the book the bot holds after netting by stock has a gross exposure of
    2 x |signed sum| x base notional (one side long, one side short); 2 x (sum of |weights|) is the no-netting figure.
    """
    gross = pd.Series(0.0, index=sessions)
    net = pd.Series(0.0, index=sessions)
    for tr in planned.values():
        for w, e, x in zip(tr["weight"], tr["entry_session"], tr["exit_session"]):
            m = (sessions >= e) & (sessions < x)
            gross[m] += abs(float(w))
            net[m] += float(w)
    return pd.DataFrame({"gross_w": gross, "net_w": net})


def planned_exposure_table(planned: dict, sessions: pd.DatetimeIndex, bot_gross_cap_mult: float) -> pd.DataFrame:
    """Exposure the planned primary-spec trades create by construction (no prices, no P&L). 'Gross multiple' is the
    bot's measure: long + short dollars after netting by stock, divided by the base notional."""
    if not planned:
        return pd.DataFrame()
    first = min(tr["entry_session"].min() for tr in planned.values())
    last = max(tr["exit_session"].max() for tr in planned.values())
    sess = sessions[(sessions >= first) & (sessions < last)]
    ex = exposure_series(planned, sess)
    active = ex["gross_w"] > 0
    gross_mult = 2.0 * ex["net_w"].abs()                      # after netting by stock (what the bot measures)
    above = gross_mult > bot_gross_cap_mult + 1e-12
    wts = pd.concat([tr["weight"] for tr in planned.values()])
    rows = [("n_sessions", len(sess)), ("first_entry", _date_str(first)), ("last_exit", _date_str(last)),
            ("share_sessions_flat", 1.0 - float(active.mean())),
            ("mean_gross_mult_when_active", float(gross_mult[active].mean())),
            ("p95_gross_mult", float(gross_mult.quantile(0.95))),
            ("max_gross_mult", float(gross_mult.max())), ("max_gross_date", _date_str(gross_mult.idxmax())),
            ("max_gross_mult_unnetted", float(2.0 * ex["gross_w"].max())),
            ("max_sum_abs_weight", float(ex["gross_w"].max())),
            ("max_abs_net_weight", float(ex["net_w"].abs().max())),
            ("bot_gross_cap_mult", bot_gross_cap_mult),
            ("n_sessions_above_bot_cap", int(above.sum())),
            ("share_sessions_above_bot_cap", float(above.mean())),
            ("n_planned_trades", int(len(wts))), ("n_long_spread_trades", int((wts > 0).sum())),
            ("n_short_spread_trades", int((wts < 0).sum()))]
    for key, tr in planned.items():
        hs = [int(sessions.searchsorted(x) - sessions.searchsorted(e)) for e, x in zip(tr["entry_session"], tr["exit_session"])]
        rows += [("hold_sessions_median_" + key, float(np.median(hs))), ("hold_sessions_max_" + key, float(max(hs)))]
    return pd.DataFrame(rows, columns=["metric", "value"])


def exposure_by_year_table(planned: dict, sessions: pd.DatetimeIndex, bot_gross_cap_mult: float) -> pd.DataFrame:
    """Per calendar year: how often the planned book was flat, its largest netted gross multiple, and how many
    sessions were above the bot's gross cap (2024 can be compared with docs/DEMO.md section 7)."""
    if not planned:
        return pd.DataFrame()
    first = min(tr["entry_session"].min() for tr in planned.values())
    last = max(tr["exit_session"].max() for tr in planned.values())
    sess = sessions[(sessions >= first) & (sessions < last)]
    ex = exposure_series(planned, sess)
    gm = 2.0 * ex["net_w"].abs()
    rows = []
    for yr in sorted(set(sess.year)):
        m = sess.year == yr
        act = (ex["gross_w"][m] > 0)
        rows.append(dict(year=int(yr), n_sessions=int(m.sum()), share_flat=1.0 - float(act.mean()),
                         max_gross_mult=float(gm[m].max()), max_gross_mult_unnetted=float(2.0 * ex["gross_w"][m].max()),
                         n_sessions_above_bot_cap=int((gm[m] > bot_gross_cap_mult + 1e-12).sum())))
    return pd.DataFrame(rows)


def regime_cost_table(planned: dict, regime: pd.DataFrame | None, sessions: pd.DatetimeIndex) -> pd.DataFrame:
    """What the safety switches cost in time and in trades: A1 (hindsight window) and R3 (real-time R1 or R2)."""
    sess = sessions[sessions >= pd.Timestamp("2016-04-28")]
    rows = []
    in_a1 = (sess >= A1_START) & (sess <= A1_END)
    rows.append(dict(rule="A1_window", scope="all_sessions", n_total=len(sess), n_blocked=int(in_a1.sum()),
                     share_blocked=float(in_a1.mean())))
    cal = None                                                  # the regime job's table is one row per CALENDAR day
    if regime is not None and {"date", "r1_closure", "r2_tsa", "r3"} <= set(regime.columns):
        cal = regime.assign(date=pd.to_datetime(regime["date"])).set_index("date")
        on_sessions = cal.reindex(sess).fillna(0)
        for col, name in (("r1_closure", "R1_closure"), ("r2_tsa", "R2_tsa"), ("r3", "R3_union")):
            on = on_sessions[col].astype(int).to_numpy() == 1
            rows.append(dict(rule=name, scope="all_sessions", n_total=len(sess), n_blocked=int(on.sum()), share_blocked=float(on.mean())))
    for key, tr in planned.items():
        n = len(tr)
        hit_a1 = ((tr["entry_session"] <= A1_END) & (tr["exit_session"] >= A1_START)).to_numpy()
        rows.append(dict(rule="A1_window", scope="planned_" + key, n_total=n, n_blocked=int(hit_a1.sum()), share_blocked=hit_a1.mean() if n else float("nan")))
        if cal is not None:
            r1_hit, r2_hit = [], []
            for e, x in zip(tr["entry_session"], tr["exit_session"]):
                span = cal.loc[(cal.index >= e) & (cal.index <= x)]
                r1_hit.append(bool((span["r1_closure"] == 1).any()))                  # R1: window overlaps the closure
                # R2: entered while DISRUPTED. An entry at the open of session e may only use the row dated
                # the calendar day before (information public that day counts from 17:00 ET, D3).
                state = cal["r2_tsa"].get(pd.Timestamp(e) - pd.Timedelta(days=1), 0)
                r2_hit.append(bool(state == 1))
            r1_hit, r2_hit = np.array(r1_hit), np.array(r2_hit)
            both = r1_hit | r2_hit
            rows.append(dict(rule="R3_union", scope="planned_" + key, n_total=n, n_blocked=int(both.sum()), share_blocked=both.mean() if n else float("nan")))
    if cal is not None and planned:                              # how many entries sit close to an R2 state change (TSA posting lag)
        changes = cal.index[cal["r2_tsa"].astype(int).diff().fillna(0) != 0]
        entries = pd.concat([tr["entry_session"] for tr in planned.values()])
        near = [bool(len(changes) and (abs((changes - e).days) <= R2_CHANGE_WINDOW_DAYS).any()) for e in entries]
        rows.append(dict(rule="R2_change_proximity", scope="planned_all", n_total=len(entries), n_blocked=int(sum(near)),
                         share_blocked=float(np.mean(near)) if len(near) else float("nan")))
    return pd.DataFrame(rows)


def regime_trades_table(planned: dict, regime: pd.DataFrame | None) -> pd.DataFrame:
    """The planned trades touched by the A1 window or by R1 / R2, one row each, so the two rules can be compared
    trade by trade (R3 is R1 or R2)."""
    cal = None
    if regime is not None and {"date", "r1_closure", "r2_tsa"} <= set(regime.columns):
        cal = regime.assign(date=pd.to_datetime(regime["date"])).set_index("date")
    first_closure_day = None                                   # the closure was announced on its first day (17:00 ET)
    if cal is not None and (cal["r1_closure"] == 1).any():
        first_closure_day = cal.index[cal["r1_closure"] == 1].min()
    rows = []
    for key, tr in planned.items():
        for _, t in tr.iterrows():
            e, x = t["entry_session"], t["exit_session"]
            hit_a1 = bool(e <= A1_END and x >= A1_START)
            hit_r1 = bool(cal is not None and (cal.loc[(cal.index >= e) & (cal.index <= x), "r1_closure"] == 1).any())
            hit_r2 = bool(cal is not None and cal["r2_tsa"].get(pd.Timestamp(e) - pd.Timedelta(days=1), 0) == 1)
            # R1 as written drops a trade whose window overlaps the closure. If the trade was entered BEFORE the closure was
            # announced, nobody could have known: dropping it is a hindsight choice, not a real-time decision.
            hindsight = bool(hit_r1 and not hit_r2 and first_closure_day is not None and e <= first_closure_day)
            if hit_a1 or hit_r1 or hit_r2:
                rows.append(dict(sleeve=key, signal_month=t.get("signal_month", ""), entry_session=_date_str(e), exit_session=_date_str(x),
                                 weight=float(t["weight"]), hit_a1=int(hit_a1), hit_r1=int(hit_r1), hit_r2=int(hit_r2),
                                 hit_r3=int(hit_r1 or hit_r2), r3_needs_hindsight=int(hindsight)))
    return pd.DataFrame(rows)


def release_timing_table(cal: pd.DataFrame | None, end) -> pd.DataFrame:
    """How late the releases come (calendar days) for the development months: the timing risk of the signals."""
    if cal is None:
        return pd.DataFrame()
    end = _dev_end(end)
    c = cal.copy()
    for col in ("opsnet_public", "ngcb_public"):
        c[col] = pd.to_datetime(c[col])
    c = c.loc[c["ngcb_public"] <= end]
    month_end = pd.PeriodIndex(c["data_month"], freq="M").to_timestamp(how="end").normalize()
    series = {"ngcb_days_after_month_end": (c["ngcb_public"] - month_end).dt.days,
              "opsnet_days_after_month_end": (c["opsnet_public"] - month_end).dt.days,
              "opsnet_to_ngcb_gap_days": (c["ngcb_public"] - c["opsnet_public"]).dt.days}
    rows = []
    for name, s in series.items():
        rows.append(dict(metric=name, n_months=len(s), min=float(s.min()), median=float(s.median()), p95=float(s.quantile(0.95)), max=float(s.max())))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------------
# 8. the two pre-registered overlays (D46), written as reference code
# --------------------------------------------------------------------------------------------
def drawdown_from_peak(daily_ret: pd.Series) -> pd.Series:
    """Equity = cumprod(1 + r) starting at 1.0; drawdown = equity / running peak - 1 (the start value is a peak),
    the same convention as src.lib.metrics.drawdown_series."""
    eq = (1.0 + daily_ret.fillna(0.0)).cumprod()
    return eq / eq.cummax().clip(lower=1.0) - 1.0


def rm1_multiplier(entry_session, daily_ret: pd.Series, threshold: float = RM1_THRESHOLD, factor: float = RM1_FACTOR) -> float:
    """RM1 size multiplier for a trade whose fill session is `entry_session`.

    Uses only returns dated BEFORE the entry session (the entry fills at that session's open, so the
    last close known is the previous one). 'More than 15 % below the running peak' is a strict test:
    a drawdown of exactly 15 % does not trigger it. New positions only: an open trade keeps its size.
    """
    past = daily_ret.loc[daily_ret.index < pd.Timestamp(entry_session)]
    if len(past) == 0:
        return 1.0
    return factor if drawdown_from_peak(past).iloc[-1] < -threshold - RM1_TOL else 1.0


def rm1_state(daily_ret: pd.Series, threshold: float = RM1_THRESHOLD) -> pd.Series:
    """True on each session where a trade entering at that session's open would be cut (state of the previous close)."""
    dd = drawdown_from_peak(daily_ret)
    return (dd < -threshold - RM1_TOL).shift(1, fill_value=False)


def rm1_fixed_point(run_book, entry_sessions: dict, threshold: float = RM1_THRESHOLD, factor: float = RM1_FACTOR):
    """Apply RM1 to a whole book. `run_book(mult)` must return the book's daily net returns when trade i is
    sized at weight_i * mult[i]; `entry_sessions` maps trade id -> entry fill session.

    The multiplier of a trade depends only on returns before its entry, which depend only on trades that
    entered earlier, so iterating 'run, recompute multipliers' reaches the exact answer after at most one
    pass per distinct entry session. Returns (multipliers, daily returns, number of passes).
    """
    ids = list(entry_sessions)
    mult = {i: 1.0 for i in ids}
    max_pass = len(set(pd.Timestamp(v) for v in entry_sessions.values())) + 1
    for n_pass in range(1, max_pass + 1):
        ret = run_book(mult)
        new = {i: rm1_multiplier(entry_sessions[i], ret, threshold, factor) for i in ids}
        if new == mult:
            return mult, ret, n_pass
        mult = new
    raise RuntimeError("RM1 did not converge; run_book must be causal (a trade's P&L may not depend on later trades)")


def rm2_blackout_sessions(release_date, sessions: pd.DatetimeIndex, before: int = RM2_BEFORE, after: int = RM2_AFTER) -> pd.DatetimeIndex:
    """Sessions on which no entry is allowed for one earnings release: `before` sessions before through `after`
    sessions after the release session. A release dated on a non-session day counts on the next session."""
    pos = sessions.searchsorted(pd.Timestamp(release_date), side="left")      # first session on or after the date
    lo, hi = max(pos - before, 0), min(pos + after, len(sessions) - 1)
    return sessions[lo:hi + 1] if pos < len(sessions) else sessions[0:0]


def rm2_blocked(entry_session, info_date, names, events: pd.DataFrame, sessions: pd.DatetimeIndex,
                assume_announced_days_before: int | None = None):
    """RM2: is an entry at `entry_session` blocked by the earnings blackout of any name in the trade?

    events: columns ticker, release_date, announce_date (the date the release date became public; NaT = unknown).
    A release counts only if its date was already public when the trade decision was taken (announce_date <=
    info_date). Unknown announce dates are ignored (strict, no look-ahead) unless `assume_announced_days_before`
    gives a proxy (announce_date = release_date minus that many calendar days; label it a proxy in the report).
    Returns (blocked, ticker, release_date) of the first blocking release, or (False, None, None).
    """
    entry_session, info_date = pd.Timestamp(entry_session), pd.Timestamp(info_date)
    for _, ev in events.loc[events["ticker"].isin(list(names))].iterrows():
        announce = pd.to_datetime(ev.get("announce_date"))
        rel = pd.Timestamp(ev["release_date"])
        if pd.isna(announce) and assume_announced_days_before is not None:
            announce = rel - pd.Timedelta(days=assume_announced_days_before)
        if pd.isna(announce) or announce > info_date:
            continue
        if entry_session in rm2_blackout_sessions(rel, sessions):
            return True, ev["ticker"], rel
    return False, None, None


def parse_edgar_filings(blocks: list, ticker: str, cik: str, start, end) -> pd.DataFrame:
    """Earnings releases from SEC EDGAR 'submissions' data: every Form 8-K that carries Item 2.02 ('Results of
    Operations and Financial Condition') accepted between start and end. `blocks` are dicts of parallel arrays
    (the 'recent' block and each older file). The release date is the New York date the filing was accepted."""
    end = _dev_end(end)
    start = pd.Timestamp(start)
    rows = []
    for b in blocks:
        for i in range(len(b.get("accessionNumber", []))):
            if b["form"][i] != "8-K" or "2.02" not in [x.strip() for x in str(b["items"][i]).split(",")]:
                continue
            acc = pd.Timestamp(b["acceptanceDateTime"][i])
            acc = acc.tz_localize("UTC") if acc.tzinfo is None else acc
            acc_et = acc.tz_convert("America/New_York")
            rel = pd.Timestamp(acc_et.date())
            if not (start <= rel <= end):
                continue
            hhmm = acc_et.hour * 60 + acc_et.minute
            timing = "before_open" if hhmm < 9 * 60 + 30 else ("after_close" if hhmm >= 16 * 60 else "intraday")
            number = b["accessionNumber"][i]
            rows.append(dict(ticker=ticker, cik=cik, release_date=rel, accepted_et=acc_et.strftime("%Y-%m-%d %H:%M"),
                             timing=timing, items=b["items"][i], accession=number, edgar_report_date=b.get("reportDate", [""] * (i + 1))[i],
                             source_url="https://www.sec.gov/Archives/edgar/data/%d/%s/%s-index.htm" % (int(cik), number.replace("-", ""), number)))
    out = pd.DataFrame(rows)
    return out.sort_values("release_date").reset_index(drop=True) if len(out) else out


def fetch_earnings_calendar(user_agent: str | None = None, start="2016-01-01", end=None, pause: float = 0.5) -> pd.DataFrame:
    """Download the four companies' EDGAR filing lists (public data, about 10 requests) and keep the earnings
    releases. Needs the network, so it runs only with --fetch-earnings. SEC asks every client to identify itself:
    set the environment variable SEC_USER_AGENT to 'your name your-email' before running."""
    end = _dev_end(end)
    ua = user_agent or os.environ.get("SEC_USER_AGENT") or "gator-quant-hacks-risk-plan (student research; set SEC_USER_AGENT)"

    def get(url):
        req = urllib.request.Request(url, headers={"User-Agent": ua})
        with urllib.request.urlopen(req, timeout=60) as resp:
            time.sleep(pause)                                  # SEC fair-access limit is 10 requests per second; stay far below
            return json.loads(resp.read().decode("utf-8"))

    frames = []
    for ticker, cik in EDGAR_CIKS.items():
        head = get("https://data.sec.gov/submissions/CIK%s.json" % cik)
        blocks = [head["filings"]["recent"]]
        for f in head["filings"].get("files", []):             # older filings sit in extra files
            if pd.Timestamp(f["filingTo"]) >= pd.Timestamp(start) and pd.Timestamp(f["filingFrom"]) <= end:
                blocks.append(get("https://data.sec.gov/submissions/" + f["name"]))
        frames.append(parse_edgar_filings(blocks, ticker, cik, start, end))
    out = pd.concat([f for f in frames if len(f)], ignore_index=True).sort_values(["release_date", "ticker"]).reset_index(drop=True)
    out["announce_date"] = pd.NaT                              # the date the release date became public: not in EDGAR (see the write-up)
    out["accessed"] = pd.Timestamp.now().strftime("%Y-%m-%d")
    return out


def reaction_session(release_date, timing, sessions: pd.DatetimeIndex):
    """The first session whose prices fully reflect a release: the release day for a release before the close or in
    the morning, the next session for a release after the close (or on a non-session day, the next session)."""
    d = pd.Timestamp(release_date)
    if len(sessions) == 0 or d < sessions[0]:                  # before the sample: no reaction can be measured
        return None
    pos = sessions.searchsorted(d, side="left")
    if pos < len(sessions) and sessions[pos] == d and str(timing) == "after_close":
        pos += 1
    return sessions[pos] if pos < len(sessions) else None


def earnings_reaction_table(events: pd.DataFrame, rets: pd.DataFrame, books: pd.DataFrame) -> pd.DataFrame:
    """Our own data on why RM2 exists: the average absolute daily return of each name (and of the unit spread) on its
    own earnings-reaction sessions versus every other session of the same sample."""
    sessions = rets.index
    rows = []
    for t in LEGS:
        ev = events.loc[events["ticker"] == t]
        react = {reaction_session(r, tm, sessions) for r, tm in zip(ev["release_date"], ev["timing"])}
        react = pd.DatetimeIndex(sorted(x for x in react if x is not None))
        is_react = sessions.isin(react)
        for label, series in ((t, rets[t]), (t + " spread", books["spread"])):
            a = series.abs()
            rows.append(dict(series=label, n_events=int(is_react.sum()), mean_abs_ret_reaction_pct=100 * float(a[is_react].mean()),
                             median_abs_ret_reaction_pct=100 * float(a[is_react].median()),
                             max_abs_ret_reaction_pct=100 * float(a[is_react].max()),
                             mean_abs_ret_other_days_pct=100 * float(a[~is_react].mean()),
                             ratio=float(a[is_react].mean() / a[~is_react].mean())))
    return pd.DataFrame(rows)


def earnings_in_hold_table(planned: dict, events: pd.DataFrame, sessions: pd.DatetimeIndex) -> pd.DataFrame:
    """RM2 only stops NEW entries. This counts how many planned trades are already open when one of the four names
    reports: the reaction session lies after the entry session and on or before the exit session."""
    reactions = []
    for t, r, tm in zip(events["ticker"], events["release_date"], events["timing"]):
        rs = reaction_session(r, tm, sessions)
        if rs is not None:
            reactions.append((t, rs))
    rows = []
    for key, tr in planned.items():
        counts, by_name = [], {t: 0 for t in LEGS}
        for entry, exit_ in zip(tr["entry_session"], tr["exit_session"]):
            hits = [t for t, rs in reactions if entry < rs <= exit_]
            counts.append(len(hits))
            for t in set(hits):
                by_name[t] += 1
        counts = np.array(counts)
        row = dict(sleeve=key, n_trades=len(tr), n_with_release_inside=int((counts > 0).sum()),
                   share_with_release_inside=float((counts > 0).mean()) if len(tr) else float("nan"),
                   mean_releases_inside=float(counts.mean()) if len(tr) else float("nan"))
        row.update({"n_trades_with_%s_release" % t.lower(): by_name[t] for t in LEGS})
        rows.append(row)
    return pd.DataFrame(rows)


def rm2_footprint_table(planned: dict, events: pd.DataFrame, sessions: pd.DatetimeIndex, leads=RM2_LEAD_DAYS) -> pd.DataFrame:
    """How many planned entries RM2 would block, by sleeve, for each assumed lead time (calendar days between the day
    the release date became public and the release itself). Entry sessions and info dates come from the trade lists."""
    rows = []
    ev = events.copy()
    ev["release_date"] = pd.to_datetime(ev["release_date"])
    ev["announce_date"] = pd.NaT
    for lead in leads:
        for key, tr in planned.items():
            info = pd.to_datetime(tr["info_ts"], utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize()
            by_ticker = {}
            n_blocked = 0
            for entry, info_date in zip(tr["entry_session"], info):
                hit, who, _ = rm2_blocked(entry, info_date, LEGS, ev, sessions, assume_announced_days_before=lead)
                n_blocked += int(hit)
                if hit:
                    by_ticker[who] = by_ticker.get(who, 0) + 1
            rows.append(dict(lead_days=lead, sleeve=key, n_planned=len(tr), n_blocked=n_blocked,
                             share_blocked=n_blocked / len(tr) if len(tr) else float("nan"),
                             first_blocker_counts="; ".join("%s=%d" % kv for kv in sorted(by_ticker.items()))))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------------
# 9. strategy-level stress tables (to run AFTER the final retrain)
# --------------------------------------------------------------------------------------------
def strategy_summary(ret: pd.Series, spy: pd.Series | None = None) -> dict:
    """Risk summary of a daily net-return series (fractions of capital): vol, drawdown, tails, beta to SPY."""
    ret = ret.dropna()
    out = {"n_days": int(len(ret)), "ann_vol": _ann_vol(ret)}
    dd = drawdown_from_peak(ret)
    out["max_drawdown"] = float(dd.min())
    trough = dd.idxmin()
    eq = (1.0 + ret).cumprod()
    out["max_drawdown_trough"] = _date_str(trough)
    out["max_drawdown_peak"] = _date_str(eq.loc[:trough].idxmax()) if eq.loc[:trough].max() >= 1.0 else "start"
    for a in ALPHAS:
        v, c = var_cvar(ret.to_numpy(), a)
        out["var%d_daily" % round(a * 100)], out["cvar%d_daily" % round(a * 100)] = v, c
    out["worst_day"], out["worst_day_date"] = float(ret.min()), _date_str(ret.idxmin())
    out["share_days_zero"] = float((ret == 0).mean())
    if spy is not None:
        both = pd.concat([ret, spy.reindex(ret.index)], axis=1).dropna()
        fit = ols(both.iloc[:, 0].to_numpy(), both.iloc[:, 1].to_numpy())
        out["beta_spy"], out["beta_spy_t"], out["corr_spy"] = fit["beta"], fit["t"], fit["corr"]
    return out


def strategy_windows(ret: pd.Series, scenarios: list, spy: pd.Series | None = None) -> pd.DataFrame:
    """Return and worst drawdown of the strategy inside each scenario window (returns dated after the entry close
    through the exit close)."""
    rows = []
    for s in scenarios:
        w = ret.loc[(ret.index > pd.Timestamp(s["entry"])) & (ret.index <= pd.Timestamp(s["exit"]))].dropna()
        row = dict(scenario=s["name"], entry_close=_date_str(s["entry"]), exit_close=_date_str(s["exit"]), n_days=len(w),
                   strategy_return_pct=100 * float((1 + w).prod() - 1) if len(w) else float("nan"),
                   strategy_max_dd_pct=100 * float(drawdown_from_peak(w).min()) if len(w) else float("nan"))
        if spy is not None:
            sw = spy.loc[(spy.index > pd.Timestamp(s["entry"])) & (spy.index <= pd.Timestamp(s["exit"]))].dropna()
            row["spy_return_pct"] = 100 * float((1 + sw).prod() - 1) if len(sw) else float("nan")
        rows.append(row)
    return pd.DataFrame(rows)


def worst_trades(trades: pd.DataFrame, k: int = 10) -> pd.DataFrame:
    """The k worst executed trades by net P&L in dollars at the base notional.
    Needs engine columns: net_ret (fraction of |weight| x base), weight, skipped_reason; optional sleeve, signal_month, d0, d1."""
    t = trades.copy()
    t = t.loc[t["skipped_reason"].fillna("") == ""] if "skipped_reason" in t.columns else t
    t["net_usd_base"] = t["net_ret"] * t["weight"].abs() * BASE_NOTIONAL
    cols = [c for c in ("sleeve", "signal_month", "d0", "d1", "weight", "gross_ret", "cost_ret", "net_ret", "net_usd_base") if c in t.columns]
    out = t.sort_values("net_usd_base").head(k)[cols].reset_index(drop=True)
    if {"d0", "d1"} <= set(out.columns):
        out["touches_a1_window"] = ((pd.to_datetime(out["d0"]) <= A1_END) & (pd.to_datetime(out["d1"]) >= A1_START)).astype(int)
    return out


def vol_target_diagnostics(daily_equal_avg: pd.Series, target: float = 0.10, lookback: int = 60, cap: float = 5.0) -> dict:
    """How hard the volatility target works: the scale applied to the equal-average sleeve return (src.lib.metrics.vol_target)."""
    from src.lib import metrics as metrics_mod
    scale = metrics_mod.vol_target(daily_equal_avg, target=target, lookback=lookback, cap=cap).dropna()
    return {"n_days": int(len(scale)), "scale_median": float(scale.median()), "scale_p95": float(scale.quantile(0.95)),
            "scale_max": float(scale.max()), "share_at_cap": float((scale >= cap - 1e-9).mean()), "cap": cap,
            "target": target, "lookback": lookback}


# --------------------------------------------------------------------------------------------
# 10. controls table (values are read from the code that enforces them)
# --------------------------------------------------------------------------------------------
def _default(func, name):
    return inspect.signature(func).parameters[name].default


def controls_table() -> pd.DataFrame:
    """One row per risk control: where it is enforced and whether it is enforced today. Parameter values come from
    the code itself where the code exists, so this table cannot drift from the implementation."""
    rows = []

    def add(cid, area, control, param, value, source, where, status, note=""):
        rows.append(dict(id=cid, area=area, control=control, parameter=param, value=value, source=source,
                         enforced_in=where, status=status, note=note))

    try:
        from src.lib import signals
        z_cap = _default(signals.size_from_z, "cap")
    except Exception as exc:                                    # module mid-edit: say so instead of failing
        z_cap = "unavailable (%s)" % type(exc).__name__
    add("S1", "sizing", "weight = z capped", "cap", z_cap, "D6", "src/lib/signals.py, sleeves", "in backtest")
    try:
        from src.lib import engine
        base = _default(engine.run_trades, "base_notional")
    except Exception as exc:
        base = "unavailable (%s)" % type(exc).__name__
    add("S2", "sizing", "base notional per side at weight 1", "base_notional_usd", base, "D6", "src/lib/engine.py", "in backtest")
    add("H1", "hedge", "dollar-neutral long %s / short %s" % ("+".join(BASKET), "+".join(HEDGE)), "hedge_mode", "dollar", "HANDOFF, D10", "LegSpec", "in backtest")
    add("H2", "hedge", "robustness hedge %s, beta-neutral" % SPY, "lookback_sessions", ROLL_WINDOW, "HANDOFF", "LegSpec hedge_mode='beta'", "variant")
    try:
        from src.lib import costs
        f = costs.CostModel.__dataclass_fields__
        for cid, p, label in (("C1", "fee_bps", "commission per side (bps)"), ("C2", "default_half_spread_bps", "default half-spread (bps)"),
                              ("C3", "impact_k", "square-root impact constant"), ("C4", "borrow_annual", "borrow cost on shorts (per year)")):
            add(cid, "costs", label, p, f[p].default, "D7, ENGINE_SPEC", "src/lib/costs.py", "in backtest")
    except Exception as exc:
        add("C0", "costs", "cost model", "n/a", "unavailable (%s)" % type(exc).__name__, "ENGINE_SPEC", "src/lib/costs.py", "in backtest")
    try:
        from src.lib import metrics
        for p in ("target", "lookback", "cap"):
            add("V-" + p, "leverage", "volatility target: " + p, p, _default(metrics.vol_target, p), "D29", "src/lib/metrics.py vol_target",
                "in backtest", "scale uses returns up to t-1 only" if p == "lookback" else "")
    except Exception as exc:
        add("V0", "leverage", "volatility target", "n/a", "unavailable (%s)" % type(exc).__name__, "D29", "src/lib/metrics.py", "in backtest")
    add("R0", "regime", "development boundary", "DEV_END", DEV_END, "D20", "config, engine", "in backtest")
    add("R1", "regime", "A1 window: no trade touching the window", "window", "%s..%s" % (_date_str(A1_START), _date_str(A1_END)), "D32, D43", "sleeve filter", "variant")
    try:                                                         # the regime job's own constants (D38)
        from src import step0x_regime as regime_mod
        onset, recover = regime_mod.ONSET_FRAC, regime_mod.RECOVER_FRAC
        add("R2", "regime", "R3 = Nevada closure OR air-travel disruption", "R2 onset / recovery",
            "%.2f / %.2f of the frozen baseline" % (onset, recover), "D38", "src/step0x_regime.py, data/regime", "variant")
    except Exception as exc:
        add("R2", "regime", "R3 = Nevada closure OR air-travel disruption", "R2 onset / recovery",
            "unavailable (%s); D38 says 0.50 / 0.85" % type(exc).__name__, "D38", "src/step0x_regime.py", "variant")
    add("L1", "liquidity", "participation cap in the execution-realism variant", "max share of bar volume", "10% (5% and 20% sensitivity)", "ANALYSIS_PLAN", "Step 3/4 variant", "variant")
    add("O1", "overlay", "RM1 drawdown circuit breaker", "threshold / size factor", "%.0f%% below peak / %.0f%%" % (100 * RM1_THRESHOLD, 100 * RM1_FACTOR), "D46", "final retrain (spec in this file)", "pre-registered, not yet run")
    add("O1s", "overlay", "RM1 sensitivity thresholds", "thresholds", "/".join("%.0f%%" % (100 * t) for t in RM1_SENSITIVITY), "D46", "final retrain", "pre-registered, not yet run")
    add("O2", "overlay", "RM2 earnings blackout", "sessions before / after the release", "%d / %d" % (RM2_BEFORE, RM2_AFTER), "D46", "final retrain (spec in this file)", "pre-registered, not yet run")
    try:
        from src.lib import ledger
        lim = ledger.RiskLimits
        add("B1", "bot", "max gross exposure", "x base notional", lim.__dataclass_fields__["max_gross_exposure_mult"].default, "ENGINE_SPEC addendum", "src/bot (paper_broker)", "enforced in paper mode")
        add("B2", "bot", "per-name cap", "x base notional", lim.__dataclass_fields__["per_name_cap_mult"].default, "ENGINE_SPEC addendum", "src/bot (paper_broker)", "enforced in paper mode")
        add("B3", "bot", "stale-data entry block", "sessions", lim.__dataclass_fields__["max_data_staleness_days"].default, "ENGINE_SPEC addendum", "src/bot (paper_broker)", "enforced in paper mode")
        add("B4", "bot", "daily loss kill switch", "x base notional", lim.__dataclass_fields__["daily_loss_kill_mult"].default, "ENGINE_SPEC addendum", "src/lib/ledger.py", "NOT enforced (placeholder)")
    except Exception as exc:
        add("B0", "bot", "bot risk limits", "n/a", "unavailable (%s)" % type(exc).__name__, "ENGINE_SPEC addendum", "src/lib/ledger.py", "unknown")
    add("X1", "execution", "trade whose legs cannot all fill in the same session with the same source is skipped", "skipped_reason", "leg_fill_mismatch", "D19, D28", "src/lib/engine.py", "in backtest")
    add("X2", "execution", "trade with a missing price is skipped, not fatal; if one stock stops trading, the whole trade closes at its last close", "skipped_reason", "missing_price_data / exit_beyond_data", "D35", "src/lib/engine.py", "in backtest")
    add("P1", "process", "holdout runs once, after all training", "RUN_HOLDOUT", "locked", "D44", "src/config.py allow_holdout()", "enforced in code")
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------------
# 11. note keys (the numbers the short note and the long write-up quote)
# --------------------------------------------------------------------------------------------
FORMATS = {"beta": "{:.2f}", "corr": "{:.2f}", "pct1": "{:.1f}%", "pct0": "{:.0f}%", "usd": "${:,.0f}",
           "mult": "{:.1f}x", "int": "{:,.0f}", "str": "{}", "num2": "{:.2f}", "frac_pct1": "{:.1f}%"}
# the same kinds as formats of the quant note builder (src/build_note.py): {{risk.<key>.value|<fmt>}}
NOTE_FORMATS = {"beta": "f2", "corr": "f2", "num2": "f2", "pct1": "pp1", "pct0": "pp0", "frac_pct1": "pct1",
                "usd": "usd0", "mult": "x1", "int": "int", "str": "str"}


def _fmt(kind: str, value) -> str:
    if isinstance(value, str):
        return value
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "n/a"
    if kind == "frac_pct1":                                     # fraction -> percent
        value = 100 * value
    text = FORMATS[kind].format(value)
    digits = re.sub(r"[^0-9.]", "", text)
    if text.startswith("-") and digits and float(digits) == 0.0:
        text = text[1:]                                        # "-0.00" would look odd: show "0.00"
    return text


def _metric(df: pd.DataFrame, metric: str):
    hit = df.loc[df["metric"] == metric, "value"]
    return hit.iloc[0] if len(hit) else float("nan")


def _num(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def build_keys(tables: dict) -> pd.DataFrame:
    """Flat table key, value, text, kind, description, source_table for every number the notes quote."""
    rows = []

    def add(key, value, kind, desc, src):
        if isinstance(value, (np.floating, np.integer)):
            value = float(value)
        rows.append(dict(key=key, value=value, text=_fmt(kind, value), fmt=NOTE_FORMATS[kind], kind=kind,
                         description=desc, source_table=src))

    def metrics(df, specs, src, prefix=""):                     # (metric, kind, description) rows of a metric/value table
        for key, kind, desc in specs:
            add(prefix + key, _num(_metric(df, key)), kind, desc, src)

    bt = tables.get("risk_leg_betas")
    if bt is not None:
        full = bt.loc[bt["period"] == "full"].set_index("series")
        for name in ("MGM", "WYNN", "RRR", "BYD", "basket", "hedge", "spread"):
            add("beta_" + name.lower(), full.loc[name, "beta_spy"], "beta", "beta to SPY, %s, full common sample" % name, "risk_leg_betas")
        for per in ("pre_covid", "covid_window", "post_covid"):
            add("beta_spread_" + per, bt.loc[(bt["period"] == per) & (bt["series"] == "spread"), "beta_spy"].iloc[0], "beta",
                "beta of the unit spread to SPY, %s" % per, "risk_leg_betas")
        add("beta_spread_t", full.loc["spread", "t"], "num2", "robust t-statistic of the spread beta", "risk_leg_betas")
        for name in ("MGM", "WYNN", "RRR", "BYD"):
            add("vol_ann_" + name.lower(), 100 * full.loc[name, "vol_ann"], "pct0", "annualised volatility of " + name, "risk_leg_betas")
    rb = tables.get("risk_rolling_beta")
    if rb is not None:
        r = rb.loc[(rb["series"] == "spread") & (rb["scope"].astype(str) == "overall")].iloc[0]
        for col in ("min", "p05", "p95", "max"):
            add("rolling_beta_spread_" + col, r[col], "beta", "252-session lagged beta of the spread to SPY, %s" % col, "risk_rolling_beta")
    co = tables.get("risk_correlations")
    if co is not None:
        f = co.loc[co["period"] == "full"].set_index(["a", "b"])["corr"]
        for a, b, key, desc in (("MGM", "WYNN", "corr_mgm_wynn", "MGM / WYNN"), ("RRR", "BYD", "corr_rrr_byd", "RRR / BYD"),
                                ("basket", "hedge", "corr_basket_hedge", "the two books"), ("SPY", "spread", "corr_spread_spy", "the unit spread and SPY")):
            add(key, f[(a, b)], "corr", "correlation of daily returns, " + desc, "risk_correlations")
    ss = tables.get("risk_spread_summary")
    if ss is not None:
        metrics(ss, (("vol_ann_spread", "frac_pct1", "annualised volatility of the unit spread"),
                     ("vol_ann_basket", "frac_pct1", "annualised volatility of the unhedged basket"),
                     ("var_removed_by_hedge", "frac_pct1", "share of the basket variance removed by the dollar-neutral hedge"),
                     ("vol_ann_spread_spyhedge", "frac_pct1", "annualised volatility of the SPY beta-hedged alternative"),
                     ("ratio_vol_spyhedge_to_dollar_neutral", "num2", "SPY-hedge volatility / dollar-neutral spread volatility, same sessions"),
                     ("min_var_hedge_ratio", "num2", "minimum-variance hedge notional per $1 of basket (in-sample)"),
                     ("vol_ann_spread_minvar", "frac_pct1", "spread volatility at the in-sample minimum-variance ratio"),
                     ("beta_spread_spy_down_days", "beta", "spread beta to SPY on SPY-down days"),
                     ("beta_spread_spy_up_days", "beta", "spread beta to SPY on SPY-up days"),
                     ("excess_kurtosis_spread", "num2", "excess kurtosis of the daily spread"),
                     ("vol_ann_spread_covid_window", "frac_pct1", "spread volatility inside the A1 window"),
                     ("vol_ann_spread_ex_covid", "frac_pct1", "spread volatility outside the A1 window"),
                     ("worst_day_long_spread_pct", "pct1", "worst one-day P&L of the long spread, % of one side"),
                     ("worst_day_short_spread_pct", "pct1", "worst one-day P&L of the short spread, % of one side"),
                     ("cvar95_1d_long_spread_pct", "pct1", "1-day CVaR 95 of the long spread (loss, % of one side)"),
                     ("cvar95_1d_short_spread_pct", "pct1", "1-day CVaR 95 of the short spread"),
                     ("n_obs", "int", "daily observations in the common sample"),
                     ("skew_spread", "num2", "skewness of the daily unit spread")), "risk_spread_summary")
        for key, desc in (("first_date", "first return date of the common sample"), ("last_date", "last return date of the common sample"),
                          ("worst_day_long_spread_date", "date of the worst long-spread day"), ("worst_day_short_spread_date", "date of the worst short-spread day"),
                          ("worst_day_byd_date", "date of the worst BYD day"), ("best_day_rrr_date", "date of the best RRR day")):
            add(key, str(_metric(ss, key)), "str", desc, "risk_spread_summary")
    wd = tables.get("risk_worst_days")
    if wd is not None and len(wd):
        for side, tag in (("long_spread", "long"), ("short_spread", "short")):
            r = wd.loc[(wd["side"] == side) & (wd["rank"] == 1)].iloc[0]
            for col in ("basket_pct", "hedge_pct"):
                add("worst_%s_day_%s" % (tag, col), r[col], "pct1", "%s on the worst %s-spread day" % (col.replace("_pct", ""), tag), "risk_worst_days")
        r = wd.loc[(wd["side"] == "short_spread") & (wd["rank"] == 1)].iloc[0]
        add("worst_short_day_wynn_pct", r["wynn_pct"], "pct1", "WYNN return on the worst short-spread day", "risk_worst_days")
        r = wd.loc[(wd["side"] == "long_spread") & (wd["rank"] == 1)].iloc[0]
        add("worst_long_day_rrr_pct", r["rrr_pct"], "pct1", "RRR return on the worst long-spread day", "risk_worst_days")
        add("worst_long_day_byd_pct", r["byd_pct"], "pct1", "BYD return on the worst long-spread day", "risk_worst_days")
        add("worst_long_day_mgm_pct", r["mgm_pct"], "pct1", "MGM return on the worst long-spread day", "risk_worst_days")
        add("worst_long_day_wynn_pct", r["wynn_pct"], "pct1", "WYNN return on the worst long-spread day", "risk_worst_days")
        b = wd.loc[(wd["side"] == "short_spread") & (wd["date"] == "2024-04-26")]
        if len(b):
            for col in ("byd_pct", "rrr_pct"):
                add("boyd_day_%s" % col, b.iloc[0][col], "pct1", "%s on 2024-04-26" % col.replace("_pct", "").upper(), "risk_worst_days")
    ht = tables.get("risk_horizon_tail")
    if ht is not None:
        for h in (5, 20):
            for side in ("long_spread", "short_spread"):
                for sample, tag in (("full", ""), ("ex_covid", "_excovid")):
                    r = ht.loc[(ht["sample"] == sample) & (ht["horizon_sessions"] == h) & (ht["side"] == side)]
                    if len(r):
                        r = r.iloc[0]
                        add("cvar95_%dd_%s%s_pct" % (h, side, tag), r["cvar95_pct"], "pct1",
                            "CVaR 95 of the %d-session %s (loss, %% of one side), %s sample" % (h, side, sample), "risk_horizon_tail")
                        add("cvar95_%dd_%s%s_usd_base" % (h, side, tag), r["cvar95_usd_base"], "usd",
                            "same, dollars at $1M per side, %s sample" % sample, "risk_horizon_tail")
    sc = tables.get("risk_stress_scenarios")
    if sc is not None:
        for _, r in sc.iterrows():
            n = r["scenario"]
            for col, nm, desc in (("long_spread_pct", "long", "long-spread P&L"), ("short_spread_pct", "short", "short-spread P&L"),
                                  ("spy_pct", "spy", "SPY return"), ("worst_path_long_pct", "worst_path_long", "worst point of the long-spread P&L"),
                                  ("worst_path_short_pct", "worst_path_short", "worst point of the short-spread P&L")):
                add("stress_%s_%s_pct" % (n, nm), r[col], "pct1", "%s in %s" % (desc, n), "risk_stress_scenarios")
            add("stress_%s_entry" % n, str(r["entry_close"]), "str", "entry close of " + n, "risk_stress_scenarios")
            add("stress_%s_exit" % n, str(r["exit_close"]), "str", "exit close of " + n, "risk_stress_scenarios")
            add("stress_%s_sessions" % n, float(r["sessions"]), "int", "sessions in " + n, "risk_stress_scenarios")
    dv = tables.get("risk_dividends")
    if dv is not None:
        r = dv.set_index("ticker")
        add("rrr_max_dividend_yield_pct", r.loc["RRR", "max_yield_pct"], "pct1", "largest RRR dividend as % of the previous close", "risk_dividends")
        add("rrr_n_special_dividends", float(r.loc["RRR", "n_ge_1pct"]), "int", "RRR dividends of 1 % or more of price", "risk_dividends")
        add("rrr_max_dividend_date", str(r.loc["RRR", "max_yield_date"]), "str", "ex-date of that dividend", "risk_dividends")
        add("rrr_avg_annual_yield_pct", r.loc["RRR", "avg_annual_yield_pct"], "pct1", "RRR average dividend yield per year", "risk_dividends")
    bd = tables.get("risk_borrow_drag")
    if bd is not None and len(bd):
        for sleeve in PRIMARY_SLEEVES:
            for rate, tag in ((0.005, "assumed"), (0.05, "5pct"), (0.25, "25pct")):
                r = bd.loc[(bd["sleeve"] == sleeve) & np.isclose(bd["borrow_rate_per_year"], rate)]
                if len(r):
                    add("borrow_drag_%s_%s_bps" % (sleeve, tag), r["drag_mean_bps"].iloc[0], "num2",
                        "mean borrow drag per %s trade at %.1f %%/yr (bps of one side)" % (sleeve, 100 * rate), "risk_borrow_drag")
                    if tag == "assumed":
                        add("hold_cal_days_mean_" + sleeve, r["mean_hold_days"].iloc[0], "num2", "mean planned hold of %s trades, calendar days" % sleeve, "risk_borrow_drag")
                        add("hold_cal_days_max_" + sleeve, r["max_hold_days"].iloc[0], "int", "longest planned hold of %s trades, calendar days" % sleeve, "risk_borrow_drag")
                        add("n_trades_" + sleeve, r["n_trades"].iloc[0], "int", "planned %s trades" % sleeve, "risk_borrow_drag")
    dd = tables.get("risk_dividend_drag")
    if dd is not None and len(dd):
        for _, r in dd.iterrows():
            add("div_paid_mean_bps_" + r["sleeve"], r["mean_paid_bps"], "num2", "mean dividend paid by the short legs per %s trade, bps of one side" % r["sleeve"], "risk_dividend_drag")
            add("div_paid_trades_" + r["sleeve"], float(r["n_paid_on_short"]), "int", "%s trades that paid at least one dividend on a short leg" % r["sleeve"], "risk_dividend_drag")
            add("div_paid_max_bps_" + r["sleeve"], r["max_paid_bps"], "num2", "largest dividend paid by the short legs in one %s trade, bps of one side" % r["sleeve"], "risk_dividend_drag")
            add("div_received_mean_bps_" + r["sleeve"], r["mean_received_bps"], "num2", "mean dividend received by the long legs per %s trade, bps of one side" % r["sleeve"], "risk_dividend_drag")
        add("div_paid_total_usd_base", float(dd["total_paid_usd_base"].sum()), "usd", "dividends paid by short legs, all planned primary trades, $ at base", "risk_dividend_drag")
        add("div_net_total_usd_base", float((dd["total_received_usd_base"] - dd["total_paid_usd_base"]).sum()), "usd", "dividends received minus paid, all planned primary trades, $ at base", "risk_dividend_drag")
    ad = tables.get("risk_position_adv")
    if ad is not None:
        r = ad.set_index("ticker")
        for t in ("RRR", "BYD", "MGM", "WYNN"):
            add(t.lower() + "_adv_median_usd", r.loc[t, "adv60_median_usd"], "usd", "median 60-session dollar volume of " + t, "risk_position_adv")
            add(t.lower() + "_pct_adv_w2", r.loc[t, "pct_of_adv_median_w2"], "pct1", t + " position at the z cap, % of median daily dollar volume", "risk_position_adv")
            add(t.lower() + "_pct_adv_book_max", r.loc[t, "pct_of_adv_median_book_max"], "pct1", t + " position at the largest netted book, % of median daily dollar volume", "risk_position_adv")
            add(t.lower() + "_pct_adv_p05_w2", r.loc[t, "pct_of_adv_p05_w2"], "pct1", t + " position at the z cap, % of the 5th-percentile daily dollar volume", "risk_position_adv")
    pe = tables.get("risk_planned_exposure")
    if pe is not None and len(pe):
        metrics(pe, (("max_gross_mult", "mult", "peak gross exposure of the planned book after netting by stock, x base notional"),
                     ("max_gross_mult_unnetted", "mult", "peak gross exposure with no netting between trades, x base notional"),
                     ("share_sessions_above_bot_cap", "frac_pct1", "share of sessions with planned gross exposure above the bot cap"),
                     ("n_sessions_above_bot_cap", "int", "sessions with planned gross exposure above the bot cap"),
                     ("share_sessions_flat", "frac_pct1", "share of sessions with no position"),
                     ("mean_gross_mult_when_active", "mult", "mean gross multiple while a position is open"),
                     ("max_abs_net_weight", "num2", "largest net spread weight held at once"),
                     ("bot_gross_cap_mult", "mult", "bot gross exposure cap, x base notional"),
                     ("n_planned_trades", "int", "planned primary-spec trades (development sample)"),
                     ("hold_sessions_max_A", "int", "longest planned Sleeve A hold, sessions"),
                     ("hold_sessions_median_A", "int", "median planned Sleeve A hold, sessions"),
                     ("hold_sessions_max_B_live", "int", "longest planned Sleeve B hold, sessions"),
                     ("hold_sessions_max_C20", "int", "longest planned Sleeve C hold, sessions")), "risk_planned_exposure", prefix="planned_")
    if pe is not None and len(pe):
        holds = [_num(_metric(pe, "hold_sessions_max_" + k)) for k in PRIMARY_SLEEVES]
        holds = [h for h in holds if np.isfinite(h)]
        if holds:
            add("time_stop_sessions", float(math.ceil(1.5 * max(holds))), "int",
                "live-operation time stop = 1.5 x the longest planned hold (rounded up), sessions; NOT backtested", "risk_planned_exposure")
    ey = tables.get("risk_exposure_by_year")
    if ey is not None and len(ey):
        r = ey.loc[ey["year"] == 2024]
        if len(r):
            add("planned_2024_sessions_above_bot_cap", float(r["n_sessions_above_bot_cap"].iloc[0]), "int", "2024 sessions with planned gross exposure above the bot cap", "risk_exposure_by_year")
    rg = tables.get("risk_regime_cost")
    if rg is not None and len(rg):
        for rule, key, desc in (("A1_window", "a1_share_sessions_blocked", "share of sessions inside the A1 window"),
                                ("R3_union", "r3_share_sessions_blocked", "share of sessions in the R3 state (R1 or R2)"),
                                ("R1_closure", "r1_share_sessions_blocked", "share of sessions inside the Nevada closure"),
                                ("R2_tsa", "r2_share_sessions_blocked", "share of sessions in the TSA-disruption state")):
            sub = rg.loc[(rg["rule"] == rule) & (rg["scope"] == "all_sessions")]
            if len(sub):
                add(key, sub["share_blocked"].iloc[0], "frac_pct1", desc, "risk_regime_cost")
        near = rg.loc[rg["rule"] == "R2_change_proximity"]
        if len(near):
            add("r2_entries_near_change", float(near["n_blocked"].iloc[0]), "int", "planned entries within the TSA-lag window of an R2 onset or recovery", "risk_regime_cost")
            add("r2_change_window_days", float(R2_CHANGE_WINDOW_DAYS), "int", "calendar days around an R2 state change counted as 'close'", "risk_regime_cost")
        for rule, tag in (("A1_window", "a1"), ("R3_union", "r3")):
            sub = rg.loc[(rg["rule"] == rule) & rg["scope"].str.startswith("planned_") & (rg["scope"] != "planned_all")]
            if len(sub):
                add("%s_planned_trades_blocked" % tag, float(sub["n_blocked"].sum()), "int", "planned primary trades blocked by %s" % rule, "risk_regime_cost")
                add("%s_planned_trades_total" % tag, float(sub["n_total"].sum()), "int", "planned primary trades in total", "risk_regime_cost")
    sr = tables.get("risk_short_sale_rule")
    if sr is not None and len(sr):
        a = sr.loc[sr["scope"] == "all_sessions"].set_index("item")
        for t in LEGS:
            add("ssr_trigger_days_" + t.lower(), a.loc[t, "n_trigger_days"], "int", "sessions in which %s traded 10 %% or more below the previous close" % t, "risk_short_sale_rule")
        add("ssr_trigger_days_all", float(a["n_trigger_days"].sum()), "int", "name-sessions of Rule 201 triggers, four names", "risk_short_sale_rule")
        pl = sr.loc[sr["scope"] == "planned_entries"]
        if len(pl):
            add("ssr_planned_entries_hit", float(pl["n_flagged"].sum()), "int", "planned entries with a short leg under Rule 201 at the open", "risk_short_sale_rule")
            add("ssr_planned_entries_total", float(pl["n_total"].sum()), "int", "planned entries", "risk_short_sale_rule")
    fp = tables.get("risk_rm2_footprint")
    if fp is not None and len(fp):
        for lead in sorted(fp["lead_days"].unique()):
            sub = fp.loc[fp["lead_days"] == lead]
            add("rm2_blocked_share_lead%d" % lead, sub["n_blocked"].sum() / sub["n_planned"].sum(), "frac_pct1",
                "share of planned primary entries blocked by RM2 if release dates are public %d days ahead" % lead, "risk_rm2_footprint")
            add("rm2_blocked_n_lead%d" % lead, float(sub["n_blocked"].sum()), "int", "planned primary entries blocked by RM2, lead %d days" % lead, "risk_rm2_footprint")
        for _, r in fp.loc[fp["lead_days"] == 7].iterrows():
            add("rm2_blocked_share_%s_lead7" % r["sleeve"], r["share_blocked"], "frac_pct1", "share of %s entries blocked by RM2, lead 7 days" % r["sleeve"], "risk_rm2_footprint")
            counts = dict(kv.split("=") for kv in str(r["first_blocker_counts"]).split("; ") if "=" in kv)
            for who in ("BYD",):
                add("rm2_%s_lead7_%s_n" % (r["sleeve"], who.lower()), float(counts.get(who, 0)), "int",
                    "%s entries whose earliest blocking release is %s's, lead 7 days" % (r["sleeve"], who), "risk_rm2_footprint")
            add("rm2_%s_lead7_n" % r["sleeve"], float(r["n_blocked"]), "int", "%s entries blocked by RM2, lead 7 days" % r["sleeve"], "risk_rm2_footprint")
    er = tables.get("risk_earnings_reaction")
    if er is not None and len(er):
        e = er.set_index("series")
        for t in LEGS:
            add("earn_reaction_ratio_" + t.lower(), e.loc[t, "ratio"], "mult", "mean |return| on %s earnings-reaction sessions / on other sessions" % t, "risk_earnings_reaction")
            add("earn_reaction_mean_abs_" + t.lower(), e.loc[t, "mean_abs_ret_reaction_pct"], "pct1", "mean |return| of %s on its earnings-reaction sessions" % t, "risk_earnings_reaction")
        add("earn_reaction_ratio_byd_spread", e.loc["BYD spread", "ratio"], "mult", "same ratio for the unit spread on BYD reaction sessions", "risk_earnings_reaction")
        add("earn_n_events_total", float(sum(e.loc[t, "n_events"] for t in LEGS)), "int", "earnings-reaction sessions of the four names inside the common sample", "risk_earnings_reaction")
    eh = tables.get("risk_earnings_in_hold")
    if eh is not None and len(eh):
        for _, r in eh.iterrows():
            add("earn_in_hold_share_" + r["sleeve"], r["share_with_release_inside"], "frac_pct1", "share of %s trades open when one of the four names reports" % r["sleeve"], "risk_earnings_in_hold")
        add("earn_in_hold_share_all", float(eh["n_with_release_inside"].sum() / eh["n_trades"].sum()), "frac_pct1", "share of all planned trades open when one of the four names reports", "risk_earnings_in_hold")
    rtr = tables.get("risk_regime_trades")
    if rtr is not None and len(rtr):
        only_a1 = rtr.loc[(rtr["hit_a1"] == 1) & (rtr["hit_r3"] == 0)]
        if len(only_a1):
            add("a1_only_trades_n", float(len(only_a1)), "int", "planned trades dropped by A1 but not by R3", "risk_regime_trades")
            add("a1_only_last_exit", str(only_a1["exit_session"].max()), "str", "latest exit date among the trades only A1 drops", "risk_regime_trades")
            add("a1_only_first_exit", str(only_a1["exit_session"].min()), "str", "earliest exit date among the trades only A1 drops", "risk_regime_trades")
        add("r3_hindsight_trades_n", float(rtr["r3_needs_hindsight"].sum()), "int", "trades R3 drops only because they overlap a closure announced after their entry", "risk_regime_trades")
        add("r3_realtime_trades_n", float(((rtr["hit_r3"] == 1) & (rtr["r3_needs_hindsight"] == 0)).sum()), "int", "trades R3 drops by a rule that was knowable at their entry", "risk_regime_trades")
    ey = tables.get("risk_exposure_by_year")
    if ey is not None and len(ey):
        for yr in (2020, 2021, 2022):
            r = ey.loc[ey["year"] == yr]
            if len(r):
                add("planned_flat_share_%d" % yr, r["share_flat"].iloc[0], "frac_pct1", "share of %d sessions with no planned position" % yr, "risk_exposure_by_year")
    rt = tables.get("risk_release_timing")
    if rt is not None and len(rt):
        r = rt.set_index("metric")
        for key, metric, col, desc in (("ngcb_lag_max_days", "ngcb_days_after_month_end", "max", "latest NGCB release, days after month end (development months)"),
                                       ("ngcb_lag_min_days", "ngcb_days_after_month_end", "min", "earliest NGCB release, days after month end"),
                                       ("ngcb_lag_median_days", "ngcb_days_after_month_end", "median", "median NGCB release lag, days after month end"),
                                       ("opsnet_to_ngcb_gap_max_days", "opsnet_to_ngcb_gap_days", "max", "longest gap OPSNET public to NGCB public, days"),
                                       ("opsnet_to_ngcb_gap_min_days", "opsnet_to_ngcb_gap_days", "min", "shortest gap OPSNET public to NGCB public, days"),
                                       ("opsnet_to_ngcb_gap_median_days", "opsnet_to_ngcb_gap_days", "median", "median gap OPSNET public to NGCB public, days")):
            add(key, r.loc[metric, col], "int", desc, "risk_release_timing")
    ct = tables.get("risk_controls")
    if ct is not None and len(ct):
        by_id = ct.set_index("id")["value"]
        for cid, key, kind, desc in (("B1", "bot_gross_cap_mult", "mult", "bot cap on gross exposure, x base notional"),
                                     ("B2", "bot_per_name_cap_mult", "mult", "bot cap on one name, x base notional"),
                                     ("B3", "bot_stale_sessions", "int", "sessions without a close before the bot blocks new entries"),
                                     ("B4", "bot_daily_loss_kill_mult", "num2", "daily loss kill-switch level, x base notional (NOT enforced)"),
                                     ("V-cap", "vol_scale_cap", "mult", "cap on the volatility-target scale factor")):
            if cid in by_id.index:
                add(key, _num(by_id.loc[cid]), kind, desc, "risk_controls")
                if cid == "B4":
                    add("bot_daily_loss_kill_pct", abs(_num(by_id.loc[cid])), "frac_pct1", "daily loss kill-switch level as a share of base notional (NOT enforced)", "risk_controls")
    return pd.DataFrame(rows)


def write_keys(tables_dir: Path, new_keys: pd.DataFrame, replace_prefix: str | None = None) -> pd.DataFrame:
    """Merge `new_keys` into risk_note_keys.csv. Price-only keys and strategy keys (strat_*) live in the same file;
    each run replaces its own group and keeps the other."""
    path = Path(tables_dir) / KEYS_CSV
    old = _safe_read(path, dtype=str, keep_default_na=False)       # text as written: "1.60" must not become 1.6
    if old is not None and len(old):
        is_strat = old["key"].astype(str).str.startswith("strat_")
        keep = old.loc[~is_strat] if replace_prefix == "strat_" else old.loc[is_strat]
        merged = pd.concat([keep, new_keys], ignore_index=True)
    else:
        merged = new_keys
    merged = merged.drop_duplicates("key", keep="last")
    merged.to_csv(path, index=False)
    return merged


# --------------------------------------------------------------------------------------------
# 12. keeping the long write-up in step with the tables
# --------------------------------------------------------------------------------------------
TAG = re.compile(r"<!--k:([A-Za-z0-9_]+)-->(.*?)<!--/k-->", re.S)


def refresh_tagged_numbers(text: str, keys: pd.DataFrame) -> tuple:
    """Replace the value inside every <!--k:key-->value<!--/k--> tag with the key table's text. Returns (new text, missing keys)."""
    lookup = dict(zip(keys["key"].astype(str), keys["text"].astype(str)))
    missing = []

    def sub(m):
        k = m.group(1)
        if k not in lookup:
            missing.append(k)
            return m.group(0)
        return "<!--k:%s-->%s<!--/k-->" % (k, lookup[k])

    return TAG.sub(sub, text), missing


# --------------------------------------------------------------------------------------------
# 13. putting it together
# --------------------------------------------------------------------------------------------
def build_all(daily=None, actions=None, events=None, planned=None, regime=None, release_cal=None, earnings=None, end=None) -> dict:
    """All price-only tables as DataFrames (nothing is written). Every input can be injected; a missing optional
    input just removes the tables that need it."""
    end = _dev_end(end)
    px = load_prices(daily, end)
    adj = px["adj_close"]
    rets = common_returns(adj)
    books = make_books(rets)
    sessions = adj[SPY].dropna().index
    tabs = {"risk_leg_betas": beta_table(rets, books), "risk_correlations": corr_table(rets, books),
            "risk_rolling_beta": rolling_beta_table(rets, books), "risk_spread_summary": spread_summary_table(rets, books, adj),
            "risk_horizon_tail": horizon_tail_table(adj)}
    tabs["risk_stress_scenarios"] = scenario_table(adj, build_scenarios(adj, events))
    tabs["risk_worst_days"] = worst_days_table(rets, books, events)
    if earnings is not None and len(earnings):
        tabs["risk_earnings_reaction"] = earnings_reaction_table(earnings, rets, books)
    if actions is not None:
        tabs["risk_dividends"] = dividend_table(actions, px["close"], end)
    if "low" in px and "open" in px:
        tabs["risk_short_sale_rule"] = ssr_table(px, planned)
    if planned:
        tabs["risk_planned_exposure"] = planned_exposure_table(planned, sessions, _bot_cap())
        tabs["risk_exposure_by_year"] = exposure_by_year_table(planned, sessions, _bot_cap())
        if actions is not None:
            tabs["risk_borrow_drag"], tabs["risk_dividend_drag"] = borrow_dividend_tables(planned, actions, px["close"])
        tabs["risk_regime_cost"] = regime_cost_table(planned, regime, sessions)
        tabs["risk_regime_trades"] = regime_trades_table(planned, regime)
        if earnings is not None and len(earnings):
            tabs["risk_rm2_footprint"] = rm2_footprint_table(planned, earnings, sessions)
            tabs["risk_earnings_in_hold"] = earnings_in_hold_table(planned, earnings, sessions)
    if "dollar_volume" in px:
        max_net = _num(_metric(tabs["risk_planned_exposure"], "max_abs_net_weight")) if "risk_planned_exposure" in tabs else Z_CAP
        tabs["risk_position_adv"] = adv_table(px["dollar_volume"].loc[rets.index[0] - pd.Timedelta(days=400):],
                                              max_net if np.isfinite(max_net) else Z_CAP, _bot_name_cap())
    if release_cal is not None:
        tabs["risk_release_timing"] = release_timing_table(release_cal, end)
    tabs["risk_controls"] = controls_table()
    tabs["risk_note_keys"] = build_keys(tabs)
    return tabs


def _bot_cap() -> float:
    try:
        from src.lib import ledger
        return float(ledger.RiskLimits.__dataclass_fields__["max_gross_exposure_mult"].default)
    except Exception:
        return BOT_GROSS_CAP_MULT


def _bot_name_cap() -> float:
    try:
        from src.lib import ledger
        return float(ledger.RiskLimits.__dataclass_fields__["per_name_cap_mult"].default)
    except Exception:
        return 2.0


def run_price_diagnostics(tables_dir=TABLES) -> dict:
    """Default run: read the project files, build every table, write results/tables/risk_*.csv."""
    end = _dev_end()
    tables_dir = Path(tables_dir)
    tables_dir.mkdir(parents=True, exist_ok=True)
    tabs = build_all(daily=None,
                     actions=_safe_read(DATA / "corporate_actions.csv", parse_dates=["date"]),
                     events=_safe_read(DATA / "corporate_events.csv"),
                     planned=load_planned(tables_dir, end),
                     regime=_safe_read(DATA / "regime" / "regime_daily.csv"),
                     release_cal=_safe_read(DATA / "release_calendar.csv"),
                     earnings=_safe_read(tables_dir / EARNINGS_CSV, parse_dates=["release_date"]),
                     end=end)
    for name, df in tabs.items():
        if name == "risk_note_keys":
            write_keys(tables_dir, df)
        elif len(df):
            df.to_csv(tables_dir / (name + ".csv"), index=False)
    return tabs


def read_primary_trades(tables_dir, trades_glob=None) -> pd.DataFrame:
    """The engine trade tables behind the worst-trade table: the primary sleeves with costs (trades_<config>.csv in the
    folder `headline` next to `tables_dir`, written by src.reproduce) if all three are there, else the same trades
    without costs (trades_<config>.csv, Step 2). The variant configs repeat the same trades and are not read.
    `trades_glob` names other files. Empty if there are none."""
    tables_dir = Path(tables_dir)
    paths = [tables_dir.parent / "headline" / ("trades_%s.csv" % c) for c in PRIMARY_SLEEVES]
    if trades_glob:
        paths = [Path(p) for p in sorted(glob.glob(trades_glob))]
    elif not all(p.exists() for p in paths):
        paths = [tables_dir / ("trades_%s.csv" % c) for c in PRIMARY_SLEEVES]
    frames = [df for df in (_safe_read(p) for p in paths) if df is not None and {"net_ret", "weight", "skipped_reason"} <= set(df.columns)]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def run_strategy_diagnostics(tables_dir=TABLES, returns_csv=None, returns_col="daily_vol_targeted",
                             equal_avg_col="daily_equal_avg", trades_glob=None, tag="dev", end=None) -> dict:
    """After the final retrain: strategy-level tables from the Step 4 daily returns and the engine trade tables.
    The default column `daily_vol_targeted` is the book as registered: the costs of the scaling are not charged."""
    end = _dev_end(end)
    tables_dir = Path(tables_dir)
    returns_csv = Path(returns_csv or tables_dir / "combined_daily_returns.csv")
    book = _safe_read(returns_csv, parse_dates=["date"], index_col="date")
    if book is None or returns_col not in book.columns:
        raise SystemExit("risk_diagnostics --strategy: %s with column %s not found. Run Steps 2-4 first." % (returns_csv, returns_col))
    ret = book[returns_col].loc[:end].dropna()
    px = load_prices(None, end)
    spy = simple_returns(px["adj_close"])[SPY]
    adj = px["adj_close"]
    tabs, keys = {}, []
    summ = strategy_summary(ret, spy)
    tabs["risk_strategy_summary"] = pd.DataFrame(sorted(summ.items()), columns=["metric", "value"])
    tabs["risk_strategy_windows"] = strategy_windows(ret, build_scenarios(adj, _safe_read(DATA / "corporate_events.csv")), spy)
    if equal_avg_col in book.columns:
        vt = vol_target_diagnostics(book[equal_avg_col].loc[:end])
        tabs["risk_strategy_voltarget"] = pd.DataFrame(sorted(vt.items()), columns=["metric", "value"])
        keys.append(("strat_vt_scale_p95", vt["scale_p95"], "num2", "95th percentile of the volatility-target scale", "risk_strategy_voltarget"))
        keys.append(("strat_vt_share_at_cap", vt["share_at_cap"], "frac_pct1", "share of days the volatility-target scale sits at its cap", "risk_strategy_voltarget"))
    trades = read_primary_trades(tables_dir, trades_glob)
    if len(trades):
        # Step 2 writes its tables at zero cost, so net_ret is the gross return there: say which kind these are
        paid = "cost_ret" in trades.columns and bool((trades["cost_ret"].fillna(0) != 0).any())
        costs = "net of costs" if paid else "GROSS, before costs"
        if not paid:
            print("WARNING: the worst-trade table is GROSS, before costs: no table with costs was found "
                  "(results/headline/trades_<config>.csv of %s, written by `python -m src.reproduce`)." % ", ".join(PRIMARY_SLEEVES))
        wt = worst_trades(trades).assign(costs=costs)
        tabs["risk_strategy_worst_trades"] = wt
        keys.append(("strat_worst_trade_usd_base", float(wt["net_usd_base"].min()), "usd", "worst executed trade, %s, $ at base notional" % costs, "risk_strategy_worst_trades"))
    for k, kind, desc in (("cvar95_daily", "frac_pct1", "CVaR 95 of the daily net return"), ("var95_daily", "frac_pct1", "VaR 95 of the daily net return"),
                          ("max_drawdown", "frac_pct1", "maximum drawdown of the headline book"), ("beta_spy", "beta", "beta of the headline book to SPY"),
                          ("ann_vol", "frac_pct1", "annualised volatility of the headline book")):
        if k in summ:
            keys.append(("strat_" + k, summ[k], kind, desc, "risk_strategy_summary"))
    for _, r in tabs["risk_strategy_windows"].iterrows():
        keys.append(("strat_window_%s_pct" % r["scenario"], r["strategy_return_pct"], "pct1", "strategy return in " + r["scenario"], "risk_strategy_windows"))
    key_df = pd.DataFrame([dict(key=k, value=v, text=_fmt(kind, v), kind=kind, description=d, source_table=s) for k, v, kind, d, s in keys])
    for name, df in tabs.items():
        df.to_csv(tables_dir / ("%s_%s.csv" % (name, tag)), index=False)
    write_keys(tables_dir, key_df, replace_prefix="strat_")
    return tabs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Risk diagnostics for the risk management plan (development sample only).")
    ap.add_argument("--strategy", action="store_true", help="strategy-level tables (needs the Step 2-4 outputs)")
    ap.add_argument("--refresh-doc", action="store_true", help="rewrite the tagged numbers in the long write-up")
    ap.add_argument("--fetch-earnings", action="store_true", help="download the earnings-release dates from SEC EDGAR (network)")
    ap.add_argument("--returns-csv", default=None)
    ap.add_argument("--returns-col", default="daily_vol_targeted")
    ap.add_argument("--trades-glob", default=None)
    ap.add_argument("--tag", default="dev")
    ap.add_argument("--end", default=None, help="last date; after %s only with RUN_HOLDOUT=1" % DEV_END)
    args = ap.parse_args(argv)
    if args.fetch_earnings:
        cal = fetch_earnings_calendar(end=args.end)
        cal.to_csv(TABLES / EARNINGS_CSV, index=False)
        print(cal.groupby("ticker").size().to_string())
        return 0
    if args.refresh_doc:
        keys = pd.read_csv(TABLES / KEYS_CSV, dtype=str, keep_default_na=False)
        new, missing = refresh_tagged_numbers(LONG_DOC.read_text(encoding="utf-8"), keys)
        if new != LONG_DOC.read_text(encoding="utf-8"):
            LONG_DOC.write_text(new, encoding="utf-8")
            print("refreshed numbers in", LONG_DOC)
        print("tags without a key (left as they are):", sorted(set(missing)) or "none")
        return 0
    if args.strategy:
        tabs = run_strategy_diagnostics(returns_csv=args.returns_csv, returns_col=args.returns_col,
                                        trades_glob=args.trades_glob, tag=args.tag, end=args.end)
    else:
        tabs = run_price_diagnostics()
    for name, df in tabs.items():
        print("%-28s %4d rows" % (name, len(df)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
