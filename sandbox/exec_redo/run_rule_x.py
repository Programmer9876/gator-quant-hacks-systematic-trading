"""
run_rule_x.py -- POST-HOLDOUT EXPLORATORY (exec_redo).  Rule X on 1-MINUTE bars: build the legs, run the reference kernel (rule_x.py),
price the costs, and write the result tables.  The rules are fixed in PREREG.md (written BEFORE this script was first run).

WHAT IT DOES (plain words)
  * Reads the planned trades (sandbox/exec_redo/lists/planned_*.csv, made by build_lists.py from the project's saved trade lists).
    A trade = one signal.  It is split into two LEGS: MGM and WYNN, $100k each, LONG if weight > 0, SHORT if weight < 0.  No hedge leg.
  * For each leg builds the minute bars from the entry session's 09:30 through the planned exit session's last minute, and the parameters
    (entry window 11:30-14:30, bracket distance = 1 x 20-session daily sigma x last close, time stop = last minute of the planned exit session;
    for a forced exit at the open the first bar of that session).
  * Writes the kernel's input and output, parity/bars_minute.csv, parity/params_minute.csv and (after running rule_x.simulate)
    parity/python_output_minute.csv, so that a second kernel could be checked against them (there is none in this repository).
  * Prices every fill (fee + half-spread by time of day + impact; borrow on shorts), builds daily mark-to-market P&L, and writes tables/.
  * Also runs the diagnostic "X_nobracket" (same quiet-hours entry, but only the time stop) and the unhedged open-to-close
    reference "E0u" (next open in, planned close out, MGM+WYNN only, no hedge).
Pre-2018-05 trades are skipped (no minute bars before 2018-05-01), and their number is stated in tables/skipped.csv.
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2])); import src  # noqa: E401,F401  (memory guard)

import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from src.config import ROOT, DATA, RAW_DB
from src.lib import calendar as cal
from src.lib import metrics as met

HERE = ROOT / "sandbox" / "exec_redo"
sys.path.insert(0, str(HERE))
import rule_x  # noqa: E402

LISTS = HERE / "lists"
PARITY = HERE / "parity"
TABLES = HERE / "tables"
TZ = "America/New_York"

# ---------------------------------------------------------------- fixed rules (see PREREG.md)
SYMBOLS = ["MGM", "WYNN"]
NOTIONAL = 100_000.0               # dollars per stock per trade
BASE = 2 * NOTIONAL                # return basis: the two legs together ($200k), the same side-notional scale as a hedged trade
FEE_BPS = 1.0                      # per fill
IMPACT_K = 0.7                     # impact = 0.7 * sigma60 * sqrt(NOTIONAL / ADV60$)
BORROW_ANNUAL = 0.005              # on short legs, by calendar days held
K_SIGMA = 1.0                      # bracket distance = K_SIGMA * sigma20 * reference price (1:1 reward to risk)
SIGMA_DAYS = 20
FIRST_DAY = pd.Timestamp("2018-05-01")      # first day with minute bars
DEV_END = pd.Timestamp("2024-12-31")
ENTRY_START, ENTRY_END = (11, 30), (14, 30)
SLEEVE_ORDER = ["A", "B_live", "C20", "weekly_official", "weekly_live", "weekly_cons30"]      # the last two need a live feed (weekly.py)
PRIMARY3 = ["A", "B_live", "C20"]

# Half-spread by time of day (bps of price, ONE side).  Anchors are (minutes after midnight ET, bps); values in between are linearly
# interpolated and the ends are flat.  Sources: 2018-2024 results/liquidity_study.md table 1.1 (09:30-09:31 quoted, first-hour average
# placed at 10:00, 15:59-16:00 quoted placed at 16:00); 2025-26 results/tables/liquidity_holdout_summary.csv (period 'all': edge = the
# 09:30 minute, 'am' window average (09:30-10:30) placed at 10:00, 'pm' window average (15:00-16:00) placed at 15:30, pm edge at 16:00).
# There is no measured midday value, so midday is the straight line between the morning and the afternoon anchors (stated in the report).
HS_ANCHORS = {
    ("dev", "MGM"): [(570, 7.6), (600, 2.3), (960, 1.52)],
    ("dev", "WYNN"): [(570, 12.8), (600, 5.5), (960, 0.94)],
    ("holdout", "MGM"): [(570, 18.08), (600, 4.35), (930, 1.47), (960, 1.45)],
    ("holdout", "WYNN"): [(570, 24.94), (600, 9.24), (930, 2.73), (960, 1.37)],
}
FLAT_HS = {"MGM": 1.2606, "WYNN": 1.5896}     # the project's own cost model (data/half_spread.csv): used for E0u as in the baseline


def half_spread_bps(sym, minute_of_day, era):
    pts = HS_ANCHORS[(era, sym)]
    return float(np.interp(minute_of_day, [p[0] for p in pts], [p[1] for p in pts]))


def era_of(date):
    return "dev" if pd.Timestamp(date) <= DEV_END else "holdout"


def ns_of(date, hh, mm):
    """New York wall-clock time on a date -> int64 nanoseconds since the epoch (UTC)."""
    return int(pd.Timestamp(f"{pd.Timestamp(date):%Y-%m-%d} {hh:02d}:{mm:02d}", tz=TZ).as_unit("ns").value)


def et_of(ns):
    return pd.Timestamp(ns, unit="ns", tz="UTC").tz_convert(TZ)


# ---------------------------------------------------------------- daily statistics (all use sessions strictly BEFORE the date)
def daily_stats(sym):
    d = pd.read_csv(DATA / "ohlcv_daily.csv", parse_dates=["date"])
    d = d[d["ticker"] == sym].sort_values("date").set_index("date")
    ret = d["adj_close"].pct_change()
    out = pd.DataFrame({"open": d["open"], "close": d["close"], "prev_close": d["close"].shift(1)})
    out["sigma20"] = ret.rolling(SIGMA_DAYS).std(ddof=1).shift(1)
    out["sigma60"] = ret.rolling(60).std(ddof=1).shift(1)
    out["adv60"] = d["dollar_volume"].rolling(60).mean().shift(1)
    return out


def dividends(sym):
    c = pd.read_csv(DATA / "corporate_actions.csv", parse_dates=["date"])
    c = c[(c["ticker"] == sym) & (c["dividend"] > 0)]
    return dict(zip(c["date"], c["dividend"]))


# ---------------------------------------------------------------- minute bars
def load_minute_bars(sym):
    """Regular-session minute bars for one stock: int64 UTC ns start times, OHLCV arrays, and the last close of each session."""
    m = pd.read_parquet(RAW_DB / "ohlcv-1m" / f"{sym}.parquet")
    m = m[m["rth"]].copy()
    local = m["ts"]
    day = local.dt.tz_localize(None).dt.normalize()
    # early-close sessions: drop prints at or after the real close (the file flags bars by the clock only)
    for d_str, hhmm in cal.EARLY_CLOSES.items():
        hh, mm = hhmm.split(":")
        close_ns = ns_of(d_str, int(hh), int(mm))
        bad = (day == pd.Timestamp(d_str)) & (local.dt.tz_convert("UTC").dt.as_unit("ns").astype("int64") >= close_ns)
        m, local, day = m[~bad], local[~bad], day[~bad]
    ts = local.dt.tz_convert("UTC").dt.as_unit("ns").astype("int64").to_numpy()
    last_close = m.assign(day=day.to_numpy()).groupby("day")["close"].last()
    return {"ts": ts, "open": m["open"].to_numpy(float), "high": m["high"].to_numpy(float), "low": m["low"].to_numpy(float),
            "close": m["close"].to_numpy(float), "volume": m["volume"].to_numpy(float), "last_close": last_close}


# ---------------------------------------------------------------- the legs
def load_planned():
    frames = [pd.read_csv(f) for f in sorted(LISTS.glob("planned_*.csv"))]
    p = pd.concat(frames, ignore_index=True)
    p["sleeve"] = pd.Categorical(p["sleeve"], SLEEVE_ORDER, ordered=True)
    p = p.sort_values(["sleeve", "sample", "d0", "key"], ascending=[True, False, True, True]).reset_index(drop=True)   # insample before holdout
    p["sleeve"] = p["sleeve"].astype(str)
    return p


def build_legs(planned, bars_last_ts):
    """Two legs per usable planned trade.  Returns (legs DataFrame, skipped DataFrame)."""
    legs, skipped = [], []
    tid = 0
    for r in planned.itertuples(index=False):
        d0, d1 = pd.Timestamp(r.d0), pd.Timestamp(r.d1)
        reason = None
        if d0 < FIRST_DAY:
            reason = "before_2018-05 (no minute bars)"
        elif d1 <= d0:
            reason = "exit_not_after_entry"
        elif d1 > pd.Timestamp(bars_last_ts):
            reason = "exit_beyond_bar_data"
        elif cal.session_open_close(d0)[1].hour != 16:
            reason = "entry_session_is_early_close"
        if reason or r.weight == 0 or not np.isfinite(r.weight):
            skipped.append(dict(sleeve=r.sleeve, sample=r.sample, key=r.key, d0=r.d0, reason=reason or "zero_weight"))
            continue
        close1 = cal.session_open_close(d1)[1]
        time_stop = ns_of(d1, 9, 30) if r.exit_kind == "open" else int(close1.as_unit("ns").value) - 60 * 10**9   # last minute bar start
        for sym in SYMBOLS:
            tid += 1
            legs.append(dict(trade_id=tid, uid=f"{r.sleeve}|{r.sample}|{r.key}", sleeve=r.sleeve, sample=r.sample, key=r.key, symbol=sym,
                             side=1 if r.weight > 0 else -1, weight=r.weight, d0=d0, d1=d1, exit_kind=r.exit_kind,
                             entry_start_ns=ns_of(d0, *ENTRY_START), entry_end_ns=ns_of(d0, *ENTRY_END), session_start_ns=ns_of(d0, 9, 30),
                             time_stop_ns=time_stop))
    return pd.DataFrame(legs), pd.DataFrame(skipped)


def add_distances(legs, stats):
    """tp_dist = sl_dist = K_SIGMA x sigma20 (sessions before d0) x last close before d0."""
    sig, ref = [], []
    for r in legs.itertuples(index=False):
        s = stats[r.symbol]
        sig.append(s["sigma20"].get(r.d0, np.nan))
        ref.append(s["prev_close"].get(r.d0, np.nan))
    legs = legs.assign(sigma20=sig, ref_price=ref)
    legs["dist"] = K_SIGMA * legs["sigma20"] * legs["ref_price"]
    return legs


def open_exits_to_first_bar(legs, bars):
    """A forced exit at the open (D48) is due in the first bar at or after 09:30 of the exit day. That is the 09:30 bar, unless the stock did not
    trade in that minute (late or halted opening): then the time stop moves to the first bar there is. With the stop left at 09:30 the kernel
    would book the exit at the previous day's last price, before the news that forced it."""
    stop = [int(bars[r.symbol]["ts"][np.searchsorted(bars[r.symbol]["ts"], r.time_stop_ns)]) if r.exit_kind == "open" else r.time_stop_ns
            for r in legs.itertuples(index=False)]
    return legs.assign(time_stop_ns=stop)


def slice_bars(legs, bars):
    """The bars CSV: for each leg every minute from 09:30 of the entry session through the time stop."""
    parts = []
    for r in legs.itertuples(index=False):
        b = bars[r.symbol]
        lo = np.searchsorted(b["ts"], r.session_start_ns, side="left")
        hi = np.searchsorted(b["ts"], r.time_stop_ns, side="right")
        parts.append(pd.DataFrame({"trade_id": r.trade_id, "ts_ns": b["ts"][lo:hi], "open": b["open"][lo:hi], "high": b["high"][lo:hi],
                                   "low": b["low"][lo:hi], "close": b["close"][lo:hi], "volume": b["volume"][lo:hi]}))
    return pd.concat(parts, ignore_index=True)


# ---------------------------------------------------------------- costs and P&L
def fill_cost_bps(sym, era, minute_of_day, sigma60, adv60):
    """One fill: fee + half-spread(time of day) + impact (0.7 x sigma60 x sqrt(NOTIONAL / ADV60$)).  Returns (fee, spread, impact) in bps."""
    imp = 0.0
    if np.isfinite(sigma60) and np.isfinite(adv60) and adv60 > 0:
        imp = IMPACT_K * sigma60 * math.sqrt(NOTIONAL / adv60) * 1e4
    return FEE_BPS, half_spread_bps(sym, minute_of_day, era), imp


def price_legs(legs, out, bars, stats, divs, bracket=True):
    """Join the kernel output to the legs; compute gross/net return of every filled leg and its day-by-day P&L.
    Returns (leg results DataFrame, daily P&L DataFrame [sleeve, sample, date, gross_pnl, cost_pnl])."""
    res = legs.merge(out, on="trade_id")
    rows, daily = [], []
    for r in res.itertuples(index=False):
        if r.exit_reason == "NOFILL":
            rows.append(dict(trade_id=r.trade_id, filled=False, reason="NOFILL"))
            continue
        e_et, x_et = et_of(r.entry_ts_ns), et_of(r.exit_ts_ns)
        e_day, x_day = e_et.tz_localize(None).normalize(), x_et.tz_localize(None).normalize()
        if e_day != r.d0:                                   # the fallback fill spilled into another day: no trade
            rows.append(dict(trade_id=r.trade_id, filled=False, reason="NOFILL_other_day"))
            continue
        side = r.side
        era = era_of(e_day)
        fallback = r.entry_ts_ns >= r.entry_end_ns
        e_min = e_et.hour * 60 + e_et.minute + (0 if fallback else 1)            # trigger fills at the bar's CLOSE; fallback at the OPEN
        x_min = x_et.hour * 60 + x_et.minute + (1 if r.exit_reason == "TIME" else 0)
        s = stats[r.symbol]
        sig60, adv60 = s["sigma60"].get(e_day, np.nan), s["adv60"].get(e_day, np.nan)
        fee_e, hs_e, imp_e = fill_cost_bps(r.symbol, era, e_min, sig60, adv60)
        fee_x, hs_x, imp_x = fill_cost_bps(r.symbol, era, x_min, sig60, adv60)
        days_held = (x_day - e_day).days
        borrow_bps = BORROW_ANNUAL * days_held / 365.0 * 1e4 if side < 0 else 0.0
        cost_bps = fee_e + hs_e + imp_e + fee_x + hs_x + imp_x + borrow_bps
        shares = NOTIONAL / r.entry_price
        sessions = cal.trading_days(e_day, x_day)
        lc = bars[r.symbol]["last_close"]
        marks = [lc.get(d, np.nan) for d in sessions]
        if np.isnan(marks).any():                                                # a session without bars: fall back on the official close
            marks = [m if np.isfinite(m) else s["close"].get(d, np.nan) for m, d in zip(marks, sessions)]
        pnl = {}
        prev = r.entry_price
        for k, d in enumerate(sessions):
            end_px = r.exit_price if d == x_day else marks[k]
            pnl[d] = side * shares * (end_px - prev)
            prev = end_px
        div_amt = sum(a for dd, a in divs[r.symbol].items() if e_day < dd <= x_day)
        if div_amt:
            for dd, a in divs[r.symbol].items():
                if e_day < dd <= x_day and dd in pnl:
                    pnl[dd] += side * shares * a
        gross_pnl = sum(pnl.values())
        for d, v in pnl.items():
            c = 0.0
            if d == e_day:
                c += NOTIONAL * (fee_e + hs_e + imp_e) / 1e4
            if d == x_day:
                c += NOTIONAL * (fee_x + hs_x + imp_x + borrow_bps) / 1e4
            daily.append((r.sleeve, r.sample, d, v, -c))
        rows.append(dict(trade_id=r.trade_id, filled=True, reason=r.exit_reason, entry_day=e_day, exit_day=x_day, entry_et=str(e_et),
                         exit_et=str(x_et), entry_price=r.entry_price, exit_price=r.exit_price, fallback_entry=bool(fallback),
                         days_held=days_held, gross_bps=gross_pnl / NOTIONAL * 1e4, cost_bps=cost_bps, net_bps=gross_pnl / NOTIONAL * 1e4 - cost_bps,
                         spread_bps=hs_e + hs_x, impact_bps=imp_e + imp_x, fee_bps=fee_e + fee_x, borrow_bps=borrow_bps,
                         dividend_bps=side * div_amt / r.entry_price * 1e4))
    legs_res = res[["trade_id", "uid", "sleeve", "sample", "key", "symbol", "side", "weight", "d0", "d1", "dist", "sigma20", "ref_price"]].merge(
        pd.DataFrame(rows), on="trade_id")
    d = pd.DataFrame(daily, columns=["sleeve", "sample", "date", "gross_pnl", "cost_pnl"])
    return legs_res, d


def e0u_legs(planned, stats, divs, tod_costs):
    """Reference E0u: unhedged MGM+WYNN, next-session OPEN in, planned CLOSE out (or open for a D48 forced exit), $100k each.
    tod_costs=False: the project's flat half-spread (as the baseline); True: the time-of-day schedule at 09:30 / 16:00."""
    rows, daily = [], []
    for r in planned.itertuples(index=False):
        d0, d1 = pd.Timestamp(r.d0), pd.Timestamp(r.d1)
        if d0 < FIRST_DAY or d1 <= d0 or r.weight == 0 or d1 > pd.Timestamp("2026-09-29") or not np.isfinite(r.weight):
            continue
        side = 1 if r.weight > 0 else -1
        era = era_of(d0)
        for sym in SYMBOLS:
            s = stats[sym]
            e_px = s["open"].get(d0, np.nan)
            x_px = s["open"].get(d1, np.nan) if r.exit_kind == "open" else s["close"].get(d1, np.nan)
            if not (np.isfinite(e_px) and np.isfinite(x_px)):
                continue
            shares = NOTIONAL / e_px
            sessions = cal.trading_days(d0, d1)
            pnl, prev = {}, e_px
            for d in sessions:
                end_px = x_px if d == d1 else s["close"].get(d, np.nan)
                pnl[d] = side * shares * (end_px - prev)
                prev = end_px
            for dd, a in divs[sym].items():
                if d0 < dd <= d1 and dd in pnl:
                    pnl[dd] += side * shares * a
            hs_e = half_spread_bps(sym, 570, era) if tod_costs else FLAT_HS[sym]
            hs_x = (half_spread_bps(sym, 570 if r.exit_kind == "open" else 960, era)) if tod_costs else FLAT_HS[sym]
            sig60, adv60 = s["sigma60"].get(d0, np.nan), s["adv60"].get(d0, np.nan)
            imp = IMPACT_K * sig60 * math.sqrt(NOTIONAL / adv60) * 1e4 if np.isfinite(sig60) and np.isfinite(adv60) and adv60 > 0 else 0.0
            borrow = BORROW_ANNUAL * (d1 - d0).days / 365.0 * 1e4 if side < 0 else 0.0
            cost_bps = 2 * FEE_BPS + hs_e + hs_x + 2 * imp + borrow
            for d, v in pnl.items():
                c = 0.0
                if d == d0:
                    c += NOTIONAL * (FEE_BPS + hs_e + imp) / 1e4
                if d == d1:
                    c += NOTIONAL * (FEE_BPS + hs_x + imp + borrow) / 1e4
                daily.append((r.sleeve, r.sample, d, v, -c))
            g = sum(pnl.values())
            rows.append(dict(uid=f"{r.sleeve}|{r.sample}|{r.key}", sleeve=r.sleeve, sample=r.sample, key=r.key, symbol=sym, side=side,
                             gross_bps=g / NOTIONAL * 1e4, cost_bps=cost_bps, net_bps=g / NOTIONAL * 1e4 - cost_bps, d0=d0, d1=d1, filled=True))
    return pd.DataFrame(rows), pd.DataFrame(daily, columns=["sleeve", "sample", "date", "gross_pnl", "cost_pnl"])


# ---------------------------------------------------------------- summaries
def daily_series(daily, sleeve, sample, which):
    """Daily return series (fraction of BASE) on every NYSE session from the first entry to the last exit; flat days are 0."""
    d = daily[(daily["sleeve"] == sleeve) & (daily["sample"] == sample)]
    if d.empty:
        return pd.Series(dtype=float)
    g = d.groupby("date")[["gross_pnl", "cost_pnl"]].sum()
    idx = cal.trading_days(g.index.min(), g.index.max())
    g = g.reindex(idx, fill_value=0.0)
    return (g["gross_pnl"] / BASE) if which == "gross" else ((g["gross_pnl"] + g["cost_pnl"]) / BASE)


def summarize(label, sleeve, sample, legs_res, daily, bracket=True, series=None):
    """One row of statistics for one (variant, sleeve, sample).  series = (gross_daily, net_daily) overrides the per-sleeve lookup (combined)."""
    L = legs_res[legs_res["filled"]] if "filled" in legs_res else legs_res
    if series is None:
        gs, ns = daily_series(daily, sleeve, sample, "gross"), daily_series(daily, sleeve, sample, "net")
    else:
        gs, ns = series
    # trade level: the two legs of a signal together, as a fraction of BASE (bps)
    tr = L.groupby("uid").agg(gross=("gross_bps", "sum"), net=("net_bps", "sum"), cost=("cost_bps", "sum"))
    tr = tr / 2.0                                   # two legs of $100k = BASE, so the trade return on BASE = average of the legs' returns
    row = dict(variant=label, sleeve=sleeve, sample=sample, n_trades=len(tr), n_legs=len(L))
    if len(L) == 0:
        return row
    row.update(mean_trade_gross_bps=tr["gross"].mean(), mean_trade_net_bps=tr["net"].mean(), cost_per_trade_bps=tr["cost"].mean(),
               trade_hit_rate_net=float((tr["net"] > 0).mean()), trade_t_net=(tr["net"].mean() / (tr["net"].std(ddof=1) / math.sqrt(len(tr)))) if len(tr) > 2 and tr["net"].std(ddof=1) > 0 else np.nan)
    sg = met.summarize(gs) if len(gs) else {}
    sn = met.summarize(ns) if len(ns) else {}
    row.update(sharpe_gross=sg.get("sharpe", np.nan), sharpe_net=sn.get("sharpe", np.nan), max_drawdown_net=sn.get("max_drawdown", np.nan),
               ann_return_net=sn.get("ann_return", np.nan), n_days=len(ns))
    if "reason" in L:
        vc = L["reason"].value_counts()
        tp, sl, tm = int(vc.get("TP", 0)), int(vc.get("SL", 0)), int(vc.get("TIME", 0))
        row.update(legs_tp=tp, legs_sl=sl, legs_time=tm, share_tp_of_decided=tp / (tp + sl) if tp + sl else np.nan)
        # win-rate test on independent bets, not on legs: the two legs of a trade win or lose together, and in the pooled row the sleeves hold the
        # same stocks at the same time, so there one month (that of the middle of the planned hold) counts as one bet
        bets = tr["gross"]
        if sleeve == "combined_ABC":
            bets = L.groupby((L["d0"] + (L["d1"] - L["d0"]) / 2).dt.to_period("M"))["gross_bps"].sum()
        won, n_bets = int((bets > 0).sum()), int((bets != 0).sum())
        if tp + sl > 0 and n_bets > 0:
            row["binom_n_bets"] = n_bets
            row["binom_p_two_sided"] = binomtest(won, n_bets, 0.5).pvalue
            row["binom_p_tp_gt_50"] = binomtest(won, n_bets, 0.5, alternative="greater").pvalue
        wins, losses = L[L["gross_bps"] > 0]["gross_bps"], L[L["gross_bps"] <= 0]["gross_bps"]
        row.update(leg_win_rate_gross=float((L["gross_bps"] > 0).mean()), avg_win_bps=wins.mean() if len(wins) else np.nan,
                   avg_loss_bps=losses.mean() if len(losses) else np.nan,
                   entry_fallback_share=float(L["fallback_entry"].mean()) if "fallback_entry" in L else np.nan)
    return row


def combined_series(daily, sample, sleeves=PRIMARY3):
    """Equal average of the three primary sleeves' daily returns (0 on flat days), gross and net."""
    out = []
    for which in ("gross", "net"):
        df = pd.DataFrame({k: daily_series(daily, k, sample, which) for k in sleeves}).sort_index()
        full = cal.trading_days(df.index.min(), df.index.max())
        out.append(df.reindex(full, fill_value=0.0).fillna(0.0).mean(axis=1))
    return tuple(out)


def run_variant(label, legs, bars, stats, divs, bracket):
    """Run the kernel on all legs (python reference), price, return (kernel output, leg results, daily)."""
    legs = open_exits_to_first_bar(legs, bars)
    p = legs[["trade_id", "side", "entry_start_ns", "entry_end_ns", "session_start_ns", "dist", "time_stop_ns", "exit_kind"]].copy()
    p["tp_dist"] = p["dist"] if bracket else 1e9
    p["sl_dist"] = p["dist"] if bracket else 1e9
    params = p[["trade_id", "side", "entry_start_ns", "entry_end_ns", "session_start_ns", "tp_dist", "sl_dist", "time_stop_ns", "exit_kind"]]
    bars_df = slice_bars(legs, bars)
    t0 = time.time()
    out = rule_x.simulate(bars_df, params)
    secs = time.time() - t0
    legs_res, daily = price_legs(legs.merge(params[["trade_id"]], on="trade_id"), out, bars, stats, divs)
    return bars_df, params, out, legs_res, daily, secs


def main():
    TABLES.mkdir(exist_ok=True)
    PARITY.mkdir(exist_ok=True)
    stats = {s: daily_stats(s) for s in SYMBOLS}
    divs = {s: dividends(s) for s in SYMBOLS}
    bars = {s: load_minute_bars(s) for s in SYMBOLS}
    last_bar_day = min(pd.Timestamp(et_of(int(bars[s]["ts"][-1])).tz_localize(None).normalize()) for s in SYMBOLS)
    planned = load_planned()
    legs, skipped = build_legs(planned, last_bar_day)
    legs = add_distances(legs, stats)
    bad = legs[~np.isfinite(legs["dist"]) | (legs["dist"] <= 0)]
    if len(bad):
        skipped = pd.concat([skipped, bad.drop_duplicates("uid")[["sleeve", "sample", "key", "d0"]].assign(reason="no_sigma20")], ignore_index=True)
        legs = legs[~legs["uid"].isin(bad["uid"])].reset_index(drop=True)
    skipped.to_csv(TABLES / "skipped.csv", index=False)
    print("legs:", len(legs), "| skipped trades by reason:\n", skipped.groupby(["sleeve", "sample", "reason"]).size().to_string())

    all_rows, speed = [], {}
    results = {}
    for label, bracket in (("X", True), ("X_nobracket", False)):
        bars_df, params, out, legs_res, daily, secs = run_variant(label, legs, bars, stats, divs, bracket)
        speed[label] = dict(seconds=secs, bars=len(bars_df), legs=len(params))
        results[label] = (legs_res, daily)
        if label == "X":
            bars_df.to_csv(PARITY / "bars_minute.csv", index=False)
            params.to_csv(PARITY / "params_minute.csv", index=False)
            out.to_csv(PARITY / "python_output_minute.csv", index=False)
            legs.to_csv(TABLES / "legs_meta_minute.csv", index=False)
        legs_res.to_csv(TABLES / f"legs_{label}_minute.csv", index=False)
        daily.to_csv(TABLES / f"daily_pnl_{label}_minute.csv", index=False)
        print(label, "kernel seconds", round(secs, 2), "bars", len(bars_df))
    # reference E0u (unhedged open -> close), two cost versions
    for label, tod in (("E0u_projectcosts", False), ("E0u_timeofdaycosts", True)):
        legs_res, daily = e0u_legs(planned, stats, divs, tod)
        results[label] = (legs_res, daily)
        legs_res.to_csv(TABLES / f"legs_{label}.csv", index=False)

    for label, (legs_res, daily) in results.items():
        for sample in ("insample", "holdout"):
            for sleeve in SLEEVE_ORDER:
                sub = legs_res[(legs_res["sleeve"] == sleeve) & (legs_res["sample"] == sample)]
                if "filled" in sub:
                    sub = sub[sub["filled"]]
                all_rows.append(summarize(label, sleeve, sample, sub, daily, bracket=label == "X"))
            # combined = equal average of A, B_live, C20 (daily), pooled trades
            sub = legs_res[(legs_res["sleeve"].isin(PRIMARY3)) & (legs_res["sample"] == sample)]
            if "filled" in sub:
                sub = sub[sub["filled"]]
            all_rows.append(summarize(label, "combined_ABC", sample, sub, daily, series=combined_series(daily, sample)))
    summary = pd.DataFrame(all_rows)
    summary.to_csv(TABLES / "summary_minute.csv", index=False)
    json.dump(speed, open(TABLES / "python_kernel_speed_minute.json", "w"), indent=2)
    print(summary[summary["variant"].isin(["X", "X_nobracket", "E0u_projectcosts"])][
        ["variant", "sleeve", "sample", "n_trades", "mean_trade_gross_bps", "mean_trade_net_bps", "cost_per_trade_bps", "sharpe_gross", "sharpe_net"]].to_string())


if __name__ == "__main__":
    main()
