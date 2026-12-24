"""
rule_x.py -- POST-HOLDOUT EXPLORATORY (exec_redo).  The Python REFERENCE kernel of "Rule X": quiet-hours entry + 1:1 bracket exit.

One call to simulate() handles many "legs" (one leg = one stock of one trade).  Plain words for ONE leg:

  1. ENTRY.  The entry window is 11:30:00-14:30:00 New York time on the entry session.  Bars are walked in time order and a running
     session VWAP is kept: VWAP = cumulative sum(close * volume) / cumulative sum(volume), from the session start through the CURRENT bar
     (if the cumulative volume is still 0, VWAP = that bar's close).  The leg enters at the CLOSE of the first bar inside the window whose
     close is <= VWAP (a long wants a price at or below the day's average) or >= VWAP (a short).  If that never happens, it enters at the
     OPEN of the first bar at or after the end of the window (14:30).  No such bar -> NOFILL (no trade).
  2. BRACKET.  Long: take-profit TP = entry + tp_dist, stop-loss SL = entry - sl_dist.  Short: mirrored.  tp_dist = sl_dist (1:1).
     Monitoring starts with the bar AFTER the entry bar and runs bar by bar until the time stop.  In each bar, in this order:
        long : open <= SL -> exit SL at the OPEN (gap through the stop, no gap protection)
               open >= TP -> exit TP at the OPEN
               low  <= SL -> exit SL at the SL price         (checked BEFORE the target: if one bar touches both, the STOP counts - conservative)
               high >= TP -> exit TP at the TP price
        short: mirror image (open >= SL, open <= TP, high >= SL, low <= TP).
  3. TIME STOP.  Only bars with ts <= time_stop_ns are used.  If nothing was hit by the last of them, exit TIME at that bar's close.

Only information up to the current bar is used at every step (the decision at bar i uses bars <= i; the fill is at bar i's close or a later bar's open).
This is the only implementation of Rule X in this repository: the C++ `bracket` kernel it was meant to be compared with is not included.

Interface (CSV columns, all numbers doubles / int64 nanoseconds UTC):
  bars   : trade_id, ts_ns, open, high, low, close, volume        (rows sorted by trade_id then ts_ns; ts_ns = bar START time)
  params : trade_id, side, entry_start_ns, entry_end_ns, session_start_ns, tp_dist, sl_dist, time_stop_ns       (side +1 long / -1 short)
           (the csv files also carry exit_kind, which the kernel does not use)
  output : trade_id, entry_ts_ns, entry_price, exit_ts_ns, exit_price, exit_reason      (exit_reason in TP, SL, TIME, NOFILL)
"""
import numpy as np
import pandas as pd

OUT_COLUMNS = ["trade_id", "entry_ts_ns", "entry_price", "exit_ts_ns", "exit_price", "exit_reason"]


def simulate_one(ts, op, hi, lo, cl, vol, side, entry_start, entry_end, session_start, tp_dist, sl_dist, time_stop):
    """One leg.  Arrays are the leg's bars in time order (python lists / arrays of float; ts as ints).
    Returns (entry_ts, entry_price, exit_ts, exit_price, reason); reason 'NOFILL' has NaN prices and ts = -1."""
    n = len(ts)
    nofill = (-1, np.nan, -1, np.nan, "NOFILL")
    # ---- 1. entry: running VWAP from the session start, first qualifying bar inside the window
    cum_pv, cum_v = 0.0, 0.0
    entry_i, entry_px = -1, np.nan
    for i in range(n):
        if ts[i] < session_start:
            continue                                      # before the session start: not part of the running VWAP
        cum_pv += cl[i] * vol[i]
        cum_v += vol[i]
        if entry_start <= ts[i] < entry_end:
            vwap = cum_pv / cum_v if cum_v > 0 else cl[i]
            if (side > 0 and cl[i] <= vwap) or (side < 0 and cl[i] >= vwap):
                entry_i, entry_px = i, cl[i]               # fill at this bar's close
                break
        if ts[i] >= entry_end:
            break
    if entry_i < 0:                                        # no quiet-hours trigger: open of the first bar at/after the end of the window
        for i in range(n):
            if ts[i] >= entry_end and ts[i] >= session_start:
                entry_i, entry_px = i, op[i]
                break
    if entry_i < 0:
        return nofill
    # ---- 2. bracket levels
    if side > 0:
        tp, sl = entry_px + tp_dist, entry_px - sl_dist
    else:
        tp, sl = entry_px - tp_dist, entry_px + sl_dist
    # ---- 3. monitor the bars AFTER the entry bar, up to and including the time-stop bar
    last_i = entry_i
    for i in range(entry_i + 1, n):
        if ts[i] > time_stop:
            break
        last_i = i
        if side > 0:
            if op[i] <= sl:
                return ts[entry_i], entry_px, ts[i], op[i], "SL"
            if op[i] >= tp:
                return ts[entry_i], entry_px, ts[i], op[i], "TP"
            if lo[i] <= sl:
                return ts[entry_i], entry_px, ts[i], sl, "SL"
            if hi[i] >= tp:
                return ts[entry_i], entry_px, ts[i], tp, "TP"
        else:
            if op[i] >= sl:
                return ts[entry_i], entry_px, ts[i], op[i], "SL"
            if op[i] <= tp:
                return ts[entry_i], entry_px, ts[i], op[i], "TP"
            if hi[i] >= sl:
                return ts[entry_i], entry_px, ts[i], sl, "SL"
            if lo[i] <= tp:
                return ts[entry_i], entry_px, ts[i], tp, "TP"
    return ts[entry_i], entry_px, ts[last_i], cl[last_i], "TIME"


def simulate(bars_df: pd.DataFrame, params_df: pd.DataFrame) -> pd.DataFrame:
    """All legs.  bars_df / params_df have the columns described at the top of this file.  Returns a DataFrame with OUT_COLUMNS."""
    b = bars_df.sort_values(["trade_id", "ts_ns"], kind="stable")
    ids = b["trade_id"].to_numpy()
    starts = np.searchsorted(ids, params_df["trade_id"].to_numpy(), side="left")
    ends = np.searchsorted(ids, params_df["trade_id"].to_numpy(), side="right")
    ts_all = b["ts_ns"].to_numpy(dtype=np.int64)
    arr = {c: b[c].to_numpy(dtype=np.float64) for c in ("open", "high", "low", "close", "volume")}
    rows = []
    for k, p in enumerate(params_df.itertuples(index=False)):
        s, e = starts[k], ends[k]
        res = simulate_one(ts_all[s:e].tolist(), arr["open"][s:e].tolist(), arr["high"][s:e].tolist(), arr["low"][s:e].tolist(),
                           arr["close"][s:e].tolist(), arr["volume"][s:e].tolist(), int(p.side), int(p.entry_start_ns), int(p.entry_end_ns),
                           int(p.session_start_ns), float(p.tp_dist), float(p.sl_dist), int(p.time_stop_ns))
        rows.append((int(p.trade_id),) + tuple(res))
    return pd.DataFrame(rows, columns=OUT_COLUMNS)
