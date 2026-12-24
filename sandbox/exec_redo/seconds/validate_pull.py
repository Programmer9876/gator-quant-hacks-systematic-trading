"""
validate_pull.py -- POST-HOLDOUT EXPLORATORY (exec_redo / seconds).  Read-only checks of the 1-second pull; prints a report.

  1. Spend: sum of the spend_log rows whose label starts with 'ohlcv1s ' and the number of requests.
  2. Coverage: trading days with at least one bar, per symbol and venue / combined; days with none; the trading days expected.
  3. Integrity: the NASDAQ-ONLY 1-second bars, rolled up to minutes, against the project's ohlcv-1m file (which is XNAS.ITCH only).
     Compared on regular-session minutes both sides have: share with identical open/high/low/close, and the total volume ratio.
  4. Combined series sanity: high >= open/close/low and low <= open/close, no duplicate seconds, no non-positive prices.
Run:  python sandbox/exec_redo/seconds/validate_pull.py
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3])); import src  # noqa: E401,F401  (memory guard)

from pathlib import Path

import numpy as np
import pandas as pd

from src.config import RAW_DB, TZ

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import combine_venues as cv  # noqa: E402
import pull_ohlcv1s as pl  # noqa: E402

SYMBOLS = cv.SYMBOLS


def load_all(sym, venue):
    files = sorted(cv.RAW.glob(f"{sym}_{venue}_*.parquet"))
    return pd.concat([pd.read_parquet(f) for f in files]) if files else pd.DataFrame()


def day_of(idx):
    return idx.tz_convert(TZ).strftime("%Y-%m-%d")


def main():
    led = pd.read_csv(pl.SPEND_LOG)
    mine = led[led["request"].astype(str).str.startswith(pl.PREFIX)]
    print(f"1. SPEND: {len(mine)} requests, ${mine['cost'].sum():.4f} under the 'ohlcv1s ' prefix (job cap ${pl.JOB_CAP_USD:.0f}); "
          f"project total ${led['cost'].sum():.2f}")

    sessions = pl.session_table()
    print(f"2. COVERAGE: {len(sessions)} trading days expected ({sessions['date'].iloc[0]} .. {sessions['date'].iloc[-1]})")
    nas_only = {}
    for sym in SYMBOLS:
        for venue in ("XNAS", "XNYS"):
            d = load_all(sym, venue)
            days = set(day_of(d.index)) if len(d) else set()
            files = len(list(cv.RAW.glob(f"{sym}_{venue}_*.parquet")))
            print(f"   {sym} {venue}: {files} month files, {len(d):,} bars, {len(days)} days with bars")
            if venue == "XNAS":
                nas_only[sym] = d
        comb = pd.concat([pd.read_parquet(f) for f in sorted(cv.COMBINED.glob(f"{sym}_*.parquet"))]) if cv.COMBINED.exists() else pd.DataFrame()
        if len(comb):
            c = comb[~comb["cross"]]
            days = set(day_of(pd.DatetimeIndex(c["ts_event"])))
            missing = sorted(set(sessions["date"]) - days)
            print(f"   {sym} COMBINED: {len(c):,} regular-session bars, {len(days)} days with bars, {len(missing)} expected days without: {missing[:8]}")
            ok = ((c["high"] >= c[["open", "close", "low"]].max(axis=1)) & (c["low"] <= c[["open", "close", "high"]].min(axis=1))).all()
            print(f"   {sym} COMBINED sanity: OHLC consistent={bool(ok)}, duplicate seconds={int(c['ts_event'].duplicated().sum())}, "
                  f"min price={c[['open','high','low','close']].min().min():.2f}, bars with volume<=0={int((c['volume'] <= 0).sum())}")

    print("3. INTEGRITY: Nasdaq-only 1-second bars rolled up to minutes vs data/raw/databento/ohlcv-1m (rth minutes)")
    for sym in SYMBOLS:
        s = nas_only[sym]
        if s.empty:
            continue
        s = s[day_of(s.index) >= "2018-05-01"].copy()
        t = s.index.tz_convert(TZ)
        s = s[(t.hour * 60 + t.minute >= 570) & (t.hour < 16)]               # regular-session minute starts 09:30 .. 15:59
        s["minute"] = s.index.floor("min")
        s = s.sort_index(kind="stable")
        agg = s.groupby("minute").agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"), volume=("volume", "sum"))
        m = pd.read_parquet(RAW_DB / "ohlcv-1m" / f"{sym}.parquet")
        m = m[m["rth"]].copy()
        m["minute"] = m["ts"].dt.tz_convert("UTC")
        m = m.set_index("minute")[["open", "high", "low", "close", "volume"]]
        both = agg.index.intersection(m.index)
        a, b = agg.loc[both], m.loc[both]
        same = ((a[["open", "high", "low", "close"]] - b[["open", "high", "low", "close"]]).abs() < 1e-9).all(axis=1)
        print(f"   {sym}: minutes in 1s-rollup {len(agg):,}, in 1m file {len(m):,}, common {len(both):,} "
              f"(only-1s {len(agg.index.difference(m.index))}, only-1m {len(m.index.difference(agg.index))}); "
              f"identical OHLC on {same.mean():.4%} of common minutes; volume ratio 1s/1m {a['volume'].sum() / b['volume'].sum():.5f}")


if __name__ == "__main__":
    main()
