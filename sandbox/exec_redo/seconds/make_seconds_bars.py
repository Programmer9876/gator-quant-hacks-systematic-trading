"""
make_seconds_bars.py -- POST-HOLDOUT EXPLORATORY (exec_redo / seconds).
Turn the minute-bar parity files into their 1-SECOND twins, so the kernel (rule_x.py) can be run on seconds with exactly the same
interface.  (No script in this repository does that yet: nothing here reads the two files written below.)

Reads : sandbox/exec_redo/parity/params_minute.csv        (written by run_rule_x.py; one row per leg = one stock of one trade;
        needs trade_id, session_start_ns, time_stop_ns and either a 'symbol' column or parity/bars_minute.csv to identify the stock;
        exit_kind 'open' marks the forced exits, whose minute stop is later than 09:30 when the stock had no 09:30 bar)
        data/raw/databento/ohlcv-1s/combined/<SYM>_<YYYY-MM>.parquet   (one 1-second series per symbol, see combine_venues.py)
Writes: sandbox/exec_redo/parity/bars_second.csv     columns EXACTLY: trade_id,ts_ns,open,high,low,close,volume
            * ts_ns = START of the second, int64 nanoseconds UTC
            * for each leg: every second that has a trade, from 09:30:00 of the ENTRY session (session_start_ns) up to and
              including time_stop_ns (the last second of the planned exit session) - the same slice run_rule_x.slice_bars()
              takes from the minute bars
            * sorted by trade_id, then ts_ns
        sandbox/exec_redo/parity/params_second.csv   the same columns and rows as params_minute.csv, only time_stop_ns changed:
            * exit at the close (normal)      : last second of the exit session = session close - 1 s  (15:59:59, or 12:59:59 on
                                                early closes).  In the minute file this was close - 60 s (the last minute bar).
            * exit at the open (D48 forced)   : 09:30:00 of the exit session, or the first later second with a trade if the stock did
                                                not trade in that second (else the kernel would exit at the previous day's last price).
          The closing-auction second (16:00:00) is NOT in the bars (the minute bars stop at 15:59 too); --include-close-cross keeps it.
Seconds without any trade do not exist in the file (the kernel walks the bars that exist, like it does for minute bars).

Rows are written in chunks (memory guard), to a temporary file that is renamed when complete, so a reader never sees a half file.

Run:  python sandbox/exec_redo/seconds/make_seconds_bars.py [--include-close-cross] [--allow-missing]
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3])); import src  # noqa: E401,F401  (memory guard)

import argparse
import functools
import os
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import combine_venues as cv  # noqa: E402  (venue combining + calendar close times)

PARITY = HERE.parent / "parity"
PARAMS_IN, PARAMS_OUT = PARITY / "params_minute.csv", PARITY / "params_second.csv"
BARS_OUT = PARITY / "bars_second.csv"
BAR_COLS = ["trade_id", "ts_ns", "open", "high", "low", "close", "volume"]
TZ = "America/New_York"
NS = 10**9
CHUNK_ROWS = 400_000                   # rows collected in memory before they are appended to the CSV


# ---------------------------------------------------------------- the new time stops
def second_time_stop(ts_minute: int, exit_kind: str = "close") -> int:
    """Minute-file time stop (start of the last allowed minute bar) -> last allowed second.
    A forced exit at the open (stop at 09:30 ET, or exit_kind 'open') gives 09:30:00 of that day; otherwise the stop is the last minute
    bar of the exit session (close - 60 s) and the last second is close - 1 s.  Anything else is a surprise and stops the script."""
    t = pd.Timestamp(ts_minute, unit="ns", tz="UTC").tz_convert(TZ)
    if exit_kind == "open" or (t.hour, t.minute, t.second) == (9, 30, 0):
        return int(t.normalize().replace(hour=9, minute=30).as_unit("ns").value)
    close_ns = cv.close_ns_of(t.strftime("%Y-%m-%d"))
    if int(ts_minute) != close_ns - 60 * NS:
        raise ValueError(f"time stop {t} is neither 09:30 nor the last minute bar of its session (close - 60 s)")
    return close_ns - 1 * NS


# ---------------------------------------------------------------- the combined 1-second bars, month by month
@functools.lru_cache(maxsize=48)
def load_month(sym: str, month: str, keep_cross: bool):
    """Numpy arrays of one symbol-month of combined bars (ts int64 ns, open/high/low/close float64, volume int64)."""
    d = pd.read_parquet(cv.ensure_combined(sym, month))
    if not keep_cross:
        d = d[~d["cross"]]
    return {"ts": d["ts_event"].dt.as_unit("ns").astype("int64").to_numpy(), "open": d["open"].to_numpy("float64"),
            "high": d["high"].to_numpy("float64"), "low": d["low"].to_numpy("float64"), "close": d["close"].to_numpy("float64"),
            "volume": d["volume"].to_numpy("int64")}


def months_between(lo_ns: int, hi_ns: int) -> list:
    a = pd.Timestamp(lo_ns, unit="ns", tz="UTC").tz_convert(TZ)
    b = pd.Timestamp(hi_ns, unit="ns", tz="UTC").tz_convert(TZ)
    return [str(p) for p in pd.period_range(a.strftime("%Y-%m"), b.strftime("%Y-%m"), freq="M")]


def leg_bars(sym: str, lo_ns: int, hi_ns: int, keep_cross: bool, allow_missing: bool):
    """The leg's bars with lo_ns <= ts <= hi_ns as a dict of arrays (empty arrays if there are none)."""
    pieces = []
    for m in months_between(lo_ns, hi_ns):
        try:
            b = load_month(sym, m, keep_cross)
        except FileNotFoundError:
            if not allow_missing:
                raise
            continue
        a, z = np.searchsorted(b["ts"], lo_ns, side="left"), np.searchsorted(b["ts"], hi_ns, side="right")
        pieces.append({k: v[a:z] for k, v in b.items()})
    if not pieces:
        return {k: np.array([], dtype="int64" if k in ("ts", "volume") else "float64") for k in ("ts", "open", "high", "low", "close", "volume")}
    return {k: np.concatenate([p[k] for p in pieces]) for k in pieces[0]}


def first_traded_second(sym: str, open_ns: int, keep_cross: bool, allow_missing: bool) -> int:
    """Time stop of a forced exit at the open: the first second with a trade at or after 09:30:00 (open_ns) of that day."""
    day = pd.Timestamp(open_ns, unit="ns", tz="UTC").tz_convert(TZ).strftime("%Y-%m-%d")
    ts = leg_bars(sym, open_ns, cv.close_ns_of(day) - NS, keep_cross, allow_missing)["ts"]
    if len(ts) == 0 and not allow_missing:
        raise SystemExit(f"{sym} has no 1-second bar on {day}: the forced exit at that open has no price")
    return int(ts[0]) if len(ts) else open_ns


# ---------------------------------------------------------------- which stock is a leg?
def symbols_from_minute_bars(trade_ids: np.ndarray) -> dict:
    """Used only if params_minute.csv has no 'symbol' column (the kernel interface itself does not need one).
    Looks at the FIRST minute bar of every leg in parity/bars_minute.csv and finds which stock's minute file (MGM or WYNN) has exactly
    that bar (same start time and the same open/high/low/close).  A leg that matches neither or both stocks stops the script."""
    first = []
    for chunk in pd.read_csv(PARITY / "bars_minute.csv", chunksize=1_000_000):
        first.append(chunk.drop_duplicates("trade_id", keep="first"))
    first = pd.concat(first).drop_duplicates("trade_id", keep="first").set_index("trade_id")
    hits = {}
    for sym in cv.SYMBOLS:
        m = pd.read_parquet(cv.RAW.parent / "ohlcv-1m" / f"{sym}.parquet")
        m = m[m["rth"]].copy()
        m["ts_ns"] = m["ts"].dt.tz_convert("UTC").dt.as_unit("ns").astype("int64")
        m = m.drop_duplicates("ts_ns").set_index("ts_ns")[["open", "high", "low", "close"]]
        j = first.join(m, on="ts_ns", rsuffix="_m")
        ok = np.ones(len(j), dtype=bool)
        for c in ("open", "high", "low", "close"):
            ok &= np.isclose(j[c].to_numpy(float), j[c + "_m"].to_numpy(float), rtol=0, atol=1e-9)
        hits[sym] = pd.Series(ok, index=j.index)
    out = {}
    for tid in trade_ids:
        m = [s for s in cv.SYMBOLS if tid in hits[s].index and hits[s].loc[tid]]
        if len(m) != 1:
            raise SystemExit(f"cannot tell which stock trade_id {tid} is from its first minute bar (matches: {m}); add a 'symbol' column to params_minute.csv")
        out[tid] = m[0]
    return out


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--include-close-cross", action="store_true", help="keep the 16:00:00 closing-auction second (default: drop, like the minute bars)")
    ap.add_argument("--allow-missing", action="store_true", help="skip months whose 1-second files are not on disk instead of stopping")
    args = ap.parse_args()

    params = pd.read_csv(PARAMS_IN)
    need = {"trade_id", "session_start_ns", "time_stop_ns"}
    if not need <= set(params.columns):
        raise SystemExit(f"{PARAMS_IN.name} lacks columns {sorted(need - set(params.columns))}; has {list(params.columns)}")
    params = params.sort_values("trade_id", kind="stable").reset_index(drop=True)
    if params["trade_id"].duplicated().any():
        raise SystemExit("duplicate trade_id in params")
    # the stock of each leg: the 'symbol' column if there is one (it is NOT written to params_second.csv unless it was in the input)
    leg_symbol = params["symbol"] if "symbol" in params.columns else params["trade_id"].map(symbols_from_minute_bars(params["trade_id"].to_numpy()))

    kinds = params["exit_kind"] if "exit_kind" in params.columns else ["close"] * len(params)
    new_stop = [second_time_stop(ts, kind) for ts, kind in zip(params["time_stop_ns"].astype("int64"), kinds)]
    at_open = pd.to_datetime(new_stop, utc=True).tz_convert(TZ).strftime("%H:%M:%S") == "09:30:00"               # the forced exits
    new_stop = [first_traded_second(sym, stop, args.include_close_cross, args.allow_missing) if o else stop
                for sym, stop, o in zip(leg_symbol, new_stop, at_open)]
    out_params = params.copy()
    out_params["time_stop_ns"] = new_stop

    tmp = BARS_OUT.with_name(BARS_OUT.name + ".tmp")
    tmp.unlink(missing_ok=True)
    header, buf, n_buf, n_rows, empty_legs = True, [], 0, 0, []

    def flush():
        nonlocal header, buf, n_buf
        if buf:
            pd.concat(buf, ignore_index=True).to_csv(tmp, mode="a", header=header, index=False)
            header, buf, n_buf = False, [], 0

    for r, sym, stop in zip(params.itertuples(index=False), leg_symbol, out_params["time_stop_ns"]):
        b = leg_bars(sym, int(r.session_start_ns), int(stop), args.include_close_cross, args.allow_missing)
        n = len(b["ts"])
        if n == 0:
            empty_legs.append(int(r.trade_id))
            continue
        buf.append(pd.DataFrame({"trade_id": np.full(n, r.trade_id, dtype="int64"), "ts_ns": b["ts"], "open": b["open"], "high": b["high"],
                                 "low": b["low"], "close": b["close"], "volume": b["volume"]}))
        n_buf += n
        n_rows += n
        if n_buf >= CHUNK_ROWS:
            flush()
    flush()
    if header:                                              # no rows at all: still write a valid header-only file
        pd.DataFrame(columns=BAR_COLS).to_csv(tmp, index=False)
    os.replace(tmp, BARS_OUT)

    ptmp = PARAMS_OUT.with_name(PARAMS_OUT.name + ".tmp")
    out_params.to_csv(ptmp, index=False)
    os.replace(ptmp, PARAMS_OUT)

    print(f"legs {len(params)}; legs without any second bar {len(empty_legs)} {empty_legs[:10]}")
    print(f"bars_second.csv: {n_rows:,} rows, {BARS_OUT.stat().st_size / 1e6:.1f} MB; params_second.csv: {PARAMS_OUT.stat().st_size / 1e3:.1f} KB")


if __name__ == "__main__":
    main()
