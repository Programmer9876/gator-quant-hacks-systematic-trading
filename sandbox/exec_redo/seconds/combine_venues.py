"""
combine_venues.py -- POST-HOLDOUT EXPLORATORY (exec_redo / seconds).
Merge the two venues' 1-second bars (Nasdaq XNAS.ITCH + NYSE XNYS.PILLAR) into ONE 1-second bar series per symbol.

Input : data/raw/databento/ohlcv-1s/<SYM>_<XNAS|XNYS>_<YYYY-MM>.parquet     (made by pull_ohlcv1s.py)
Output: data/raw/databento/ohlcv-1s/combined/<SYM>_<YYYY-MM>.parquet
        columns: ts_event (UTC second start), open, high, low, close, volume, cross
        One row per second in which AT LEAST ONE of the two venues had a trade.

THE COMBINING CHOICE (second by second; "venue bars" = the bars of the two venues that share the same second):
  * volume = sum of the venue volumes.
  * high   = max of the venue highs.
  * low    = min of the venue lows.
  * close  = volume-weighted average of the venue closes: sum(close_v * volume_v) / sum(volume_v).
             If only one venue traded in that second its close is used unchanged (no rounding noise from x*v/v).
             The average can sit between two tick prices (e.g. 28.318); it always lies inside [low, high] (it is clipped
             to [low, high] to remove 1-ulp floating-point noise when both venues closed at the same price).
  * open   = the open of the venue that traded FIRST in the second, if that were known.  ohlcv-1s bars only carry the
             start of the second, not the time of the first trade inside it, so "first by time" is NOT available here.
             The rule therefore falls back to "first non-null venue open" with a FIXED venue order: the stock's PRIMARY
             LISTING venue first (MGM -> NYSE/XNYS.PILLAR, WYNN -> Nasdaq/XNAS.ITCH), the other venue only if the primary
             venue had no trade in that second.  The choice only matters for seconds where both venues traded; there the
             open is uncertain by less than one second.
  * cross  = True for the bar that starts at/after the session close (16:00:00, or 13:00:00 on early closes); only that one
             second was pulled.  It holds the closing-auction print when the auction printed inside that second (Nasdaq's
             usually does; NYSE's can print a little later, outside the pulled data, so it is often missing for MGM).
             The project's 1-minute bars stop at 15:59, so make_seconds_bars.py drops the cross bars by default
             (--include-close-cross keeps them).

What the two venues are (checked on 2018-07): the project's existing ohlcv-1m files are NASDAQ-ONLY (XNAS.ITCH): the XNAS
1-second volume of MGM sums to the 1-minute volume to within 30 shares.  The combined series adds NYSE (Pillar) prints, so
for MGM (NYSE-listed) the combined volume is ~2.7x the minute file's.  WYNN (Nasdaq-listed) has few or no XNYS.PILLAR prints,
so for WYNN the combined series is (almost) Nasdaq-only.  Neither is the whole consolidated tape (other exchanges, dark
pools, odd lots are missing), so a second can be absent here that has a consolidated trade.

Run:  python sandbox/exec_redo/seconds/combine_venues.py [--force]   (all months for MGM and WYNN; skips months already done
      from the same raw files: their size and date are kept in <SYM>_<YYYY-MM>.json next to the combined file)
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3])); import src  # noqa: E401,F401  (memory guard)

import functools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import RAW_DB
from src.lib import calendar as cal

SYMBOLS = ["MGM", "WYNN", "RRR", "BYD"]   # owner 01:15: hedge names added
PRIMARY_VENUE = {"MGM": "XNYS", "WYNN": "XNAS", "RRR": "XNAS", "BYD": "XNYS"}            # listing venue = first in the "first non-null open" rule
RAW = RAW_DB / "ohlcv-1s"
COMBINED = RAW / "combined"
OUT_COLS = ["ts_event", "open", "high", "low", "close", "volume", "cross"]


def combined_path(sym: str, month: str) -> Path:
    return COMBINED / f"{sym}_{month}.parquet"


def months_available() -> list:
    """Months ('YYYY-MM') for which BOTH venues have a raw file for both symbols."""
    sets = []
    for sym in SYMBOLS:
        for venue in ("XNAS", "XNYS"):
            sets.append({p.stem.split("_")[-1] for p in RAW.glob(f"{sym}_{venue}_*.parquet")})
    return sorted(set.intersection(*sets))


@functools.lru_cache(maxsize=None)
def close_ns_of(date_str: str) -> int:
    """Session close of a trading day as int64 UTC nanoseconds (project calendar: 16:00, or 13:00 on early closes)."""
    return int(cal.session_open_close(date_str)[1].tz_convert("UTC").as_unit("ns").value)


def combine_frames(frames: dict, primary: str) -> pd.DataFrame:
    """frames = {'XNAS': df, 'XNYS': df}, each with index ts_event (UTC) and open/high/low/close/volume.
    Returns the combined frame described at the top of this file."""
    parts = []
    for venue, df in frames.items():
        d = df.reset_index()
        d["rank"] = 0 if venue == primary else 1                  # primary listing venue first
        parts.append(d)
    allp = pd.concat(parts, ignore_index=True)
    if allp.empty:
        return pd.DataFrame({"ts_event": pd.Series(dtype="datetime64[ns, UTC]"), **{c: pd.Series(dtype="float64") for c in OUT_COLS[1:6]},
                             "cross": pd.Series(dtype="bool")})
    allp = allp.sort_values(["ts_event", "rank"], kind="stable")           # within a second the primary venue's row comes first
    allp["pv"] = allp["close"] * allp["volume"]
    g = allp.groupby("ts_event", sort=True)
    out = pd.DataFrame({"open": g["open"].first(), "high": g["high"].max(), "low": g["low"].min(),
                        "close_first": g["close"].first(), "pv": g["pv"].sum(), "volume": g["volume"].sum(), "n": g["open"].size()})
    # volume-weighted close; a lone venue keeps its own close exactly
    vw = out["pv"] / out["volume"].where(out["volume"] > 0)
    out["close"] = np.where(out["n"] == 1, out["close_first"], vw)
    out["close"] = out["close"].fillna(out["close_first"])                  # zero-volume safety net
    out["close"] = out["close"].clip(lower=out["low"], upper=out["high"])    # x*v/v style rounding can land 1 ulp outside [low, high]
    out = out[["open", "high", "low", "close", "volume"]].reset_index()
    out["volume"] = out["volume"].astype("int64")
    # flag the closing-auction second(s): bars that start at or after the session close
    et_day = out["ts_event"].dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d")
    close_ns = et_day.map(close_ns_of).to_numpy("int64")
    out["cross"] = out["ts_event"].dt.as_unit("ns").astype("int64").to_numpy() >= close_ns
    return out[OUT_COLS]


def raw_state(sym: str, month: str) -> list:
    """[size, modification time] of the two venue files of a symbol-month."""
    return [[f.st_size, f.st_mtime_ns] for f in [(RAW / f"{sym}_{v}_{month}.parquet").stat() for v in ("XNAS", "XNYS")]]


def build_month(sym: str, month: str) -> int:
    """Combine one symbol-month and write it, with a note about the raw files last. Returns the number of combined rows."""
    p, built_from = combined_path(sym, month), raw_state(sym, month)          # taken before the raw files are read
    frames = {v: pd.read_parquet(RAW / f"{sym}_{v}_{month}.parquet") for v in ("XNAS", "XNYS")}
    out = combine_frames(frames, PRIMARY_VENUE[sym])
    COMBINED.mkdir(parents=True, exist_ok=True)
    p.with_suffix(".json").unlink(missing_ok=True)
    out.to_parquet(p, index=False)
    p.with_suffix(".json").write_text(json.dumps(built_from), encoding="utf-8")
    return len(out)


def is_fresh(sym: str, month: str) -> bool:
    """True if the combined file was built from today's raw venue files. Being newer than them is not enough: a corrected raw file
    can carry an older date than the combined one."""
    p = combined_path(sym, month)
    try:
        return p.exists() and json.loads(p.with_suffix(".json").read_text(encoding="utf-8")) == raw_state(sym, month)
    except (FileNotFoundError, ValueError):
        return False


def ensure_combined(sym: str, month: str) -> Path:
    """Path of the combined file for a symbol-month, building it from the raw venue files if it is missing or they have changed."""
    if not is_fresh(sym, month):
        build_month(sym, month)
    return combined_path(sym, month)


def main():
    force = "--force" in sys.argv                      # rebuild every month even if the combined file looks up to date
    for month in months_available():
        for sym in SYMBOLS:
            if force:
                build_month(sym, month)
            else:
                ensure_combined(sym, month)
    print(f"combined files in {COMBINED}: {len(list(COMBINED.glob('*.parquet')))}")


if __name__ == "__main__":
    main()
