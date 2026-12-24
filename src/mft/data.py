"""Minute-bar data access for the intraday ("mft") study.  Owner: job mft_data.

What this module gives the rest of the study (contract C4)
-----------------------------------------------------------
load_minutes(stock)              regular-session 1-minute bars (Nasdaq venue only), ts in America/New_York
hour_usd_volume_5d(stock, ts)    CONSOLIDATED $ volume of the clock hour of ts, mean of the 5 previous sessions
hour_usd_volume_now(stock, ts)   same number (named for the order-sizing step, see note below)
avg_hour_usd_volume_5d(stock, ts) mean over the day's hours of the same thing (for the liquidity limit)
day_usd_volume_5d(stock, ts)     CONSOLIDATED $ volume of a whole session, mean of the 5 previous ones (market impact)
sigma_daily_20(stock, date)      std of the last 20 daily close-to-close log returns BEFORE `date`
sessions()                       one row per trading session (date, early_close, close time)
hour_volume_frame / day_volume_series / sigma_frame  the same numbers for every session at once (for vectorised backtests)
venue_shares()                   the Nasdaq-bars -> consolidated scaling factors, with their sample sizes
SPY is loaded (load_minutes, sigma_daily_20) but has no hourly or daily volume (no measured venue share): NaN.

Rules every function follows
----------------------------
* Past only.  A value for time ts uses sessions strictly BEFORE ts's date.  Nothing from the day of ts is used,
  not even the minutes before ts (simple and safe).  `python -m src.mft.data --selftest` truncates the raw data
  and checks that earlier answers do not change.
* Time zone.  A tz-aware ts is converted to New York time; a naive ts is taken as New York wall-clock time.
* "Clock hour" = the ET hour 9..15 of ts (ts before 09:30 counts as hour 9, ts after 16:00 as hour 15).  Hour 9
  holds only the 30 minutes 09:30-10:00, so its dollars are doubled to make an hourly RATE like the other hours.
  Hours that were not fully open (13:00-16:00 on the 18 early-close days) are skipped: the trailing mean is over the
  5 most recent sessions in which that hour was open.
* Units.  Dollars are price*volume of 1-minute bars (close*volume).  Volumes are scaled from the Nasdaq venue
  (XNAS, the only venue in the minute file) to the whole market by dividing by the MEASURED share of our bars in
  consolidated continuous volume (see venue_shares(): the study's sample days, 115 in 2018-2024 and 24 in 2025-26,
  closing cross taken out because the bars end at 15:59).  POINT IN TIME: the share applied to a session is the
  expanding median of the sample days of the same period strictly before it (venue_share_series()), never the
  whole-period median; before the first sample day the earliest available value is used and flagged.  This is the share table of
  results/tables/liquidity_holdout_venue_share.csv / liquidity_venue_shares.csv re-measured on what the bars hold;
  the printed XNAS shares themselves include the closing cross of WYNN and RRR and would understate their volume.
  Remaining error: about +-15% (the share varies from day to day; the interquartile range is in the summary).
* Early-close sessions (13:00 close) are found from the data (the share of all five symbols' dollar volume after
  13:00 is under 20%; normal days are above 27%) and checked against the 18 known dates in --selftest.  Bars after
  13:00 on those days are extended hours and are dropped.
* Caches live in sandbox/mft/data/ and are rebuilt automatically when the size or the date of a raw file changes (or
  CACHE_VERSION is bumped).

Input: data/raw/databento/ohlcv-1m/<SYMBOL>.parquet (Databento XNAS.ITCH ohlcv-1m, flag rth = 09:30-15:59 clock).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------- constants
ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw" / "databento" / "ohlcv-1m"
TABLES = ROOT / "results" / "tables"
CACHE_DIR = ROOT / "sandbox" / "mft" / "data"
NY = "America/New_York"

STOCKS = ("MGM", "WYNN", "RRR", "BYD")
SYMBOLS = STOCKS + ("SPY",)
HOURS = tuple(range(9, 16))                  # clock hours 9..15 ET
OPEN_MIN, FULL_CLOSE_MIN, EARLY_CLOSE_MIN = 570, 960, 780   # minutes after midnight
EARLY_CLOSE_LATE_SHARE = 0.20                # session is an early close if < 20% of $ volume comes after 13:00
VOL_SESSIONS = 5                             # trailing sessions for the hourly and the daily volume
SIGMA_WINDOW, SIGMA_MIN_OBS = 20, 10         # sigma_daily_20 needs at least 10 returns (NaN before that)
EPOCH = pd.Timestamp("1970-01-01")
EPOCH_ORD = date(1970, 1, 1).toordinal()
HOLDOUT_START_ORD = date(2025, 1, 1).toordinal() - EPOCH_ORD   # day number of the first 2025-26 session

# the 18 early closes in 2018-05..2026-09 (day after Thanksgiving, Dec 24, Jul 3 when it was a session)
KNOWN_EARLY_CLOSES = ("2018-07-03 2018-11-23 2018-12-24 2019-07-03 2019-11-29 2019-12-24 2020-11-27 2020-12-24 "
                      "2021-11-26 2022-11-25 2023-07-03 2023-11-24 2024-07-03 2024-11-29 2024-12-24 2025-07-03 "
                      "2025-11-28 2025-12-24").split()

CACHE_VERSION = 1                            # bump when _derive() changes; the marker file name carries it
_MARKER = CACHE_DIR / f"sessions_v{CACHE_VERSION}.parquet"   # the note next to it (.json) is written LAST by a build
_MEM: dict = {}                              # in-process memo: avoids re-reading files on every call


# ---------------------------------------------------------------- small helpers
def _present_symbols() -> list[str]:
    """Symbols whose raw file exists (SPY is optional, the four casinos are required)."""
    missing = [s for s in STOCKS if not (RAW_DIR / f"{s}.parquet").exists()]
    if missing:
        raise FileNotFoundError(f"raw minute files missing for {missing} in {RAW_DIR}")
    return [s for s in SYMBOLS if (RAW_DIR / f"{s}.parquet").exists()]


def _ny_parts(ts) -> tuple[int, int]:
    """(day number since 1970-01-01, minute of day) of ts in New York wall-clock time."""
    t = ts if isinstance(ts, pd.Timestamp) else pd.Timestamp(ts)
    if t.tzinfo is not None and getattr(t.tzinfo, "key", None) != NY:      # tz_convert is slow: skip if already NY
        t = t.tz_convert(NY)
    return date(t.year, t.month, t.day).toordinal() - EPOCH_ORD, t.hour * 60 + t.minute


ny_parts = _ny_parts      # public name for sibling modules (costs.py)


def _day_ord(day) -> int:
    """Day number of a date, 'YYYY-MM-DD' string or Timestamp (a tz-aware Timestamp is converted to NY time)."""
    return _ny_parts(day)[0]


def _atomic_write(df: pd.DataFrame, path: Path) -> None:
    """Write parquet to a temp file and rename, so a reader never sees a half-written file."""
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def _to_date_index(days) -> pd.DatetimeIndex:
    return pd.to_datetime(np.asarray(days, dtype="int64"), unit="D")


# ---------------------------------------------------------------- building the cache
def _read_raw(sym: str) -> pd.DataFrame:
    """Raw bars flagged rth (09:30-15:59 clock time): ts, open, high, low, close, volume (extended hours dropped)."""
    df = pd.read_parquet(RAW_DIR / f"{sym}.parquet", columns=["ts", "open", "high", "low", "close", "volume", "rth"])
    df = df[df["rth"]].drop(columns="rth").reset_index(drop=True)
    df["volume"] = df["volume"].astype("int64")
    return df


def _prep(df: pd.DataFrame) -> pd.DataFrame:
    """Add day (int days since 1970), mod (minute of day) and usd (close*volume)."""
    d = df.copy()
    d["day"] = (d["ts"].dt.tz_localize(None).dt.normalize() - EPOCH).dt.days.astype("int64")
    d["mod"] = (d["ts"].dt.hour * 60 + d["ts"].dt.minute).astype("int64")
    d["usd"] = d["close"] * d["volume"].astype("float64")
    return d


def _derive(raw: dict[str, pd.DataFrame]) -> dict:
    """Pure function: raw rth bars per symbol -> sessions table, clean minutes, hourly and daily tables.

    Everything about session d depends only on bars of day d (early-close test, hourly sums, daily OHLC), so the
    result for earlier sessions cannot change when later data is added (checked by --selftest).
    """
    prep = {s: _prep(df) for s, df in raw.items()}
    # --- sessions: early close = almost no dollar volume after 13:00 (all symbols pooled)
    tot = pd.concat({s: d.groupby("day")["usd"].sum() for s, d in prep.items()}, axis=1).fillna(0.0).sum(axis=1)
    late = pd.concat({s: d[d["mod"] >= EARLY_CLOSE_MIN].groupby("day")["usd"].sum() for s, d in prep.items()},
                     axis=1).reindex(tot.index).fillna(0.0).sum(axis=1)
    early = (late / tot) < EARLY_CLOSE_LATE_SHARE
    sess = pd.DataFrame({"day": tot.index.astype("int64"), "early_close": early.to_numpy(),
                         "late_share": (late / tot).to_numpy()})
    sess["close_min"] = np.where(sess["early_close"], EARLY_CLOSE_MIN, FULL_CLOSE_MIN)
    sess["date"] = _to_date_index(sess["day"])
    close_min = sess.set_index("day")["close_min"]
    # an hour is usable for the trailing volume only if it was fully open
    open_mask = np.array([(close_min.to_numpy() >= (h + 1) * 60) for h in HOURS]).T      # (n_sessions, 7)

    out = {"sessions": sess, "minutes": {}, "hourly": {}, "daily": {}}
    for s, d in prep.items():
        reg = d[d["mod"] < d["day"].map(close_min)]          # drop extended-hours bars on early-close days
        out["minutes"][s] = reg[["ts", "open", "high", "low", "close", "volume"]].reset_index(drop=True)
        # hourly $ (XNAS), hour 9 doubled to an hourly rate, NaN where the hour was not open
        hr = reg.groupby(["day", reg["mod"] // 60])["usd"].sum().unstack(fill_value=0.0)
        hr = hr.reindex(index=close_min.index, columns=list(HOURS), fill_value=0.0)
        hr[9] = hr[9] * 2.0
        hv = hr.to_numpy().copy()
        hv[~open_mask] = np.nan
        hourly = pd.DataFrame(hv, columns=[f"h{h}" for h in HOURS])
        hourly.insert(0, "day", close_min.index.astype("int64"))
        out["hourly"][s] = hourly
        # daily bars from the regular-session minutes (close = last bar of the session)
        g = reg.groupby("day")
        daily = pd.DataFrame({"open": g["open"].first(), "high": g["high"].max(), "low": g["low"].min(),
                              "close": g["close"].last(), "volume": g["volume"].sum(), "usd": g["usd"].sum()})
        daily = daily.reindex(close_min.index)
        daily["close"] = daily["close"].ffill()
        daily[["volume", "usd"]] = daily[["volume", "usd"]].fillna(0.0)
        daily.insert(0, "day", close_min.index.astype("int64"))
        out["daily"][s] = daily.reset_index(drop=True)
    return out


def _raw_state(syms) -> dict:
    """{symbol: [size, modification time]} of the raw files. A build saves it next to the marker."""
    return {s: [f.st_size, f.st_mtime_ns] for s in syms for f in [(RAW_DIR / f"{s}.parquet").stat()]}


def _cache_fresh() -> bool:
    """True if every cache file exists and the raw files are still the ones it was built from. Being newer than them is not
    enough: a corrected raw file can carry an older date than the cache."""
    try:
        syms = _present_symbols()
        files = [_MARKER] + [CACHE_DIR / f"{k}_{s}.parquet" for s in syms for k in ("minutes", "hourly", "daily")]
        built_from = json.loads(_MARKER.with_suffix(".json").read_text(encoding="utf-8"))
        return built_from == _raw_state(syms) and all(f.exists() for f in files)
    except (FileNotFoundError, ValueError):
        return False


class _BuildLock:
    """Tiny file lock so that parallel jobs do not all rebuild the cache at once."""

    def __init__(self):
        self.path = CACHE_DIR / ".build.lock"

    def __enter__(self):
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        while True:
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.close(fd)
                return self
            except FileExistsError:
                stale = time.time() - self.path.stat().st_mtime > 600 if self.path.exists() else False
                if stale or time.time() - t0 > 600:
                    try:
                        os.remove(self.path)
                    except OSError:
                        pass
                time.sleep(1.0)

    def __exit__(self, *exc):
        try:
            os.remove(self.path)
        except OSError:
            pass


def build_cache(force: bool = False) -> None:
    """Read the raw minute files once and write the cache (the note about the raw files last: only then is it complete)."""
    if not force and _cache_fresh():
        return
    with _BuildLock():
        if not force and _cache_fresh():          # another job built it while we waited
            return
        t0 = time.time()
        syms = _present_symbols()
        note, built_from = _MARKER.with_suffix(".json"), _raw_state(syms)      # taken before the raw files are read
        note.unlink(missing_ok=True)
        out = _derive({s: _read_raw(s) for s in syms})
        for s in syms:
            _atomic_write(out["minutes"][s], CACHE_DIR / f"minutes_{s}.parquet")
            _atomic_write(out["hourly"][s], CACHE_DIR / f"hourly_{s}.parquet")
            _atomic_write(out["daily"][s], CACHE_DIR / f"daily_{s}.parquet")
        _atomic_write(out["sessions"], _MARKER)
        note.write_text(json.dumps(built_from), encoding="utf-8")
        _MEM.clear()
        print(f"[mft.data] cache built for {syms} in {time.time() - t0:.1f}s -> {CACHE_DIR}", file=sys.stderr)


def _ensure() -> None:
    """Make sure the cache is fresh; checked once per process."""
    if not _MEM.get("checked"):
        build_cache()
        _MEM["checked"] = True


# ---------------------------------------------------------------- public: sessions and minutes
def sessions() -> pd.DataFrame:
    """One row per trading session: date (Timestamp), early_close (bool), close_min (780 or 960), late_share."""
    _ensure()
    if "sessions" not in _MEM:
        _MEM["sessions"] = pd.read_parquet(_MARKER)
    return _MEM["sessions"][["date", "early_close", "close_min", "late_share"]].copy()


def load_minutes(stock: str) -> pd.DataFrame:
    """Regular-session 1-minute bars of `stock` (Nasdaq venue only): columns ts (America/New_York), open, high,
    low, close, volume.  Sessions end at 16:00 (13:00 on early-close days).  The frame is shared by every caller in
    this process (shallow copy): do not modify values in place."""
    _ensure()
    key = ("minutes", stock)
    if key not in _MEM:
        _MEM[key] = pd.read_parquet(CACHE_DIR / f"minutes_{stock}.parquet")
    return _MEM[key].copy(deep=False)


# ---------------------------------------------------------------- venue share (XNAS -> consolidated)
def _share_obs(stock: str) -> pd.DataFrame:
    """One row per study sample day with a measured share (normal sessions, closing-cross fraction known): index date,
    columns period ('dev' = 2018-2024, 'post_dev' = 2025-26) and share = bar volume / (yfinance volume * (1 - cross))."""
    if ("obs", stock) in _MEM:
        return _MEM[("obs", stock)]
    det = pd.read_csv(TABLES / "liquidity_daily_detail.csv",
                      usecols=["date", "symbol", "period", "yf_volume", "close_cross_frac_of_day"])
    det["date"] = pd.to_datetime(det["date"])
    early = sessions().set_index("date")["early_close"]
    x = det[det["symbol"] == stock].set_index("date").join(daily_bars(stock)["volume"], how="inner")
    x = x[~early.reindex(x.index).fillna(False).to_numpy(dtype=bool)].dropna(subset=["close_cross_frac_of_day"]).sort_index()
    x["share"] = x["volume"] / (x["yf_volume"] * (1.0 - x["close_cross_frac_of_day"]))
    _MEM[("obs", stock)] = x
    return x


def venue_shares() -> pd.DataFrame:
    """Share of consolidated CONTINUOUS volume that our Nasdaq-venue minute bars (09:30-15:59) represent, per stock.

    Measured on the days of the liquidity study: our bar volume on the day divided by the consolidated volume
    of that day (yfinance, the study's denominator) after taking out the closing cross (the bars stop at 15:59, so
    they never hold the cross).  Median over the study's days: 'dev' = 115 days of 2018-2024, 'holdout' = the 24
    days of 2025-26 (the days of results/tables/liquidity_holdout_venue_share.csv).  Inputs: columns
    yf_volume, close_cross_frac_of_day of results/tables/liquidity_daily_detail.csv; early-close days and days
    without a cross measurement are left out.
    THESE ARE WHOLE-PERIOD MEDIANS, for reports and checks only.  The scaling used by the volume lookups is the
    point-in-time venue_share_series() below (expanding median of the sample days before each session).
    reported_dev / reported_holdout are the XNAS shares as printed by the study (they include the closing cross
    of the Nasdaq-listed names WYNN and RRR and ignore the cross in the consolidated figure); using them directly
    would put the consolidated day $ 23-46% too low for WYNN and RRR (2025-26) and 4-9% too high for MGM and BYD.
    """
    if "shares" in _MEM:
        return _MEM["shares"].copy()
    hold = pd.read_csv(TABLES / "liquidity_holdout_venue_share.csv").groupby("symbol")["xnas_share"].median()
    rep = pd.read_csv(TABLES / "liquidity_venue_shares.csv")
    rep = rep[rep["group_type"] == "all_dev"].set_index("symbol")["share_XNAS_median"]
    rows = {}
    for s in STOCKS:
        x = _share_obs(s)
        rows[s] = {"dev": x.loc[x["period"] == "dev", "share"].median(),
                   "holdout": x.loc[x["period"] == "post_dev", "share"].median(),
                   "dev_days": int((x["period"] == "dev").sum()), "holdout_days": int((x["period"] == "post_dev").sum()),
                   "reported_dev": rep[s], "reported_holdout": hold[s]}
    t = pd.DataFrame(rows).T
    t[["dev", "holdout", "reported_dev", "reported_holdout"]] = t[["dev", "holdout", "reported_dev",
                                                                     "reported_holdout"]].astype(float)
    if ((t[["dev", "holdout"]] <= 0.02) | (t[["dev", "holdout"]] > 1)).any().any() or t[["dev", "holdout"]].isna().any().any():
        raise ValueError("venue shares not usable:\n" + t.to_string())
    _MEM["shares"] = t
    return t.copy()


def venue_share_series(stock: str, day_ords) -> tuple[np.ndarray, np.ndarray]:
    """POINT-IN-TIME venue share for sessions given as day numbers: (share, fallback) arrays.

    share[i] = expanding median of the study's sample-day shares of the SAME period that lie strictly before
    day_ords[i] (dev sessions use dev sample days; 2025-26 sessions use 2025-26 sample days, because the Nasdaq
    share moved between the periods).  Nothing at or after the session's own date is used.
    fallback[i] is True where no earlier sample day existed: a dev session before the first sample day (2018-05-01 ..
    2018-06-01) takes the value of the FIRST sample day (the earliest available, not strictly past); a 2025-26 session
    before the first 2025-26 sample day (2025-01-02) takes the final development median (past data)."""
    key = ("share_pit", stock)
    if key not in _MEM:
        x = _share_obs(stock)
        out = {}
        for per in ("dev", "post_dev"):
            y = x[x["period"] == per]
            ords = np.array([_day_ord(d) for d in y.index], dtype="int64")
            med = np.array([np.median(y["share"].to_numpy()[:n]) for n in range(1, len(y) + 1)])
            out[per] = (ords, med)
        _MEM[key] = out
    pit = _MEM[key]
    d = np.asarray(day_ords, dtype="int64")
    dev_o, dev_m = pit["dev"]
    hol_o, hol_m = pit["post_dev"]
    n_dev, n_hol = np.searchsorted(dev_o, d, side="left"), np.searchsorted(hol_o, d, side="left")
    dev_v = dev_m[np.maximum(n_dev, 1) - 1]
    hol_v = np.where(n_hol > 0, hol_m[np.maximum(n_hol, 1) - 1], dev_m[-1])
    post = d >= HOLDOUT_START_ORD
    return np.where(post, hol_v, dev_v), np.where(post, n_hol == 0, n_dev == 0)


# ---------------------------------------------------------------- state: rolling volumes and volatility
def _trailing_state(days: np.ndarray, hourly_cons: np.ndarray, close: np.ndarray):
    """Rolling quantities 'after session i' (they include session i; lookups use i = last session BEFORE the date).

    usd5[i, h]  mean consolidated $ of clock hour h over the 5 most recent sessions <= i in which hour h was open
    sigma[i]    std (ddof 1) of daily log returns of sessions i-19..i, needs >= 10 returns, else NaN
    Row i only uses rows <= i, which --selftest checks by truncating the inputs.
    """
    usd5 = np.full(hourly_cons.shape, np.nan)
    for j in range(hourly_cons.shape[1]):
        s = pd.Series(hourly_cons[:, j]).dropna()
        usd5[s.index.to_numpy(), j] = s.rolling(VOL_SESSIONS, min_periods=VOL_SESSIONS).mean().to_numpy()
        col = pd.Series(usd5[:, j]).ffill()          # sessions where the hour was shut keep the last known value
        usd5[:, j] = col.to_numpy()
    ret = np.log(pd.Series(close)).diff()
    sigma = ret.rolling(SIGMA_WINDOW, min_periods=SIGMA_MIN_OBS).std(ddof=1).to_numpy()
    return usd5, sigma


def _state(stock: str) -> dict:
    """Arrays for one stock aligned to the session list (memoised)."""
    _ensure()
    key = ("state", stock)
    if key in _MEM:
        return _MEM[key]
    hourly = pd.read_parquet(CACHE_DIR / f"hourly_{stock}.parquet")
    daily = pd.read_parquet(CACHE_DIR / f"daily_{stock}.parquet")
    days = hourly["day"].to_numpy("int64")
    if stock in STOCKS:
        share = venue_share_series(stock, days)[0]    # point in time: sample days strictly before each session
    else:                                    # e.g. SPY: no measured share, so no consolidated volume (sigma still works)
        share = np.full(len(days), np.nan)
    cons = hourly[[f"h{h}" for h in HOURS]].to_numpy("float64") / share[:, None]
    usd5, sigma = _trailing_state(days, cons, daily["close"].to_numpy("float64"))
    daily_usd = daily["usd"].to_numpy("float64")
    day5 = pd.Series(daily_usd / share).rolling(VOL_SESSIONS, min_periods=VOL_SESSIONS).mean().to_numpy()   # after session i
    _MEM[key] = {"days": days, "usd5": usd5, "sigma": sigma, "share": share, "cons": cons,
                 "close": daily["close"].to_numpy("float64"), "daily_usd": daily_usd, "day5": day5}
    return _MEM[key]


def _last_session_before(days: np.ndarray, day_ord: int) -> int:
    """Index of the latest session strictly before day_ord (-1 if none)."""
    return int(np.searchsorted(days, day_ord, side="left")) - 1


# ---------------------------------------------------------------- public: volumes and volatility
def hour_usd_volume_5d(stock: str, ts) -> float:
    """Consolidated dollars traded in the clock hour of ts, averaged over the 5 previous sessions (past only).
    NaN during the first 5 sessions of the data (2018-05-01 .. 2018-05-07)."""
    st = _state(stock)
    day, mod = _ny_parts(ts)
    i = _last_session_before(st["days"], day)
    if i < 0:
        return float("nan")
    h = min(max(mod // 60, HOURS[0]), HOURS[-1])
    return float(st["usd5"][i, h - HOURS[0]])


def hour_usd_volume_now(stock: str, ts) -> float:
    """Trailing-5-session average $ volume of the clock hour we are trading in, past only: the denominator of the
    participation cap (orders).  By contract C4 this is the same quantity as hour_usd_volume_5d; it is a separate name so
    callers say which role the number plays.  Market impact uses day_usd_volume_5d instead: it goes with a DAILY volatility."""
    return hour_usd_volume_5d(stock, ts)


def day_usd_volume_5d(stock: str, ts) -> float:
    """Consolidated dollars traded per session, averaged over the 5 sessions before the date of ts (past only): the
    denominator of the market-impact term (costs).  NaN during the first 5 sessions of the data."""
    st = _state(stock)
    i = _last_session_before(st["days"], _ny_parts(ts)[0])
    return float("nan") if i < 0 else float(st["day5"][i])


def avg_hour_usd_volume_5d(stock: str, ts) -> float:
    """Mean over the seven clock hours of hour_usd_volume_5d: an 'average hour' of the day (about day$/6.5, with
    the opening half hour counted at its hourly rate).  The natural input of liquidity_limits (tier*hour$*6.5)."""
    st = _state(stock)
    day, _ = _ny_parts(ts)
    i = _last_session_before(st["days"], day)
    if i < 0:
        return float("nan")
    return float(np.mean(st["usd5"][i]))


def hour_volumes(ts, stocks=STOCKS, kind: str = "now") -> dict:
    """{stock: $} for several stocks at once, in the dict form used by contract C1 (kind 'now', '5d' or 'avg')."""
    f = {"now": hour_usd_volume_now, "5d": hour_usd_volume_5d, "avg": avg_hour_usd_volume_5d}[kind]
    return {s: f(s, ts) for s in stocks}


def sigma_daily_20(stock: str, day) -> float:
    """Std (ddof 1) of the last 20 daily close-to-close log returns that ended BEFORE `day` (returns through the
    previous session's close).  Daily close = last regular-session bar of the Nasdaq-venue minute file.  Needs at
    least 10 returns: NaN for sessions up to 2018-05-15.  `day` may be a date, a string or a timestamp."""
    return sigma_at_day(stock, _day_ord(day))


def sigma_at_day(stock: str, day_ord: int) -> float:
    """sigma_daily_20 for a day given as a day number (days since 1970-01-01); the fast path used by costs.py."""
    st = _state(stock)
    i = _last_session_before(st["days"], day_ord)
    return float("nan") if i < 0 else float(st["sigma"][i])


def sigma_at_days(stock: str, day_ords) -> np.ndarray:
    """Vectorised sigma_at_day for an array of day numbers."""
    st = _state(stock)
    i = np.searchsorted(st["days"], np.asarray(day_ords), side="left") - 1
    return np.where(i >= 0, st["sigma"][np.clip(i, 0, None)], np.nan)


def hour_volume_frame(stock: str) -> pd.DataFrame:
    """hour_usd_volume_5d for every session start: index = session date, columns = clock hours 9..15.
    Row d is what a call with a timestamp on date d returns (uses sessions before d only)."""
    st = _state(stock)
    prev = np.vstack([np.full((1, len(HOURS)), np.nan), st["usd5"][:-1]])
    return pd.DataFrame(prev, index=_to_date_index(st["days"]), columns=list(HOURS))


def day_volume_series(stock: str) -> pd.Series:
    """day_usd_volume_5d for every session date (value known before that session opens)."""
    st = _state(stock)
    prev = np.concatenate([[np.nan], st["day5"][:-1]])
    return pd.Series(prev, index=_to_date_index(st["days"]), name=f"day_usd5_{stock}")


def sigma_frame(stock: str) -> pd.Series:
    """sigma_daily_20 for every session date (value known before that session opens)."""
    st = _state(stock)
    prev = np.concatenate([[np.nan], st["sigma"][:-1]])
    return pd.Series(prev, index=_to_date_index(st["days"]), name=f"sigma20_{stock}")


def daily_bars(stock: str) -> pd.DataFrame:
    """Daily bars built from the regular-session minutes: index date, open, high, low, close, volume, usd (XNAS)."""
    _ensure()
    d = pd.read_parquet(CACHE_DIR / f"daily_{stock}.parquet")
    d.index = _to_date_index(d.pop("day"))
    return d


# ---------------------------------------------------------------- checks and summary
def _truncation_test(raw: dict[str, pd.DataFrame], cut: str) -> str:
    """Rebuild everything from bars before `cut` and compare with the full build for the same sessions."""
    full = _derive(raw)
    cut_ord = pd.Timestamp(cut).date().toordinal() - EPOCH_ORD
    part = _derive({s: df[df["ts"].dt.tz_localize(None) < pd.Timestamp(cut)] for s, df in raw.items()})
    n = len(part["sessions"])
    problems = []
    if not (full["sessions"].iloc[:n][["day", "early_close"]].reset_index(drop=True)
            .equals(part["sessions"][["day", "early_close"]].reset_index(drop=True))):
        problems.append("sessions differ")
    for s in part["hourly"]:
        a = full["hourly"][s].iloc[:n].reset_index(drop=True)
        b = part["hourly"][s].reset_index(drop=True)
        if not np.allclose(a.to_numpy(), b.to_numpy(), equal_nan=True):
            problems.append(f"{s} hourly differs")
        if not np.allclose(full["daily"][s].iloc[:n].to_numpy(), part["daily"][s].to_numpy(), equal_nan=True):
            problems.append(f"{s} daily differs")
        # the rolling state, with the venue shares applied
        if s in STOCKS:
            for tag, o in (("full", full), ("part", part)):
                days = o["hourly"][s]["day"].to_numpy("int64")
                share = venue_share_series(s, days)[0]
                cons = o["hourly"][s][[f"h{h}" for h in HOURS]].to_numpy("float64") / share[:, None]
                u, g = _trailing_state(days, cons, o["daily"][s]["close"].to_numpy("float64"))
                if tag == "full":
                    uf, gf = u[:n], g[:n]
                else:
                    if not (np.allclose(uf, u, equal_nan=True) and np.allclose(gf, g, equal_nan=True)):
                        problems.append(f"{s} rolling state differs")
    return ("PASS: nothing before %s changes when later bars are removed (%d sessions, %d symbols compared)"
            % (cut, n, len(part["hourly"]))) if not problems else "FAIL: " + "; ".join(problems)


def _independent_check(n: int = 60, seed: int = 1) -> str:
    """Recompute hour_usd_volume_5d, day_usd_volume_5d and sigma_daily_20 by brute force from load_minutes() for random
    inputs and compare with the fast lookups.  Only bars of sessions strictly before the date are touched."""
    rng = np.random.default_rng(seed)
    sess = sessions()
    full = sess[~sess["early_close"]]["date"].reset_index(drop=True)
    worst_v = worst_s = worst_d = 0.0
    done = 0
    for _ in range(n):
        s = STOCKS[rng.integers(len(STOCKS))]
        k = int(rng.integers(30, len(full)))                     # leaves >= 30 sessions of history
        d = full[k]
        h = int(rng.integers(9, 16))
        ts = pd.Timestamp(d.year, d.month, d.day, h, int(rng.integers(30 if h == 9 else 0, 60)), tz=NY)
        m = load_minutes(s)
        prior = m[m["ts"] < pd.Timestamp(d.year, d.month, d.day, tz=NY)]            # strictly earlier sessions
        day = prior["ts"].dt.normalize()
        hour_rows = prior[prior["ts"].dt.hour == h]
        daily = (hour_rows["close"] * hour_rows["volume"].astype(float)).groupby(day[hour_rows.index]).sum()
        # the 5 most recent sessions in which the hour was open (early closes lack hours >= 13)
        before = sess[sess["date"] < pd.Timestamp(d.year, d.month, d.day)]
        ok = before[before["close_min"] >= (h + 1) * 60].tail(VOL_SESSIONS)["date"]
        vals = []
        for dd in ok:
            share = venue_share_series(s, [_day_ord(dd)])[0][0]
            vals.append(daily.get(dd.tz_localize(NY), 0.0) * (2.0 if h == 9 else 1.0) / share)
        brute = float(np.mean(vals))
        fast = hour_usd_volume_5d(s, ts)
        worst_v = max(worst_v, abs(fast / brute - 1.0) if brute > 0 else abs(fast))
        day_usd = (prior["close"] * prior["volume"].astype(float)).groupby(day).sum()
        brute = float(np.mean([day_usd.get(dd.tz_localize(NY), 0.0) / venue_share_series(s, [_day_ord(dd)])[0][0]
                               for dd in before["date"].tail(VOL_SESSIONS)]))
        worst_d = max(worst_d, abs(day_usd_volume_5d(s, ts) / brute - 1.0))
        closes = prior.groupby(day)["close"].last().tail(SIGMA_WINDOW + 1)
        bs = float(np.log(closes).diff().dropna().std(ddof=1))
        worst_s = max(worst_s, abs(sigma_daily_20(s, d) / bs - 1.0))
        done += 1
    return (f"{'PASS' if max(worst_v, worst_s, worst_d) < 1e-9 else 'FAIL'}: brute-force vs fast lookups on {done} random "
            f"(stock, time) pairs: max relative difference hour volume {worst_v:.1e}, day volume {worst_d:.1e}, sigma {worst_s:.1e}")


def _early_close_check(sess: pd.DataFrame) -> str:
    found = sorted(sess.loc[sess["early_close"], "date"].dt.strftime("%Y-%m-%d"))
    ok = found == sorted(KNOWN_EARLY_CLOSES)
    gap = (sess.loc[~sess["early_close"], "late_share"].min(), sess.loc[sess["early_close"], "late_share"].max())
    return (f"{'PASS' if ok else 'FAIL'}: {len(found)} early-close sessions found, expected {len(KNOWN_EARLY_CLOSES)}; "
            f"highest late-share among early closes {gap[1]:.3f}, lowest among normal days {gap[0]:.3f} "
            f"(threshold {EARLY_CLOSE_LATE_SHARE})")


def _vs_yfinance() -> list[str]:
    """Sanity: our consolidated day $ (XNAS bars / share) and 20-day sigma against the yfinance daily file."""
    yf = pd.read_csv(ROOT / "data" / "ohlcv_daily.csv", usecols=["date", "ticker", "close", "dollar_volume"])
    lines = []
    for s in STOCKS:
        y = yf[yf["ticker"] == s].copy()
        y["date"] = pd.to_datetime(y["date"])
        y = y.set_index("date")
        st = _state(s)
        idx = _to_date_index(st["days"])
        mine = pd.DataFrame({"cons_est": st["daily_usd"] / st["share"], "close": st["close"]}, index=idx)
        j = mine.join(y, how="inner", rsuffix="_yf")
        for tag, m in (("2018-2024", j.index < "2025-01-01"), ("2025-26", j.index >= "2025-01-01")):
            r = (j.loc[m, "cons_est"] / j.loc[m, "dollar_volume"]).median()
            lines.append(f"  {s:4s} {tag:9s} median(our consolidated continuous day $ / yfinance day $) = {r:.2f}"
                         f"   (expected about 1 - closing-cross share, i.e. 0.80-0.94)")
        sy = np.log(y["close"]).diff().rolling(20, min_periods=10).std().shift(0)
        sm = pd.Series(st["sigma"], index=idx)
        jj = pd.concat([sm, sy], axis=1, join="inner").dropna()
        lines.append(f"  {s:4s} sigma20: corr with yfinance close-to-close sigma = {jj.corr().iloc[0, 1]:.3f}, "
                     f"median ratio {np.median(jj.iloc[:, 0] / jj.iloc[:, 1]):.3f}")
    return lines


def summary() -> str:
    """Text report with the real numbers (also written to sandbox/mft/data/data_summary.txt by main)."""
    _ensure()
    sess = sessions()
    out = ["== mft.data summary ==",
           f"sessions: {len(sess)} from {sess['date'].min().date()} to {sess['date'].max().date()}, "
           f"{int(sess['early_close'].sum())} early closes",
           _early_close_check(sess), "", "minute bars (regular session, Nasdaq venue):"]
    for s in _present_symbols():
        m = load_minutes(s)
        out.append(f"  {s:4s} {len(m):>9,d} bars  {m['ts'].min():%Y-%m-%d %H:%M} .. {m['ts'].max():%Y-%m-%d %H:%M}  "
                   f"median {m.groupby(m['ts'].dt.date).size().median():.0f} bars/day")
    out += ["", "share of consolidated continuous volume held by our Nasdaq-venue bars, WHOLE-PERIOD medians (report only; the",
            "scaling used is the point-in-time expanding median, see venue_share_series) next to the XNAS share as printed in the study (reported_*):",
            venue_shares().round(4).to_string(), "",
            "point-in-time share at the start of each year (expanding median of the sample days before it):"]
    for yr in range(2018, 2027):
        o = _day_ord(f"{yr}-01-02")
        out.append(f"  {yr}: " + "  ".join(f"{s} {venue_share_series(s, [o])[0][0]:.3f}" for s in STOCKS))
    out.append("")
    ts_a, ts_b = "2024-06-12 11:23", "2026-03-10 14:05"
    out.append(f"hour_usd_volume_5d (consolidated $ per hour) at {ts_a} / {ts_b} ET:")
    for s in STOCKS:
        out.append(f"  {s:4s} {hour_usd_volume_5d(s, pd.Timestamp(ts_a, tz=NY)) / 1e6:8.2f}M  "
                   f"{hour_usd_volume_5d(s, pd.Timestamp(ts_b, tz=NY)) / 1e6:8.2f}M   "
                   f"avg-hour {avg_hour_usd_volume_5d(s, pd.Timestamp(ts_a, tz=NY)) / 1e6:6.2f}M / "
                   f"{avg_hour_usd_volume_5d(s, pd.Timestamp(ts_b, tz=NY)) / 1e6:6.2f}M   "
                   f"sigma20 {sigma_daily_20(s, ts_a[:10]):.4f} / {sigma_daily_20(s, ts_b[:10]):.4f}")
    out.append("")
    out.append("median hourly $ by clock hour over 2022-2024 (consolidated, trailing-5 mean):")
    for s in STOCKS:
        f = hour_volume_frame(s).loc["2022":"2024"].median() / 1e6
        out.append(f"  {s:4s} " + "  ".join(f"{h}h:{f[h]:6.2f}M" for h in HOURS))
    out += ["", "sigma_daily_20 medians (daily vol): " + ", ".join(
        f"{s} {sigma_frame(s).median():.4f}" for s in STOCKS), "", "vs yfinance (data/ohlcv_daily.csv):"]
    out += _vs_yfinance()
    return "\n".join(out)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--build", action="store_true", help="force a rebuild of the cache")
    p.add_argument("--selftest", action="store_true", help="look-ahead truncation test (reads raw files, ~1 min)")
    a = p.parse_args(argv)
    build_cache(force=a.build)
    text = summary()
    if a.selftest:
        raw = {s: _read_raw(s) for s in _present_symbols()}
        text += "\n\nlook-ahead truncation test:\n  " + _truncation_test(raw, "2023-03-01")
        text += "\n  " + _truncation_test(raw, "2025-02-03")
        text += "\n\nindependent brute-force check:\n  " + _independent_check()
    print(text)
    (CACHE_DIR / "data_summary.txt").write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
