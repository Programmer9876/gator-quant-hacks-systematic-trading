"""
step3b_liquidity_analysis.py  --  multi-venue liquidity / deployable-capacity analysis

WHAT THIS DOES (plain English)
  The Databento pull (src/step3a_liquidity_pull.py) saved, for ~140 sampled trading days, the TOP-10 order book of
  every U.S. stock exchange for MGM, WYNN, RRR and BYD around the 09:30 entry minute and the 16:00 close, plus
  1-minute trade bars per venue and the exchanges' auction-imbalance messages.  This script turns that into:

    a) the NBBO rebuilt across venues (best bid = highest venue bid, best ask = lowest venue ask; locked or
       crossed moments are flagged and left out), quoted half-spreads, and effective half-spreads from prints
    b) $ depth within 5 / 10 / 25 / 50 bps of mid, summed over venues, and each venue's share of it
    c) "walk the book" cost of marketable orders of $100k .. $5M per name: all venues together vs Nasdaq-only
       vs NYSE-only (as a fraction of cases the displayed 10 levels cannot fill the order = "exhausted")
    d) each venue's share of the consolidated volume, the off-exchange share, and opening / closing auction volume
    e) a DEPLOYABLE LIQUIDITY table (how many dollars per name, and so how big a strategy trade, can be done)
    f) a check of the project's cost model (fee + half-spread + 0.7 sigma sqrt(Q/ADV)) against (c)

READS (never writes any of these):
  data/liquidity/sample_plan.csv                       which days were sampled (day_type, year)
  data/raw/databento/book/<date>/<VENUE>_<am|pm>_1s.parquet        last top-10 book state of each second
  data/raw/databento/book/<date>/<VENUE>_<am|pm>_keyminute.parquet every book event, 09:30-09:31 / 15:59-16:00
  data/raw/databento/book/_coverage.csv                the pull's ledger (used to drop flagged-bad files)
  data/raw/databento/venue_trades/<date>/<VENUE>_1m.parquet / _auction.parquet   per-venue trades
  data/raw/databento/imbalance/<date>/<VENUE>_<am|pm>.parquet     auction imbalance messages
  data/ohlcv_daily.csv                                 consolidated (yfinance) daily volume
  data/half_spread.csv                                 the cost model's half-spreads
WRITES:
  results/tables/liquidity_*.csv     results/plots/liquidity_*.png     results/liquidity_study.md

MEMORY SAFETY (decision D31, notes/ANALYSIS_PLAN.md 'MEMORY SAFETY'):
  `import src` below installs the 4 GB per-process memory guard.  Every book file is read ONE AT A TIME and reduced to
  small arrays at once; the biggest object is one symbol-window of (venues x 3,600 seconds x 10 levels) ~ 16 MB.
  Nothing is ever concatenated across files except tiny per-day result tables.  The peak is printed at the end.

Run from the project root:
    python -m src.step3b_liquidity_analysis                 # everything
    python -m src.step3b_liquidity_analysis --max-days 6     # quick smoke test on 6 days (writes to a scratch dir)
    python -m src.step3b_liquidity_analysis --selftest       # only the hand-made-book checks

METHOD REFERENCES (full bibliographic entries in docs/data/liquidity_sources.md):
  Reg NMS Rule 611 (order protection, why the NBBO spans venues) - SEC Release 34-51808 (2005);
  square-root impact - Toth et al. (2011) Phys. Rev. X 1, 021006; Bouchaud et al. (2018) ch. on metaorder impact;
  Almgren, Thum, Hauptmann & Li (2005) Risk 18(7) (3/5 power temporary impact); Frazzini, Israel & Moskowitz (2018);
  Databento schema docs (mbp-10, trades, imbalance); Nasdaq TotalView-ITCH 5.0 spec (NOII) for the imbalance fields.
"""
from __future__ import annotations

import src  # noqa: F401  (importing anything from src installs the 4 GB memory guard - see src/_memguard.py)

import argparse
import ctypes
import math
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DATA, DEV_END, PLOTS, RAW_DB, RESULTS, TABLES, TZ

# =====================================================================================================================
# 1. SETTINGS
# =====================================================================================================================
BOOK_DIR = RAW_DB / "book"
TRADES_DIR = RAW_DB / "venue_trades"
IMB_DIR = RAW_DB / "imbalance"
COVERAGE_CSV = BOOK_DIR / "_coverage.csv"
PLAN_CSV = DATA / "liquidity" / "sample_plan.csv"
OHLCV_CSV = DATA / "ohlcv_daily.csv"
HALF_SPREAD_CSV = DATA / "half_spread.csv"
FINRA_SUMMARY_CSV = DATA / "liquidity" / "name_volume_summary.csv"
STUDY_MD = RESULTS / "liquidity_study.md"

SYMBOLS = ["MGM", "WYNN", "RRR", "BYD"]
# Primary listing venue of each name (SEC company_tickers_exchange.json, see docs/data/liquidity_sources.md section 0):
# MGM and BYD are NYSE-listed, WYNN and RRR are Nasdaq-listed.  The listing venue runs the opening and closing auction.
LISTING_VENUE = {"MGM": "XNYS", "BYD": "XNYS", "WYNN": "XNAS", "RRR": "XNAS"}

# Same order as the pull's VENUE_TIERS.  A venue's first available day is the pull's own VENUES table.
VENUE_ORDER = ["XNAS", "XNYS", "ARCX", "BATS", "EDGX", "EDGA", "BATY", "XPSX", "XBOS", "XASE",
               "MEMX", "XCHI", "EPRL", "IEXG", "XCIS"]
VENUE_FIRST_DAY = {v: "2018-05-01" for v in VENUE_ORDER}
NEW_VENUES = ["MEMX", "XCHI", "EPRL", "IEXG", "XCIS"]      # Databento has no feed for these before 2023-03-28
VENUE_FIRST_DAY.update({v: "2023-03-28" for v in NEW_VENUES})
VENUE_LABEL = {"XNAS": "Nasdaq", "XNYS": "NYSE", "ARCX": "NYSE Arca", "BATS": "Cboe BZX", "EDGX": "Cboe EDGX",
               "EDGA": "Cboe EDGA", "BATY": "Cboe BYX", "XPSX": "Nasdaq PSX", "XBOS": "Nasdaq BX/Texas",
               "XASE": "NYSE American", "MEMX": "MEMX", "XCHI": "NYSE Chicago/Texas", "EPRL": "MIAX Pearl",
               "IEXG": "IEX", "XCIS": "NYSE National"}
# Venue groups used for the stacked charts / short tables (<= 6 colours; the full venue split is in the CSVs).
VENUE_GROUP = {"XNAS": "Nasdaq", "XNYS": "NYSE", "ARCX": "NYSE Arca", "BATS": "Cboe (4 venues)",
               "EDGX": "Cboe (4 venues)", "EDGA": "Cboe (4 venues)", "BATY": "Cboe (4 venues)",
               "XPSX": "Other lit", "XBOS": "Other lit", "XASE": "Other lit", "MEMX": "Other lit",
               "XCHI": "Other lit", "EPRL": "Other lit", "IEXG": "Other lit", "XCIS": "Other lit"}
GROUP_ORDER = ["Nasdaq", "NYSE", "NYSE Arca", "Cboe (4 venues)", "Other lit"]

SIZES = [100_000, 250_000, 500_000, 1_000_000, 2_000_000, 5_000_000]    # marketable order sizes, $ per name
BANDS = [5, 10, 25, 50]                                                   # depth bands, bps of mid
CAP_BPS = [10, 25]                                                        # "order costing <= X bps" capacity levels
ROUND_LOT = 100                                                           # shares; for the round-lot NBBO variant

# --- time grids.  A grid LABEL is a whole second; the book "at label G" is the last snapshot whose 1-second bucket
#     is <= G, i.e. the book at the END of second G.  AM: 09:30:00 .. 10:29:59 (3,600 labels).  PM: 15:30:00 ..
#     15:59:58 (1,799 labels; 15:59:59 is left out so the closing-cross build-up at 16:00 never leaks in).
WINDOWS = {"am": ("09:30:00", 3600), "pm": ("15:30:00", 1799)}
OPEN_MIN = slice(0, 59)          # labels 09:30:00 .. 09:30:58   = the fill minute 09:30-09:31
CLOSE_MIN = slice(1740, 1799)    # labels 15:59:00 .. 15:59:58   = the last minute before the close
PROFILE_IDX = {"am": np.arange(30, 3600, 60), "pm": np.arange(30, 1799, 60)}   # mid-minute marks for time profiles
# the five marks after a fill time of the intraday study, whose cost model charges their mean (src/mft/costs.py): 10:00-10:04,
# 15:30-15:34, and 10:25-10:29 for the 10:30 fill (the morning window ends there)
FILL_MARKS = {"am": {"1000": slice(30, 35), "1025": slice(55, 60)}, "pm": {"1530": slice(0, 5)}}
WHEN_SLICE = {"open": ("am", OPEN_MIN), "close": ("pm", CLOSE_MIN)}

DEV_END_TS = pd.Timestamp(DEV_END)

# Cost-model constants (src/lib/costs.py defaults) - read from the module so a change there flows through.
try:
    from src.lib.costs import CostModel, load_half_spreads
except Exception:                                                        # pragma: no cover - only if the lib is broken
    CostModel, load_half_spreads = None, None


# =====================================================================================================================
# 2. SMALL HELPERS
# =====================================================================================================================
def peak_memory_mb() -> tuple[float, float]:
    """(peak working set, peak commit/pagefile) of THIS process in MB, from the Windows API (no extra packages)."""
    if os.name != "nt":
        return float("nan"), float("nan")

    class PMC(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]

    k32, psapi = ctypes.windll.kernel32, ctypes.windll.psapi
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(PMC), ctypes.c_ulong]
    pmc = PMC()
    pmc.cb = ctypes.sizeof(PMC)
    if not psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
        return float("nan"), float("nan")
    return pmc.PeakWorkingSetSize / 1e6, pmc.PeakPagefileUsage / 1e6


def to_epoch_s(ts: pd.Series) -> np.ndarray:
    """tz-aware pandas timestamps -> whole seconds since 1970-01-01 UTC (int64 numpy array)."""
    utc = ts.dt.tz_convert("UTC").dt.tz_localize(None)
    return utc.to_numpy(dtype="datetime64[s]").astype("int64")


def to_epoch_ns(ts: pd.Series) -> np.ndarray:
    """tz-aware pandas timestamps -> nanoseconds since 1970-01-01 UTC (int64 numpy array)."""
    utc = ts.dt.tz_convert("UTC").dt.tz_localize(None)
    return utc.to_numpy(dtype="datetime64[ns]").astype("int64")


def day_epoch_s(date_str: str, hms: str) -> int:
    """Epoch seconds of `date_str hms` in New York time (handles daylight saving)."""
    return int(pd.Timestamp(f"{date_str} {hms}", tz=TZ).timestamp())


def quantile_or_nan(a, q):
    a = np.asarray(a, dtype="float64")
    a = a[np.isfinite(a)]
    return float(np.quantile(a, q)) if len(a) else float("nan")


def nanmean0(a):
    """mean of the finite entries, NaN if none (no numpy warning)."""
    a = np.asarray(a, dtype="float64")
    a = a[np.isfinite(a)]
    return float(a.mean()) if len(a) else float("nan")


def nanmedian0(a):
    a = np.asarray(a, dtype="float64")
    a = a[np.isfinite(a)]
    return float(np.median(a)) if len(a) else float("nan")


# =====================================================================================================================
# 3. LOADING ONE VENUE'S BOOK FILE  ->  per-symbol arrays on the 1-second grid
# =====================================================================================================================
LEVEL_COLS = {f: [f"{f}_{lvl:02d}" for lvl in range(10)] for f in ("bid_px", "bid_sz", "ask_px", "ask_sz")}


def _matrix(df: pd.DataFrame, names: list, fill: float) -> np.ndarray:
    """(rows, 10) float64 matrix of the 10 level columns.  A column the file does not have (levels 1-9 of IEX's
    top-of-book-only feed) is filled with `fill`."""
    out = np.full((len(df), len(names)), fill, dtype="float64")
    for j, c in enumerate(names):
        if c in df.columns:
            out[:, j] = df[c].to_numpy(dtype="float64", na_value=np.nan)
    return out


def load_venue_window(path: Path, grid: np.ndarray) -> dict:
    """One venue's 1-second snapshot file -> {symbol: (bid_px, bid_sz, ask_px, ask_sz)}, each (T, 10), as of every
    grid second (the last snapshot at or before it - a quiet second keeps the previous book, which is exact because the
    feed publishes every change).  Before the venue's first snapshot of the window the state is UNKNOWN: price NaN,
    size 0 (so that venue simply contributes nothing there - a lower bound on depth, see the study's caveats)."""
    df = pd.read_parquet(path)
    out = {}
    if len(df) == 0:
        return out
    t = to_epoch_s(df["ts_1s"])
    bpx, bsz = _matrix(df, LEVEL_COLS["bid_px"], np.nan), _matrix(df, LEVEL_COLS["bid_sz"], 0.0)
    apx, asz = _matrix(df, LEVEL_COLS["ask_px"], np.nan), _matrix(df, LEVEL_COLS["ask_sz"], 0.0)
    sym_arr = df["symbol"].to_numpy()
    for sym in np.unique(sym_arr):
        rows = np.flatnonzero(sym_arr == sym)
        order = np.argsort(t[rows], kind="stable")
        rows, ts = rows[order], t[rows][order]
        idx = np.searchsorted(ts, grid, side="right") - 1          # last snapshot at or before each grid second
        known = idx >= 0
        take = rows[np.maximum(idx, 0)]
        b_px, b_sz, a_px, a_sz = bpx[take].copy(), bsz[take].copy(), apx[take].copy(), asz[take].copy()
        for arr_px, arr_sz in ((b_px, b_sz), (a_px, a_sz)):
            arr_px[~known] = np.nan
            arr_sz[~known] = 0.0
            dead = ~(arr_sz > 0) | ~np.isfinite(arr_px) | (arr_px <= 0)     # a level without size is not a quote
            arr_px[dead] = np.nan
            arr_sz[dead] = 0.0
        out[str(sym)] = (np.round(b_px, 4), b_sz, np.round(a_px, 4), a_sz)
    return out


def load_window_books(date_str: str, window: str, exclude: set) -> dict:
    """All venues' books of one day-window, grouped per symbol.

    Returns {symbol: {"venues": [...], "bid_px": (V,T,10), "bid_sz": ..., "ask_px": ..., "ask_sz": ...}} (empty dict if
    no venue file exists).  `exclude` holds (date, venue, window) files the pull's ledger flags as bad (crossed >5% of the
    time / Databento 'degraded' day) - they are left out of the consolidated book.  Files are read ONE AT A TIME."""
    start_hms, n = WINDOWS[window]
    grid = day_epoch_s(date_str, start_hms) + np.arange(n, dtype="int64")
    venues, per_sym = [], {s: [] for s in SYMBOLS}
    for v in VENUE_ORDER:
        path = BOOK_DIR / date_str / f"{v}_{window}_1s.parquet"
        if (date_str, v, window) in exclude or not path.exists():
            continue
        try:
            states = load_venue_window(path, grid)
        except Exception as e:                                      # unreadable file: skip it, never stop the study
            print(f"  WARNING: cannot read {path.name} on {date_str}: {type(e).__name__}: {e}")
            continue
        venues.append(v)
        for s in SYMBOLS:
            per_sym[s].append(states.get(s))
    if not venues:
        return {}
    out = {}
    empty = (np.full((n, 10), np.nan), np.zeros((n, 10)), np.full((n, 10), np.nan), np.zeros((n, 10)))
    for s in SYMBOLS:
        parts = [p if p is not None else empty for p in per_sym[s]]
        out[s] = {"venues": venues,
                  "bid_px": np.stack([p[0] for p in parts]), "bid_sz": np.stack([p[1] for p in parts]),
                  "ask_px": np.stack([p[2] for p in parts]), "ask_sz": np.stack([p[3] for p in parts]),
                  "has_symbol": np.array([p is not None for p in per_sym[s]])}
    return out


# =====================================================================================================================
# 4. CONSOLIDATED-BOOK MATHS  (pure numpy functions; checked against hand-made books by selftest())
# =====================================================================================================================
def drop_self_crossed(bk: dict) -> int:
    """A venue whose OWN best bid >= its OWN best ask at an instant (a stale order the venue never removed) is not a
    usable quote: blank that venue at that instant.  Returns how many venue-instants were blanked."""
    b0, a0 = bk["bid_px"][:, :, 0], bk["ask_px"][:, :, 0]
    bad = np.isfinite(b0) & np.isfinite(a0) & (b0 >= a0)
    if bad.any():
        for k in ("bid_px", "ask_px"):
            bk[k][bad] = np.nan
        for k in ("bid_sz", "ask_sz"):
            bk[k][bad] = 0.0
    return int(bad.sum())


def best_prices(bid_px: np.ndarray, ask_px: np.ndarray):
    """NBBO across venues from (V, T) best prices: best bid = max over venues, best ask = min over venues (NaN if none)."""
    bb = np.where(np.isfinite(bid_px), bid_px, -np.inf).max(axis=0)
    ba = np.where(np.isfinite(ask_px), ask_px, np.inf).min(axis=0)
    bb = np.where(np.isfinite(bb), bb, np.nan)
    ba = np.where(np.isfinite(ba), ba, np.nan)
    return bb, ba


def nbbo_status(bb: np.ndarray, ba: np.ndarray) -> np.ndarray:
    """0 = fine (bid < ask), 1 = locked (bid == ask), 2 = crossed (bid > ask), 3 = a side is missing."""
    status = np.full(bb.shape, 3, dtype="int8")
    both = np.isfinite(bb) & np.isfinite(ba)
    status[both & (bb < ba)] = 0
    status[both & (bb == ba)] = 1
    status[both & (bb > ba)] = 2
    return status


def round_lot_best(px: np.ndarray, sz: np.ndarray, min_shares: int = ROUND_LOT) -> np.ndarray:
    """(V, T, 10) -> (V, T): the price of the first level holding at least `min_shares` (NaN if none).  This ignores
    odd-lot-only price levels (e.g. a 1-share bid), which the official consolidated quote ignored."""
    ok = (sz >= min_shares) & np.isfinite(px)
    first = ok.argmax(axis=2)
    best = np.take_along_axis(px, first[..., None], axis=2)[..., 0]
    return np.where(ok.any(axis=2), best, np.nan)


def half_spread_bps(bb: np.ndarray, ba: np.ndarray) -> np.ndarray:
    """Quoted half-spread in bps of mid = (ask - bid) / (ask + bid) * 1e4."""
    return (ba - bb) / (ba + bb) * 1e4


def depth_by_venue(px: np.ndarray, sz: np.ndarray, mid: np.ndarray, band_bps: float, side: str) -> np.ndarray:
    """$ displayed within `band_bps` of mid on one side, per venue: (V, T, 10) prices/sizes, (T,) mid -> (V, T).
    side 'bid': bid levels priced >= mid*(1 - band); side 'ask': ask levels <= mid*(1 + band)."""
    m = mid[None, :, None]
    if side == "bid":
        inside = px >= m * (1.0 - band_bps / 1e4) - 1e-9
    else:
        inside = px <= m * (1.0 + band_bps / 1e4) + 1e-9
    inside &= np.isfinite(px) & (sz > 0)
    return np.where(inside, np.nan_to_num(px) * sz, 0.0).sum(axis=2)


def depth_censored(px: np.ndarray, sz: np.ndarray, mid: np.ndarray, band_bps: float) -> np.ndarray:
    """(T,) True where some venue shows all 10 levels and its 10th level is still inside the band - i.e. there may be
    more liquidity inside the band than the top-10 snapshot can show, so the depth number is a lower bound."""
    full = sz[:, :, 9] > 0
    far = np.abs(px[:, :, 9] / mid[None, :] - 1.0) * 1e4
    return (full & np.isfinite(far) & (far <= band_bps)).any(axis=0)


def _pool_and_sort(px: np.ndarray, sz: np.ndarray, side: str):
    """Flatten (V, T, 10) -> (T, V*10) and sort every instant best-price-first (asks ascending, bids descending).
    Returns sorted prices, sorted sizes, and the number of real levels per instant."""
    t = px.shape[1]
    p = np.transpose(px, (1, 0, 2)).reshape(t, -1)
    s = np.transpose(sz, (1, 0, 2)).reshape(t, -1)
    valid = np.isfinite(p) & (s > 0)
    key = np.where(valid, p if side == "ask" else -p, np.inf)
    order = np.argsort(key, axis=1, kind="stable")
    ps = np.take_along_axis(np.where(valid, p, 0.0), order, axis=1)
    ss = np.take_along_axis(np.where(valid, s, 0.0), order, axis=1)
    return ps, ss, valid.sum(axis=1)


def walk_costs(px: np.ndarray, sz: np.ndarray, mid: np.ndarray, sizes, side: str):
    """Walk the displayed book with a marketable order.

    px, sz : (V, T, 10) levels of ONE side ('ask' = a buy order lifts offers; 'bid' = a sell order hits bids), already
             restricted to the venues whose liquidity the order may use.
    mid    : (T,) NBBO mid the cost is measured against.
    sizes  : dollar sizes.
    Returns cost_bps (S, T) = (VWAP fill price / mid - 1) * 1e4 for a buy, (1 - VWAP / mid) * 1e4 for a sell,
    with NaN where the displayed book is exhausted; and exhausted (S, T) bool."""
    ps, ss, n_valid = _pool_and_sort(px, sz, side)
    cum_n = np.cumsum(ps * ss, axis=1)
    cum_s = np.cumsum(ss, axis=1)
    t = ps.shape[0]
    rows = np.arange(t)
    total_n = cum_n[:, -1] if cum_n.shape[1] else np.zeros(t)
    cost = np.full((len(sizes), t), np.nan)
    exhausted = np.zeros((len(sizes), t), dtype=bool)
    sign = 1.0 if side == "ask" else -1.0
    for i, notional in enumerate(sizes):
        exh = (total_n < notional) | (n_valid == 0)
        k = (cum_n < notional).sum(axis=1)                          # levels consumed completely
        k_prev = np.maximum(k - 1, 0)
        prev_n = np.where(k > 0, cum_n[rows, k_prev], 0.0)
        prev_s = np.where(k > 0, cum_s[rows, k_prev], 0.0)
        k_c = np.minimum(k, ps.shape[1] - 1)
        with np.errstate(divide="ignore", invalid="ignore"):
            partial = (notional - prev_n) / ps[rows, k_c]
            vwap = notional / (prev_s + partial)
            c = sign * (vwap / mid - 1.0) * 1e4
        c[exh] = np.nan
        cost[i] = c
        exhausted[i] = exh
    return cost, exhausted


def max_notional_for_cost(px: np.ndarray, sz: np.ndarray, mid: np.ndarray, cap_bps: float, side: str):
    """Largest marketable order ($) whose average fill price stays within `cap_bps` of mid (walking the displayed book).
    Returns (max_notional (T,), book_limited (T,) bool).  0 where even the best level is farther than the cap;
    book_limited is True where the whole visible book fits under the cap (the true capacity is then larger)."""
    ps, ss, n_valid = _pool_and_sort(px, sz, side)
    t, width = ps.shape
    rows = np.arange(t)
    cum_n = np.cumsum(ps * ss, axis=1)
    cum_s = np.cumsum(ss, axis=1)
    sign = 1.0 if side == "ask" else -1.0
    real = np.arange(width)[None, :] < n_valid[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        vwap_j = cum_n / cum_s
        cost_j = sign * (vwap_j / mid[:, None] - 1.0) * 1e4
    ok = real & (cost_j <= cap_bps + 1e-12)
    j = ok.sum(axis=1)                                              # levels fully inside the cap (cost is monotone in j)
    full_book = (j == n_valid) & (n_valid > 0)
    last_n = np.where(j > 0, cum_n[rows, np.maximum(j - 1, 0)], 0.0)
    last_s = np.where(j > 0, cum_s[rows, np.maximum(j - 1, 0)], 0.0)
    p_next = ps[rows, np.minimum(j, width - 1)]
    target = mid * (1.0 + sign * cap_bps / 1e4)                     # the average price we must not pass
    with np.errstate(divide="ignore", invalid="ignore"):
        # add x shares at p_next so that (last_n + p_next x) / (last_s + x) = target
        x = (target * last_s - last_n) / (p_next - target)
        extra = np.where((j > 0) & ~full_book & np.isfinite(x) & (x > 0), p_next * x, 0.0)
        # the best level alone is already beyond the cap -> nothing can be bought at that average price
    result = np.where(full_book, cum_n[rows, np.minimum(np.maximum(n_valid - 1, 0), width - 1)], last_n + extra)
    result = np.where(n_valid == 0, 0.0, result)
    return result, full_book


def _ref_walk(levels, notional, mid, side):
    """Slow, obviously-correct reference for the tests: levels = [(price, shares), ...] of one side."""
    lv = sorted(levels, key=lambda x: x[0], reverse=(side == "bid"))
    left, shares, spent = notional, 0.0, 0.0
    for p, s in lv:
        take = min(left / p, s)
        shares += take
        spent += take * p
        left -= take * p
        if left <= 1e-9:
            break
    if left > 1e-6:
        return float("nan")
    vwap = spent / shares
    return ((vwap / mid - 1.0) if side == "ask" else (1.0 - vwap / mid)) * 1e4


def selftest() -> None:
    """Hand-made books: NBBO, locked/crossed flags, depth within bands, walk-the-book cost, capacity."""
    # --- two venues, one symbol, one instant.  asks: V1 10.01x100, 10.03x100 ; V2 10.02x200 ; bids: V1 9.99x300, V2 9.98x50
    nan = np.nan
    bid_px = np.full((2, 1, 10), nan); bid_sz = np.zeros((2, 1, 10))
    ask_px = np.full((2, 1, 10), nan); ask_sz = np.zeros((2, 1, 10))
    ask_px[0, 0, :2], ask_sz[0, 0, :2] = [10.01, 10.03], [100, 100]
    ask_px[1, 0, :1], ask_sz[1, 0, :1] = [10.02], [200]
    bid_px[0, 0, :1], bid_sz[0, 0, :1] = [9.99], [300]
    bid_px[1, 0, :1], bid_sz[1, 0, :1] = [9.98], [50]
    bb, ba = best_prices(bid_px[:, :, 0], ask_px[:, :, 0])
    assert bb[0] == 9.99 and ba[0] == 10.01 and nbbo_status(bb, ba)[0] == 0
    mid = (bb + ba) / 2
    assert abs(mid[0] - 10.0) < 1e-12
    assert abs(half_spread_bps(bb, ba)[0] - (0.02 / 20.0) * 1e4) < 1e-9          # 0.01 / 10.00 = 10 bps
    # depth within 25 bps of mid 10.00 on the ask side: asks <= 10.025  -> 10.01x100 + 10.02x200 = 1001 + 2004
    d = depth_by_venue(ask_px, ask_sz, mid, 25, "ask")
    assert abs(d.sum() - (10.01 * 100 + 10.02 * 200)) < 1e-6, d
    d_bid = depth_by_venue(bid_px, bid_sz, mid, 25, "bid")                         # bids >= 9.975: both
    assert abs(d_bid.sum() - (9.99 * 300 + 9.98 * 50)) < 1e-6
    # walk: buy $2,000 -> 100 sh at 10.01 ($1001) + $999 at 10.02
    cost, exh = walk_costs(ask_px, ask_sz, mid, [2000.0, 100000.0], "ask")
    ref = _ref_walk([(10.01, 100), (10.03, 100), (10.02, 200)], 2000.0, 10.0, "ask")
    assert abs(cost[0, 0] - ref) < 1e-9 and abs(ref - 14.99) < 0.01, (cost, ref)
    assert exh[1, 0] and np.isnan(cost[1, 0]) and not exh[0, 0]                    # $100k exceeds the displayed book
    # sell $1,000: hits 9.99 x 100.1 sh -> cost = (1 - 9.99/10)*1e4 = 10 bps
    cost_s, _ = walk_costs(bid_px, bid_sz, mid, [1000.0], "bid")
    assert abs(cost_s[0, 0] - 10.0) < 1e-6
    # capacity: how much can be bought with average cost <= 14.99 bps?  (~$2000) ; <= 10 bps -> exactly the 10.01 level
    cap, lim = max_notional_for_cost(ask_px, ask_sz, mid, 10.0, "ask")
    assert abs(cap[0] - 10.01 * 100) < 1e-6 and not lim[0], cap
    cap2, _ = max_notional_for_cost(ask_px, ask_sz, mid, 14.9899, "ask")
    c_chk, _ = walk_costs(ask_px, ask_sz, mid, [float(cap2[0])], "ask")
    assert abs(c_chk[0, 0] - 14.9899) < 1e-3, (cap2, c_chk)
    cap3, lim3 = max_notional_for_cost(ask_px, ask_sz, mid, 1000.0, "ask")          # cap larger than the whole book
    assert lim3[0] and abs(cap3[0] - (1001 + 2004 + 1003)) < 1e-6
    cap0, _ = max_notional_for_cost(ask_px, ask_sz, mid, 5.0, "ask")                # best level (10 bps) beyond a 5 bps cap
    assert cap0[0] == 0.0
    # --- locked / crossed flags
    st = nbbo_status(np.array([10.0, 10.0, 10.02, nan]), np.array([10.01, 10.0, 10.01, 10.01]))
    assert list(st) == [0, 1, 2, 3]
    # --- random books vs the slow reference
    rng = np.random.default_rng(1)
    for _ in range(50):
        v = int(rng.integers(1, 5))
        px = np.full((v, 1, 10), np.nan); sz = np.zeros((v, 1, 10)); levels = []
        for vv in range(v):
            n = int(rng.integers(0, 10))
            p = 100 + np.sort(rng.integers(1, 40, n)) * 0.01
            s = rng.integers(1, 500, n).astype(float)
            px[vv, 0, :n], sz[vv, 0, :n] = p, s
            levels += list(zip(p, s))
        if not levels:
            continue
        n_ = float(rng.integers(1, 40000))
        c, e = walk_costs(px, sz, np.array([100.0]), [n_], "ask")
        r = _ref_walk(levels, n_, 100.0, "ask")
        assert (np.isnan(r) and e[0, 0]) or abs(c[0, 0] - r) < 1e-7, (c, r)
    # --- capacity is the inverse of the walk: cost(capacity) == cap (both sides), and a slightly bigger order costs more than the cap
    rng = np.random.default_rng(2)
    for side in ("ask", "bid"):
        for _ in range(60):
            v = int(rng.integers(1, 4))
            px = np.full((v, 1, 10), np.nan); sz = np.zeros((v, 1, 10))
            for vv in range(v):
                n = int(rng.integers(1, 10))
                steps = np.sort(rng.integers(1, 60, n)) * 0.01
                px[vv, 0, :n] = 100 + steps if side == "ask" else 100 - steps
                sz[vv, 0, :n] = rng.integers(10, 800, n)
            mid_ = np.array([100.0])
            cap_bps = float(rng.uniform(5, 60))
            mx, lim = max_notional_for_cost(px, sz, mid_, cap_bps, side)
            if mx[0] <= 0:
                continue
            c_at, e_at = walk_costs(px, sz, mid_, [float(mx[0])], side)
            assert not e_at[0, 0] and c_at[0, 0] <= cap_bps + 1e-6, (side, cap_bps, mx, c_at)
            if not lim[0]:
                c_up, e_up = walk_costs(px, sz, mid_, [float(mx[0]) * 1.002 + 1.0], side)
                assert e_up[0, 0] or c_up[0, 0] > cap_bps - 1e-9, (side, cap_bps, mx, c_up)
                assert abs(c_at[0, 0] - cap_bps) < 1e-4, (side, cap_bps, c_at)           # exactly on the cap unless the book ended
    print("selftest: NBBO / locked-crossed / depth / walk-the-book / capacity checks passed")


# =====================================================================================================================
# 5. ONE DAY: BOOK ANALYSIS (NBBO, spreads, depth, walk-the-book, capacity)
# =====================================================================================================================
def load_plan() -> pd.DataFrame:
    """The sampled days: one row per date (a date can carry two day types, e.g. an exit day that was also a control day)."""
    plan = pd.read_csv(PLAN_CSV, dtype={"date": str})
    plan["year"] = pd.to_datetime(plan["date"]).dt.year
    g = (plan.groupby("date")
             .agg(day_types=("day_type", lambda s: "|".join(sorted(set(s)))), year=("year", "first"))
             .reset_index())
    g["period"] = np.where(pd.to_datetime(g["date"]) <= DEV_END_TS, "dev", "post_dev")
    return g.sort_values("date").reset_index(drop=True)


def load_exclusions():
    """From the pull's ledger: book files that must not enter the consolidated book, and venue-days Databento marks
    'degraded'.  Returns (book_exclude {(date, venue, window)}, degraded {(date, venue)})."""
    book_exclude, degraded = set(), set()
    if COVERAGE_CSV.exists():
        cov = pd.read_csv(COVERAGE_CSV, dtype=str).fillna("")
        for date, venue, window, kind, status in zip(cov["date"], cov["venue"], cov["window"], cov["kind"], cov["status"]):
            if kind == "book" and status.startswith("ERROR: crossed"):
                book_exclude.add((date, venue, window))          # crossed top-of-book most of the window (stale orders)
            if "dataset_condition degraded" in status:
                degraded.add((date, venue))
    for date, venue in degraded:
        for w in ("am", "pm"):
            book_exclude.add((date, venue, w))
    return book_exclude, degraded


def spread_stats(status: np.ndarray, qhs: np.ndarray, sl: slice) -> dict:
    """Mean quoted half-spread over the instants with a usable NBBO, plus how often the NBBO was unusable."""
    st, q = status[sl], qhs[sl]
    ok = st == 0
    return {"bps": nanmean0(q[ok]), "frac_ok": float(ok.mean()), "frac_locked": float((st == 1).mean()),
            "frac_crossed": float((st == 2).mean()), "frac_missing": float((st == 3).mean())}


def depth_walk_block(bk: dict, mid: np.ndarray, sel: np.ndarray, want_walk: bool = True) -> dict:
    """Depth (per venue and side, within each band), censoring, walk-the-book costs and capacity at the instants `sel`
    (absolute grid positions where the NBBO is usable)."""
    out = {"n": int(len(sel))}
    if len(sel) == 0:
        return out
    bpx, bsz, apx, asz = (bk[k][:, sel] for k in ("bid_px", "bid_sz", "ask_px", "ask_sz"))
    m = mid[sel]
    out["depth"] = {(side, band): depth_by_venue(px, sz, m, band, side)
                    for side, px, sz in (("bid", bpx, bsz), ("ask", apx, asz)) for band in BANDS}   # (V, T)
    out["censored"] = {band: depth_censored(bpx, bsz, m, band) | depth_censored(apx, asz, m, band) for band in BANDS}
    out["n_quoting"] = (np.isfinite(bpx[:, :, 0]) | np.isfinite(apx[:, :, 0])).sum(axis=0)
    if not want_walk:
        return out
    venues = bk["venues"]
    modes = {"multi": list(range(len(venues)))}
    for single in ("XNAS", "XNYS"):
        # a venue whose file has no record of this name at all (e.g. NYSE before ~2019-11 for the Nasdaq-listed WYNN / RRR) is not
        # "a book that is too thin" but no book - leave that day out of the single-venue comparison instead of counting it as exhausted
        if single in venues and bk["has_symbol"][venues.index(single)]:
            modes[single] = [venues.index(single)]
    out["walk"], out["cap"] = {}, {}
    for mode, vi in modes.items():
        for side_name, px, sz, s in (("buy", apx, asz, "ask"), ("sell", bpx, bsz, "bid")):
            cost, exh = walk_costs(px[vi], sz[vi], m, SIZES, s)
            out["walk"][(mode, side_name)] = (cost.astype("float32"), exh)
    for cap_bps in CAP_BPS:
        for side_name, px, sz, s in (("buy", apx, asz, "ask"), ("sell", bpx, bsz, "bid")):
            out["cap"][(side_name, cap_bps)] = max_notional_for_cost(px, sz, m, cap_bps, s)
    return out


def analyse_book(bk: dict, window: str) -> dict:
    """Everything for ONE symbol in ONE window of ONE day: NBBO quality, spreads, depth/walk/capacity at the key
    minute and the minute-by-minute profile."""
    res = {"n_venue_files": len(bk["venues"]), "n_self_crossed": drop_self_crossed(bk)}
    bpx, bsz, apx, asz = bk["bid_px"], bk["bid_sz"], bk["ask_px"], bk["ask_sz"]
    bb, ba = best_prices(bpx[:, :, 0], apx[:, :, 0])
    status = nbbo_status(bb, ba)
    mid = (bb + ba) / 2.0
    qhs = half_spread_bps(bb, ba)
    rb, ra = best_prices(round_lot_best(bpx, bsz), round_lot_best(apx, asz))
    status_rl, qhs_rl = nbbo_status(rb, ra), half_spread_bps(rb, ra)
    quoting = (np.isfinite(bpx[:, :, 0]) | np.isfinite(apx[:, :, 0])).sum(axis=0)
    n = len(status)
    if window == "am":
        res["spread_open"] = spread_stats(status, qhs, OPEN_MIN)
        res["spread_open_rl"] = spread_stats(status_rl, qhs_rl, OPEN_MIN)
        res["spread_fh"] = spread_stats(status, qhs, slice(0, n))
        res["quoting_open"] = float(np.median(quoting[OPEN_MIN]))
        res["quoting_open_marks"] = {0: int(quoting[0]), 30: int(quoting[30]), 58: int(quoting[58])}
        key_slice, key = OPEN_MIN, "open"
    else:
        res["spread_close"] = spread_stats(status, qhs, CLOSE_MIN)
        res["spread_close_rl"] = spread_stats(status_rl, qhs_rl, CLOSE_MIN)
        res["quoting_close"] = float(np.median(quoting[CLOSE_MIN]))
        key_slice, key = CLOSE_MIN, "close"
    # the key minute: depth, walk-the-book, capacity
    idx = np.arange(n)[key_slice]
    res[key] = depth_walk_block(bk, mid, idx[status[idx] == 0])
    # the profile: mid-minute marks through the window (spread, depth within 10 / 25 bps, venues quoting)
    prof_idx = PROFILE_IDX[window]
    prof = []
    for k in prof_idx:
        prof.append({"k": int(k), "quoting": int(quoting[k]),
                     "qhs_bps": float(qhs[k]) if status[k] == 0 else float("nan"),
                     "qhs_rl_bps": float(qhs_rl[k]) if status_rl[k] == 0 else float("nan"),
                     "depth10_usd": float("nan"), "depth25_usd": float("nan")})
    sel = prof_idx[status[prof_idx] == 0]
    blk = depth_walk_block(bk, mid, sel, want_walk=False)
    if blk["n"]:
        pos = {int(k): j for j, k in enumerate(sel)}
        for r in prof:
            j = pos.get(r["k"])
            if j is not None:
                r["depth10_usd"] = float(sum(blk["depth"][(s, 10)][:, j].sum() for s in ("bid", "ask")))
                r["depth25_usd"] = float(sum(blk["depth"][(s, 25)][:, j].sum() for s in ("bid", "ask")))
    res["profile"] = prof
    for name, marks in FILL_MARKS[window].items():
        res[f"spread_{name}"] = nanmean0([r["qhs_bps"] for r in prof[marks]])
    return res


# =====================================================================================================================
# 6. ONE DAY: EFFECTIVE SPREAD FROM PRINTS JUST BEFORE THE CLOSE
# =====================================================================================================================
def read_close_prints(date_str: str, exclude: set) -> dict:
    """{venue: DataFrame(ts_event, symbol, price, size, side, flags)} - the raw prints 15:59:30-16:02:00 each venue saved."""
    out = {}
    for v in VENUE_ORDER:
        p = TRADES_DIR / date_str / f"{v}_auction.parquet"
        if (date_str, v, "pm") in exclude or not p.exists():
            continue
        try:
            df = pd.read_parquet(p)
        except Exception as e:
            print(f"  WARNING: cannot read {p.name} on {date_str}: {type(e).__name__}: {e}")
            continue
        out[v] = df
    return out


def close_quote_series(date_str: str, exclude: set) -> dict:
    """Event-level best bid/ask of every venue for the last minute: {symbol: {venue: (t_ns, bid_px, ask_px)}}.
    Starts from the last 1-second snapshot before 15:59:00 (so a quiet venue still has a quote), then every book event
    in the key-minute file (15:59:00-16:00:00)."""
    t_start = day_epoch_s(date_str, "15:59:00")
    out = {s: {} for s in SYMBOLS}
    cols = ["symbol", "bid_px_00", "bid_sz_00", "ask_px_00", "ask_sz_00"]
    for v in VENUE_ORDER:
        kp, sp = BOOK_DIR / date_str / f"{v}_pm_keyminute.parquet", BOOK_DIR / date_str / f"{v}_pm_1s.parquet"
        if (date_str, v, "pm") in exclude or not (kp.exists() and sp.exists()):
            continue
        try:
            k = pd.read_parquet(kp, columns=["ts_event"] + cols)
            s = pd.read_parquet(sp, columns=["ts_1s"] + cols)
        except Exception as e:
            print(f"  WARNING: cannot read key-minute files of {v} on {date_str}: {type(e).__name__}: {e}")
            continue
        k_t = to_epoch_ns(k["ts_event"]) if len(k) else np.zeros(0, dtype="int64")
        s_t = to_epoch_s(s["ts_1s"]) if len(s) else np.zeros(0, dtype="int64")
        k_sym, s_sym = k["symbol"].to_numpy(), s["symbol"].to_numpy()
        k_bpx, k_bsz = k["bid_px_00"].to_numpy(dtype="float64"), k["bid_sz_00"].to_numpy(dtype="float64")
        k_apx, k_asz = k["ask_px_00"].to_numpy(dtype="float64"), k["ask_sz_00"].to_numpy(dtype="float64")
        s_bpx, s_bsz = s["bid_px_00"].to_numpy(dtype="float64"), s["bid_sz_00"].to_numpy(dtype="float64")
        s_apx, s_asz = s["ask_px_00"].to_numpy(dtype="float64"), s["ask_sz_00"].to_numpy(dtype="float64")
        for sym in SYMBOLS:
            ts, bp, ap = [], [], []
            sm = np.flatnonzero((s_sym == sym) & (s_t < t_start))               # snapshots before 15:59:00
            if len(sm):
                last = sm[np.argmax(s_t[sm])]
                ts.append(np.array([t_start * 1_000_000_000 - 1], dtype="int64"))
                bp.append(np.array([s_bpx[last] if s_bsz[last] > 0 else np.nan]))
                ap.append(np.array([s_apx[last] if s_asz[last] > 0 else np.nan]))
            km = np.flatnonzero(k_sym == sym)
            if len(km):
                ts.append(k_t[km])
                bp.append(np.where(k_bsz[km] > 0, k_bpx[km], np.nan))
                ap.append(np.where(k_asz[km] > 0, k_apx[km], np.nan))
            if not ts:
                continue
            t_all, b_all, a_all = np.concatenate(ts), np.concatenate(bp), np.concatenate(ap)
            order = np.argsort(t_all, kind="stable")                         # events arrive in feed order; keep ties as is
            out[sym][v] = (t_all[order], np.round(b_all[order], 4), np.round(a_all[order], 4))
    return out


def effective_spread_stats(date_str: str, quotes: dict, prints: dict) -> dict:
    """Effective half-spread of the prints in 15:59:30-16:00:00 against the NBBO mid just BEFORE each print.
    Direction: Databento 'side' (B = buy aggressor, A = sell aggressor); where it is 'N' the tick test against the mid
    is used (price above mid = buy).  A print exactly at the mid counts as 0, with or without a side.
    Returns {symbol: stats}."""
    t_lo, t_hi = day_epoch_s(date_str, "15:59:30") * 1_000_000_000, day_epoch_s(date_str, "16:00:00") * 1_000_000_000
    out = {}
    for sym in SYMBOLS:
        frames = []
        for v, df in prints.items():
            if len(df) == 0:
                continue
            d = df[df["symbol"] == sym]
            if len(d) == 0:
                continue
            t = to_epoch_ns(d["ts_event"])
            keep = (t >= t_lo) & (t < t_hi)
            if keep.any():
                frames.append(pd.DataFrame({"t": t[keep], "price": d["price"].to_numpy(dtype="float64")[keep],
                                            "size": d["size"].to_numpy(dtype="float64")[keep],
                                            "side": d["side"].to_numpy()[keep], "venue": v}))
        if not frames or not quotes.get(sym):
            out[sym] = {"n_prints": 0}
            continue
        p = pd.concat(frames, ignore_index=True)
        venues = list(quotes[sym])
        bid = np.full((len(venues), len(p)), np.nan)
        ask = np.full((len(venues), len(p)), np.nan)
        for i, v in enumerate(venues):
            t_v, b_v, a_v = quotes[sym][v]
            idx = np.searchsorted(t_v, p["t"].to_numpy(), side="left") - 1      # last event strictly before the print
            ok = idx >= 0
            bid[i, ok], ask[i, ok] = b_v[idx[ok]], a_v[idx[ok]]
        bad = np.isfinite(bid) & np.isfinite(ask) & (bid >= ask)
        bid[bad], ask[bad] = np.nan, np.nan
        bb, ba = best_prices(bid, ask)
        good = nbbo_status(bb, ba) == 0
        mid = (bb + ba) / 2.0
        price, size = p["price"].to_numpy(), p["size"].to_numpy()
        tick = np.sign(price - mid)                                              # +1 above mid, -1 below
        side = p["side"].to_numpy()
        sign = np.where(side == "B", 1.0, np.where(side == "A", -1.0, tick))
        use = good & np.isfinite(sign)
        if not use.any():
            out[sym] = {"n_prints": 0}
            continue
        eff = sign[use] * (price[use] - mid[use]) / mid[use] * 1e4
        w = size[use]
        both = use & np.isin(side, ["A", "B"]) & (tick != 0)
        agree = float((np.where(side[both] == "B", 1.0, -1.0) == tick[both]).mean()) if both.any() else float("nan")
        out[sym] = {"n_prints": int(use.sum()), "shares": float(w.sum()),
                    "eff_bps_sizew": float((eff * w).sum() / w.sum()), "eff_bps_median": float(np.median(eff)),
                    "eff_bps_mean": float(eff.mean()),
                    "quoted_bps_at_prints": float(nanmean0(half_spread_bps(bb, ba)[use])),
                    "side_agree": agree}
    return out


# =====================================================================================================================
# 7. ONE DAY: VENUE VOLUME, CLOSING CROSS
# =====================================================================================================================
RTH_MIN_OF_DAY = (9 * 60 + 30, 16 * 60)          # 09:30 .. the 16:00 minute (it holds the closing cross) inclusive
FH_MIN_OF_DAY = (9 * 60 + 30, 10 * 60 + 30)      # first hour: minutes 09:30 .. 10:29
LH_MIN_OF_DAY = (15 * 60, 16 * 60)               # last hour: minutes 15:00 .. the 16:00 minute (it holds the closing cross) inclusive


def expected_venues(date_str: str) -> list:
    """Venues that existed (that Databento offers a feed for) on that day."""
    return [v for v in VENUE_ORDER if date_str >= VENUE_FIRST_DAY[v]]


def read_volume_stats(date_str: str, degraded: set) -> dict:
    """Per-symbol lit volume by venue from the 1-minute trade bars: whole regular session (09:30 - the 16:00 minute) and
    the first hour.  A venue-day Databento marks 'degraded' makes the whole day unusable for share statistics."""
    frames, found = [], []
    for v in VENUE_ORDER:
        p = TRADES_DIR / date_str / f"{v}_1m.parquet"
        if not p.exists():
            continue
        try:
            b = pd.read_parquet(p)
        except Exception as e:
            print(f"  WARNING: cannot read {p.name} on {date_str}: {type(e).__name__}: {e}")
            continue
        found.append(v)
        if len(b):
            b = b[["symbol", "minute", "volume", "close"]].copy()
            b["venue"] = v
            b["mod"] = b["minute"].dt.hour * 60 + b["minute"].dt.minute
            frames.append(b)
    exp = expected_venues(date_str)
    bad_day = any(d == date_str for d, _ in degraded)
    out = {"_meta": {"venues_found": found, "venues_expected": exp,
                     "complete": (set(exp) <= set(found)) and not bad_day, "degraded": bad_day}}
    allb = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["symbol", "venue", "mod", "volume", "close"])
    for s in SYMBOLS:
        d = allb[allb["symbol"] == s]
        rth = d[(d["mod"] >= RTH_MIN_OF_DAY[0]) & (d["mod"] <= RTH_MIN_OF_DAY[1])]
        fh = d[(d["mod"] >= FH_MIN_OF_DAY[0]) & (d["mod"] < FH_MIN_OF_DAY[1])]
        lh = d[(d["mod"] >= LH_MIN_OF_DAY[0]) & (d["mod"] <= LH_MIN_OF_DAY[1])]
        vol = rth.groupby("venue")["volume"].sum().astype("float64")
        fh_vol, lh_vol = float(fh["volume"].sum()), float(lh["volume"].sum())
        first_bar = d[(d["venue"] == LISTING_VENUE[s]) & (d["mod"] == RTH_MIN_OF_DAY[0])]["volume"].sum()
        # The closing cross of the LISTING venue is part of the regular session even when the feed stamps it after 16:00:59
        # (NYSE in 2018-2020: median 1 minute late, sometimes several).  The pull stored bars up to 16:05, so add the listing
        # venue's bars after the 16:00 minute to the session total and to the last hour; other venues' post-16:00 bars are
        # after-hours trading and stay out.
        late = d[(d["venue"] == LISTING_VENUE[s]) & (d["mod"] > RTH_MIN_OF_DAY[1])]
        late_vol = float(late["volume"].sum())
        late_px = float((late["close"] * late["volume"]).sum() / late_vol) if late_vol > 0 else float("nan")
        by_venue = {v: float(vol.get(v, 0.0)) for v in found}
        if LISTING_VENUE[s] in by_venue:
            by_venue[LISTING_VENUE[s]] += late_vol
        out[s] = {"by_venue": by_venue, "late_listing": late_vol, "late_listing_price": late_px,
                  "lit_rth": float(vol.sum()) + late_vol, "lit_fh": fh_vol, "lit_lh": lh_vol + late_vol,
                  "first_bar_listing": float(first_bar),
                  "fh_price": float((fh["close"] * fh["volume"]).sum() / fh_vol) if fh_vol > 0 else float("nan"),
                  "lh_price": float((lh["close"] * lh["volume"]).sum() / lh_vol) if lh_vol > 0 else float("nan")}
    return out


def closing_cross(prints: dict, date_str: str, symbol: str) -> dict:
    """The official closing-auction print of `symbol` on its LISTING venue.

    METHOD (documented in the study): the closing cross is the biggest cluster of prints that share ONE timestamp at or
    after 16:00:00 on the listing venue (XNAS for WYNN/RRR: a single cross print of side 'N'; XNYS for MGM/BYD: the
    auction is published as many prints, all with the same timestamp and price).  Ordinary after-close prints are tiny
    next to it.  The size is the sum of the cluster; the price is its volume-weighted price."""
    df = prints.get(LISTING_VENUE[symbol])
    if df is None or len(df) == 0:
        return {}
    d = df[df["symbol"] == symbol]
    if len(d) == 0:
        return {}
    t = to_epoch_ns(d["ts_event"])
    d = d[t >= day_epoch_s(date_str, "16:00:00") * 1_000_000_000]
    if len(d) == 0:
        return {}
    grp = d.groupby("ts_event")["size"].sum()
    best = grp.idxmax()
    sel = d[d["ts_event"] == best]
    sz = sel["size"].to_numpy(dtype="float64")
    return {"shares": float(sz.sum()), "n_prints": int(len(sel)), "price": float((sel["price"].to_numpy() * sz).sum() / sz.sum()),
            "seconds_after_16": float((to_epoch_ns(pd.Series([best]))[0] - day_epoch_s(date_str, "16:00:00") * 1_000_000_000) / 1e9)}


def read_imbalance(date_str: str, degraded: set) -> dict:
    """{(venue, window): DataFrame} - the auction-imbalance messages the pull saved (Nasdaq, NYSE, Arca; 'am' = 09:25-09:31,
    'pm' = 15:50-16:01).  Empty dict if none were pulled for the day."""
    out = {}
    for v in ("XNAS", "XNYS", "ARCX"):
        for w in ("am", "pm"):
            p = IMB_DIR / date_str / f"{v}_{w}.parquet"
            if (date_str, v) in degraded or not p.exists():
                continue
            try:
                out[(v, w)] = pd.read_parquet(p)
            except Exception as e:
                print(f"  WARNING: cannot read {p.name} on {date_str}: {type(e).__name__}: {e}")
    return out


def imbalance_cross(imb: dict, date_str: str, symbol: str, kind: str) -> dict:
    """Size of the opening ('open') or closing ('close') cross from the auction-imbalance feed of the name's LISTING venue:
    `paired_qty` of the LAST message before the auction ends = shares eligible to be matched at the reference price [10].

    The auction is over at the first all-zero message that follows non-zero ones (NYSE publishes such a message right after the
    cross); the Nasdaq feed just stops (last message from ~5 s before to ~1 s after the nominal cross time).  `complete` is False
    when the feed was still being updated more than 10 s after the nominal time (a late NYSE open).  Two properties matter for how the number is used:
      * Nasdaq: paired shares are within a few percent of the cross print (checked on the closing cross, see the method check table);
      * NYSE: the closing print is typically ~1.5x the last paired shares in the early years (book interest is added at the
        cross), so for NYSE-listed names this is a LOWER BOUND of the cross.
    Returns {} if the feed has no non-zero message for the name."""
    venue = LISTING_VENUE[symbol]
    df = imb.get((venue, "am" if kind == "open" else "pm"))
    if df is None or len(df) == 0 or "paired_qty" not in df.columns:
        return {}
    d = df[df["symbol"] == symbol].sort_values("ts_event", kind="stable")
    if len(d) == 0:
        return {}
    t = to_epoch_ns(d["ts_event"])
    paired = d["paired_qty"].to_numpy(dtype="float64")
    nonzero = paired > 0
    if not nonzero.any():
        return {}
    first_nz = int(np.argmax(nonzero))
    zero_after = np.flatnonzero((~nonzero) & (np.arange(len(d)) > first_nz))
    end_i = int(zero_after[0]) if len(zero_after) else len(d)
    last = end_i - 1
    cut = day_epoch_s(date_str, "09:30:00" if kind == "open" else "16:00:00") * 1_000_000_000
    r = d.iloc[last]
    price = float(r["ref_price"]) if "ref_price" in d.columns else float("nan")
    # finished = a terminal all-zero message exists, or the feed ended within 10 s of the nominal cross time (Nasdaq's last message
    # is stamped up to ~1 s after 09:30:00 in recent years); a NYSE name still being updated 30-60 s after the open is not finished
    complete = bool(len(zero_after) > 0 or (t[last] - cut) < 10 * 1_000_000_000)
    return {"paired": float(paired[last]), "ref_price": price, "age_sec": float((cut - t[last]) / 1e9), "complete": complete,
            "n_msgs": int(end_i), "auction_type": str(r["auction_type"]) if "auction_type" in d.columns else ""}


# =====================================================================================================================
# 8. ONE DAY: PUT IT ALL TOGETHER
# =====================================================================================================================
def _put(row: dict, prefix: str, d: dict) -> None:
    for k, v in d.items():
        row[f"{prefix}{k}"] = v


def process_day(date_str: str, plan_row: pd.Series, excl: set, degraded: set) -> dict:
    """All the numbers for one sampled day.  Returns {'rows': {symbol: dict}, 'depth_venue': [...], 'walk': {...},
    'profile': [...], 'meta': {...}}.  Book files are read one at a time inside the helpers."""
    rows = {s: {"date": date_str, "symbol": s, "year": int(plan_row["year"]), "day_types": plan_row["day_types"],
                "period": plan_row["period"]} for s in SYMBOLS}
    depth_venue, profile, walk = [], [], {}
    meta = {"date": date_str, "venues_am": [], "venues_pm": []}

    for window in ("am", "pm"):
        books = load_window_books(date_str, window, excl)
        if not books:
            continue
        meta[f"venues_{window}"] = books[SYMBOLS[0]]["venues"]
        for s in SYMBOLS:
            row = rows[s]
            res = analyse_book(books[s], window)
            row[f"n_venue_files_{window}"] = res["n_venue_files"]
            row[f"n_self_crossed_{window}"] = res["n_self_crossed"]
            if window == "am":
                _put(row, "qhs_open_", res["spread_open"])
                _put(row, "qhs_open_rl_", res["spread_open_rl"])
                _put(row, "qhs_fh_", res["spread_fh"])
                row["quoting_open"] = res["quoting_open"]
                for sec_, n_ in res["quoting_open_marks"].items():
                    row[f"quoting_open_s{sec_}"] = n_
            else:
                _put(row, "qhs_close_", res["spread_close"])
                _put(row, "qhs_close_rl_", res["spread_close_rl"])
                row["quoting_close"] = res["quoting_close"]
            for name in FILL_MARKS[window]:
                row[f"qhs_{name}_bps"] = res[f"spread_{name}"]
            when = "open" if window == "am" else "close"
            blk = res[when]
            row[f"n_inst_{when}"] = blk["n"]
            if blk["n"]:
                venues = books[s]["venues"]
                for band in BANDS:
                    tot_both = 0.0
                    for side in ("bid", "ask"):
                        dv = blk["depth"][(side, band)]                  # (V, T)
                        total = dv.sum(axis=0)
                        row[f"depth_{when}_{side}_{band}_usd"] = float(total.mean())
                        tot_both = tot_both + total
                        for i, v in enumerate(venues):
                            depth_venue.append({"date": date_str, "symbol": s, "when": when, "side": side, "band": band,
                                                "venue": v, "depth_usd": float(dv[i].mean())})
                    row[f"depth_{when}_both_{band}_usd"] = float(np.mean(tot_both))
                    row[f"cens_{when}_{band}"] = float(blk["censored"][band].mean())
                row[f"n_quoting_{when}"] = float(np.median(blk["n_quoting"]))
                for (mode, side), (cost, exh) in blk["walk"].items():
                    walk[(s, when, mode, side)] = (cost, exh)
                    if mode == "multi":
                        for i, size in enumerate(SIZES):
                            row[f"walk_{when}_{side}_{size // 1000}k_med_bps"] = nanmedian0(cost[i])
                            row[f"walk_{when}_{side}_{size // 1000}k_exh"] = float(exh[i].mean())
                for (side, cb), (mx, lim) in blk["cap"].items():
                    row[f"cap{cb}_{when}_{side}_usd"] = float(np.median(mx))
                    row[f"cap{cb}_{when}_{side}_booklimited"] = float(lim.mean())
            for r in res["profile"]:
                profile.append({"date": date_str, "symbol": s, "window": window, **r})

    # effective spread of the prints just before the close
    prints = read_close_prints(date_str, excl)
    if prints:
        quotes = close_quote_series(date_str, excl)
        eff = effective_spread_stats(date_str, quotes, prints)
        for s in SYMBOLS:
            _put(rows[s], "eff_", eff.get(s, {"n_prints": 0}))
    # volumes, closing cross
    vol = read_volume_stats(date_str, degraded)
    imb = read_imbalance(date_str, degraded)
    meta["vol"] = vol["_meta"]
    for s in SYMBOLS:
        row = rows[s]
        row["vol_complete"] = bool(vol["_meta"]["complete"])
        row["lit_rth_shares"] = vol[s]["lit_rth"]
        row["lit_fh_shares"] = vol[s]["lit_fh"]
        row["fh_price"] = vol[s]["fh_price"]
        row["lit_lh_shares"] = vol[s]["lit_lh"]
        row["lh_price"] = vol[s]["lh_price"]
        row["first_bar_listing_shares"] = vol[s]["first_bar_listing"]
        for v in VENUE_ORDER:
            row[f"vol_{v}"] = vol[s]["by_venue"].get(v, float("nan"))
        cc = closing_cross(prints, date_str, s) if prints else {}
        oc = imbalance_cross(imb, date_str, s, "open")
        ci = imbalance_cross(imb, date_str, s, "close")
        late_bars, late_px = vol[s]["late_listing"], vol[s]["late_listing_price"]
        # estimator order: (1) the biggest same-timestamp cluster of prints after 16:00 if it is the bulk of everything the listing venue
        # printed after the 16:00 minute; (2) otherwise that late volume (the cross was stamped after the saved tick slice);
        # (3) otherwise missing (the imbalance feed is NOT used here: for NYSE names its paired shares understate the cross).
        # `close_cross_source` records which one was used.
        if cc and (late_bars <= 0 or cc["shares"] >= 0.8 * late_bars):
            shares, px, src_, sec_ = cc["shares"], cc["price"], "prints", cc["seconds_after_16"]
        elif late_bars > 0:
            shares, px, src_, sec_ = late_bars, late_px, "late_bars", float("nan")
        else:
            shares, px, src_, sec_ = float("nan"), float("nan"), "none", float("nan")
        row["close_cross_shares"] = shares
        row["close_cross_price"] = px
        row["close_cross_source"] = src_
        row["close_cross_prints"] = cc.get("n_prints", float("nan"))
        row["close_cross_sec_after_16"] = sec_
        row["close_cross_cluster_shares"] = cc.get("shares", float("nan"))
        row["close_cross_late_bar_shares"] = late_bars
        row["open_cross_shares"] = oc.get("paired", float("nan")) if oc.get("complete", False) else float("nan")
        row["open_cross_price"] = oc.get("ref_price", float("nan")) if oc.get("complete", False) else float("nan")
        row["open_paired_any"] = oc.get("paired", float("nan"))
        row["open_imb_age_sec"] = oc.get("age_sec", float("nan"))
        row["open_imb_complete"] = oc.get("complete", float("nan"))
        row["close_imb_paired_shares"] = ci.get("paired", float("nan"))
        row["close_imb_age_sec"] = ci.get("age_sec", float("nan"))
        row["close_imb_complete"] = ci.get("complete", float("nan"))
    return {"rows": rows, "depth_venue": depth_venue, "walk": walk, "profile": profile, "meta": meta}


# =====================================================================================================================
# 9. AGGREGATION: group the per-day numbers by day type / year, write the CSV tables
# =====================================================================================================================
STATS = ("median", "mean", "p10", "p90")


def summarize(values) -> dict:
    """median / mean / 10th / 90th percentile across days (finite values only)."""
    a = np.asarray(values, dtype="float64")
    a = a[np.isfinite(a)]
    if len(a) == 0:
        return {"n": 0, "median": float("nan"), "mean": float("nan"), "p10": float("nan"), "p90": float("nan")}
    return {"n": int(len(a)), "median": float(np.median(a)), "mean": float(a.mean()),
            "p10": float(np.quantile(a, 0.10)), "p90": float(np.quantile(a, 0.90))}


def build_groups(plan: pd.DataFrame) -> list:
    """[(group_type, group_value, set(dates))].  Development groups use only days up to 2024-12-31 (decision D20);
    the 2025-26 days are liquidity-only and are reported as their own groups."""
    dev = plan[plan["period"] == "dev"]
    groups = [("all_dev", "2018-2024", set(dev["date"]))]
    for dt in ("entry", "exit", "random_dev"):
        groups.append(("day_type", dt, set(dev[dev["day_types"].str.contains(dt)]["date"])))
    for y in sorted(plan["year"].unique()):
        groups.append(("year", str(y), set(plan[plan["year"] == y]["date"])))
    snap = plan[plan["day_types"].str.contains("current_snapshot")]
    groups.append(("day_type", "current_snapshot", set(snap["date"])))
    groups.append(("post_dev", "2025-2026", set(plan[plan["period"] == "post_dev"]["date"])))
    return [g for g in groups if g[2]]


def group_stats_table(daily: pd.DataFrame, groups: list, metrics: list, by_symbol: bool = True) -> pd.DataFrame:
    """One row per (group, symbol): days, and median/mean/p10/p90 across days of each metric column."""
    rows = []
    for gtype, gval, dates in groups:
        sub = daily[daily["date"].isin(dates)]
        for sym in (SYMBOLS if by_symbol else [None]):
            s = sub if sym is None else sub[sub["symbol"] == sym]
            row = {"group_type": gtype, "group": gval, "symbol": sym if sym else "ALL", "n_days": int(s["date"].nunique())}
            for m in metrics:
                st = summarize(s[m]) if m in s.columns else summarize([])
                row[f"{m}_n"] = st["n"]
                for k in STATS:
                    row[f"{m}_{k}"] = st[k]
            rows.append(row)
    return pd.DataFrame(rows)


def depth_table(daily: pd.DataFrame, groups: list) -> pd.DataFrame:
    """$ displayed within each band of mid, summed over venues and both sides (and per side), by symbol/group/time."""
    rows = []
    for gtype, gval, dates in groups:
        sub = daily[daily["date"].isin(dates)]
        for sym in SYMBOLS:
            s = sub[sub["symbol"] == sym]
            for when in ("open", "close"):
                for band in BANDS:
                    row = {"group_type": gtype, "group": gval, "symbol": sym,
                           "when": "09:30-09:31" if when == "open" else "15:59-16:00", "band_bps": band}
                    for side in ("bid", "ask", "both"):
                        col = f"depth_{when}_{side}_{band}_usd"
                        st = summarize(s[col]) if col in s.columns else summarize([])
                        if side == "both":
                            row["n_days"] = st["n"]
                        for k in STATS:
                            row[f"{side}_usd_{k}"] = st[k]
                    cc = f"cens_{when}_{band}"
                    row["share_snapshots_censored_by_top10"] = float(s[cc].mean()) if cc in s.columns and s[cc].notna().any() else float("nan")
                    rows.append(row)
    return pd.DataFrame(rows)


def depth_venue_table(dv: pd.DataFrame, groups: list) -> pd.DataFrame:
    """Mean $ depth (both sides added) of each venue and its share of the total, by group / symbol / time / band.
    A venue that did not exist or had no file that day counts as zero depth (its feed did not exist / was not pulled)."""
    if dv.empty:
        return pd.DataFrame()
    both = (dv.groupby(["date", "symbol", "when", "band", "venue"], as_index=False)["depth_usd"].sum())
    rows = []
    for gtype, gval, dates in groups:
        sub = both[both["date"].isin(dates)]
        for (sym, when, band), s in sub.groupby(["symbol", "when", "band"]):
            n_days = s["date"].nunique()
            tot = {v: g["depth_usd"].sum() / n_days for v, g in s.groupby("venue")}
            grand = sum(tot.values())
            for v in VENUE_ORDER:
                if v in tot:
                    rows.append({"group_type": gtype, "group": gval, "symbol": sym,
                                 "when": "09:30-09:31" if when == "open" else "15:59-16:00", "band_bps": band,
                                 "venue": v, "venue_label": VENUE_LABEL[v], "venue_group": VENUE_GROUP[v],
                                 "mean_depth_usd": tot[v], "share_of_depth": tot[v] / grand if grand else float("nan"),
                                 "n_days": n_days})
    return pd.DataFrame(rows)


def walk_table(walk_store: dict, groups: list) -> pd.DataFrame:
    """Pooled across all 1-second snapshots of the group's days: cost percentiles and the share of snapshots in which the
    displayed top-10 books could not fill the order."""
    rows = []
    for gtype, gval, dates in groups:
        for sym in SYMBOLS:
            for when in ("open", "close"):
                for mode in ("multi", "XNAS", "XNYS"):
                    for side in ("buy", "sell"):
                        costs, exhs, ndays = [], [], 0
                        for d in sorted(dates):
                            v = walk_store.get((d, sym, when, mode, side))
                            if v is not None:
                                costs.append(v[0])
                                exhs.append(v[1])
                                ndays += 1
                        if not costs:
                            continue
                        cost, exh = np.concatenate(costs, axis=1), np.concatenate(exhs, axis=1)
                        for i, size in enumerate(SIZES):
                            c = cost[i].astype("float64")
                            ok = np.isfinite(c)
                            rows.append({"group_type": gtype, "group": gval, "symbol": sym,
                                         "when": "09:30-09:31" if when == "open" else "15:59-16:00",
                                         "book": {"multi": "all venues", "XNAS": "Nasdaq only", "XNYS": "NYSE only"}[mode],
                                         "side": side, "order_usd": size, "n_days": ndays, "n_snapshots": int(c.size),
                                         "n_filled": int(ok.sum()), "exhausted_share": float(exh[i].mean()),
                                         "cost_bps_median": float(np.median(c[ok])) if ok.any() else float("nan"),
                                         "cost_bps_mean": float(c[ok].mean()) if ok.any() else float("nan"),
                                         "cost_bps_p75": float(np.quantile(c[ok], 0.75)) if ok.any() else float("nan"),
                                         "cost_bps_p90": float(np.quantile(c[ok], 0.90)) if ok.any() else float("nan")})
    return pd.DataFrame(rows)


def attach_consolidated_volume(daily: pd.DataFrame) -> pd.DataFrame:
    """Add the consolidated daily volume (yfinance, data/ohlcv_daily.csv) and the project's 60-day sigma / ADV$ (the same
    numbers the cost model uses, via PriceStore.sigma_adv - sessions strictly before the day)."""
    o = pd.read_csv(OHLCV_CSV, usecols=["date", "ticker", "volume", "close", "dollar_volume"], parse_dates=["date"])
    o = o[o["ticker"].isin(SYMBOLS)].copy()
    o["date"] = o["date"].dt.strftime("%Y-%m-%d")
    o = o.rename(columns={"ticker": "symbol", "volume": "yf_volume", "close": "yf_close", "dollar_volume": "yf_dollar_volume"})
    out = daily.merge(o, on=["date", "symbol"], how="left")
    from src.lib.prices import PriceStore                       # same sigma / ADV the engine charges impact with
    ps = PriceStore()
    sig, adv = [], []
    for d, s in zip(out["date"], out["symbol"]):
        try:
            sg, av = ps.sigma_adv(s, pd.Timestamp(d))
        except Exception:
            sg, av = float("nan"), float("nan")
        sig.append(sg)
        adv.append(av)
    out["sigma60"], out["adv60_usd"] = sig, adv
    return out


def add_volume_shares(daily: pd.DataFrame) -> pd.DataFrame:
    """Per-day venue shares of consolidated volume, lit share, off-exchange residual, first-hour numbers.  Only days on
    which every expected venue's trade file is present (vol_complete) get shares - otherwise the lit total is
    understated and the off-exchange 'residual' would be overstated."""
    d = daily.copy()
    ok = d["vol_complete"].fillna(False).astype(bool) & (d["yf_volume"] > 0)
    for v in VENUE_ORDER:
        d[f"share_{v}"] = np.where(ok, d[f"vol_{v}"].fillna(0.0) / d["yf_volume"], np.nan)
    d["share_lit"] = np.where(ok, d["lit_rth_shares"] / d["yf_volume"], np.nan)
    d["share_offex_residual"] = 1.0 - d["share_lit"]
    d["fh_frac_of_lit"] = np.where(ok & (d["lit_rth_shares"] > 0), d["lit_fh_shares"] / d["lit_rth_shares"], np.nan)    # raw lit shares (diagnostic)
    d["lh_frac_of_lit"] = np.where(ok & (d["lit_rth_shares"] > 0), d["lit_lh_shares"] / d["lit_rth_shares"], np.nan)
    # Consolidated first / last hour.  The opening and closing crosses are entirely lit while a third of the continuous volume trades
    # off-exchange, so scaling lit volume up to consolidated with ONE factor would overstate both hours.  Take the crosses out first:
    #   continuous consolidated  = yfinance volume - both crosses ;  continuous lit = lit session volume - both crosses
    #   first hour  = (lit first hour excl. opening cross / continuous lit) x continuous consolidated + opening cross
    #   last hour   = (lit last hour excl. closing cross / continuous lit) x continuous consolidated + closing cross
    # (assumes lit and off-exchange CONTINUOUS volume follow the same intraday pattern).  Needs the closing cross, so a day without one has
    # no estimate.  An unknown opening cross counts as 0 (open_cross_known = False): the first hour is then a little too high, as it is
    # for the NYSE names, whose opening paired shares are only a lower bound of the cross.
    cross, opening = d["close_cross_shares"], d["open_cross_shares"].fillna(0.0)
    d["open_cross_known"] = d["open_cross_shares"].notna()
    lit_cont = d["lit_rth_shares"] - cross - opening
    cons_cont = d["yf_volume"] - cross - opening
    good = ok & (lit_cont > 0) & (cons_cont > 0)
    d["fh_cons_shares_est"] = np.where(good, (d["lit_fh_shares"] - opening) / lit_cont * cons_cont + opening, np.nan)
    d["lh_cons_shares_est"] = np.where(good, (d["lit_lh_shares"] - cross) / lit_cont * cons_cont + cross, np.nan)
    d["fh_cons_usd_est"] = d["fh_cons_shares_est"] * d["fh_price"]
    d["lh_cons_usd_est"] = d["lh_cons_shares_est"] * d["lh_price"]
    d["fh_frac_of_day"] = np.where(d["yf_volume"] > 0, d["fh_cons_shares_est"] / d["yf_volume"], np.nan)
    d["lh_frac_of_day"] = np.where(d["yf_volume"] > 0, d["lh_cons_shares_est"] / d["yf_volume"], np.nan)
    d["close_cross_usd"] = d["close_cross_shares"] * d["close_cross_price"]
    d["close_cross_frac_of_day"] = np.where(d["yf_volume"] > 0, d["close_cross_shares"] / d["yf_volume"], np.nan)
    d["open_cross_usd"] = d["open_cross_shares"] * d["open_cross_price"]
    d["open_cross_frac_of_day"] = np.where(d["yf_volume"] > 0, d["open_cross_shares"] / d["yf_volume"], np.nan)
    # sanity: the opening cross is part of the listing venue's 09:30 one-minute bar, so the ratio must be <= 1 (rounding aside)
    d["open_cross_ratio_to_first_bar"] = np.where(d["first_bar_listing_shares"] > 0, d["open_cross_shares"] / d["first_bar_listing_shares"], np.nan)
    # sanity: the printed closing cross vs the last paired shares before it (1 = identical)
    d["close_print_vs_imb_ratio"] = np.where(d["close_imb_paired_shares"] > 0, d["close_cross_shares"] / d["close_imb_paired_shares"], np.nan)
    return d


def venue_share_table(daily: pd.DataFrame, groups: list) -> pd.DataFrame:
    rows = []
    for gtype, gval, dates in groups:
        sub = daily[daily["date"].isin(dates)]
        for sym in SYMBOLS:
            s = sub[sub["symbol"] == sym]
            row = {"group_type": gtype, "group": gval, "symbol": sym, "n_days_total": int(s["date"].nunique()),
                   "n_days_complete": int(s["share_lit"].notna().sum())}
            for v in VENUE_ORDER:
                row[f"share_{v}_median"] = float(s[f"share_{v}"].median()) if s[f"share_{v}"].notna().any() else float("nan")
            for m in ("share_lit", "share_offex_residual", "fh_frac_of_lit"):
                st = summarize(s[m])
                for k in STATS:
                    row[f"{m}_{k}"] = st[k]
            rows.append(row)
    return pd.DataFrame(rows)


# =====================================================================================================================
# 10. COST-MODEL CHECK, DEPLOYABLE LIQUIDITY, PROFILE
# =====================================================================================================================
SIZE_BUCKETS = {"small ($100k-$250k)": [100_000, 250_000], "base ($500k-$1M)": [500_000, 1_000_000],
                "large ($2M-$5M)": [2_000_000, 5_000_000]}


def project_cost_model():
    """The cost model exactly as the backtester charges it (src/lib/costs.py defaults + data/half_spread.csv)."""
    hs = load_half_spreads() if load_half_spreads else {}
    return CostModel(half_spread_bps=hs) if CostModel else None


def cost_model_long(daily: pd.DataFrame) -> pd.DataFrame:
    """One row per (day, symbol, time, order size): measured walk-the-book cost vs the project cost model.
    measured = average of the buy and the sell median cost over the minute (both sides must be fillable).
    model (ex fee) = half-spread + 0.7 * sigma60 * sqrt(Q / ADV60$) - the fee is the same 1 bp in both worlds and is not
    part of the displayed book, so it is left out of the comparison (model_total includes it)."""
    cm = project_cost_model()
    if cm is None:
        return pd.DataFrame()
    parts = []
    for when in ("open", "close"):
        for size in SIZES:
            k = size // 1000
            b, s = daily.get(f"walk_{when}_buy_{k}k_med_bps"), daily.get(f"walk_{when}_sell_{k}k_med_bps")
            if b is None or s is None:
                continue
            measured = np.where(np.isfinite(b) & np.isfinite(s), (b + s) / 2.0, np.nan)
            q = daily.get(f"qhs_{when}_bps")
            hs_model = daily["symbol"].map(lambda x: cm.half_spread_bps.get(x, cm.default_half_spread_bps)).astype(float)
            root = np.sqrt(size / daily["adv60_usd"].astype(float))
            impact = cm.impact_k * daily["sigma60"].astype(float) * root * 1e4
            df = pd.DataFrame({
                "date": daily["date"], "symbol": daily["symbol"], "year": daily["year"], "period": daily["period"],
                "day_types": daily["day_types"], "when": "09:30-09:31" if when == "open" else "15:59-16:00",
                "order_usd": size, "measured_bps": measured, "measured_buy_bps": b, "measured_sell_bps": s,
                "quoted_half_spread_bps": q, "model_half_spread_bps": hs_model, "model_impact_bps": impact,
                "model_ex_fee_bps": hs_model + impact, "model_total_bps": hs_model + impact + cm.fee_bps})
            df["error_bps"] = df["model_ex_fee_bps"] - df["measured_bps"]          # > 0: model charges MORE than the book
            df["implied_k"] = (df["measured_bps"] - df["quoted_half_spread_bps"]) / (
                1e4 * daily["sigma60"].astype(float) * root)
            parts.append(df)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def cost_model_table(cml: pd.DataFrame, groups: list) -> pd.DataFrame:
    """Error of the cost model by group / symbol / time / size, and by size bucket (small / base / large)."""
    if cml.empty:
        return pd.DataFrame()
    rows = []
    wanted = [g for g in groups if g[0] in ("all_dev", "year", "post_dev") or g[1] == "current_snapshot"]
    for gtype, gval, dates in wanted:
        sub = cml[cml["date"].isin(dates)]
        for sym in SYMBOLS:
            for when, w in sub[sub["symbol"] == sym].groupby("when"):
                labelled = [(str(sz), w[w["order_usd"] == sz]) for sz in SIZES]
                labelled += [(name, w[w["order_usd"].isin(szs)]) for name, szs in SIZE_BUCKETS.items()]
                for label, x in labelled:
                    ok = x[np.isfinite(x["measured_bps"])]
                    n_all = len(x)
                    rows.append({
                        "group_type": gtype, "group": gval, "symbol": sym, "when": when, "order_size": label,
                        "n_obs": int(len(ok)), "share_fillable_both_sides": float(len(ok) / n_all) if n_all else float("nan"),
                        "measured_bps_median": float(ok["measured_bps"].median()) if len(ok) else float("nan"),
                        "measured_bps_p90": float(ok["measured_bps"].quantile(0.9)) if len(ok) else float("nan"),
                        "model_ex_fee_bps_median": float(ok["model_ex_fee_bps"].median()) if len(ok) else float("nan"),
                        "model_total_bps_median": float(ok["model_total_bps"].median()) if len(ok) else float("nan"),
                        "error_bps_median": float(ok["error_bps"].median()) if len(ok) else float("nan"),
                        "error_bps_p10": float(ok["error_bps"].quantile(0.1)) if len(ok) else float("nan"),
                        "error_bps_p90": float(ok["error_bps"].quantile(0.9)) if len(ok) else float("nan"),
                        "share_model_below_measured": float((ok["error_bps"] < 0).mean()) if len(ok) else float("nan"),
                        "implied_k_median": float(ok["implied_k"].median()) if len(ok) else float("nan"),
                        "implied_k_p25": float(ok["implied_k"].quantile(0.25)) if len(ok) else float("nan"),
                        "implied_k_p75": float(ok["implied_k"].quantile(0.75)) if len(ok) else float("nan")})
    return pd.DataFrame(rows)


CRITERIA = [   # (key, short description, entry/exit)
    ("entry_open_10pct", "Entry in the opening auction, <= 10% of the opening-cross volume", "entry"),
    ("entry_vwap_10pct", "Entry worked over the first hour, <= 10% of consolidated first-hour volume", "entry"),
    ("exit_close_10pct", "Exit in the closing auction, <= 10% of the closing-auction volume", "exit"),
    ("exit_vwap_10pct", "Exit worked over the last hour (incl. the closing cross), <= 10% of consolidated last-hour volume", "exit"),
    ("entry_mkt_10bps", "Entry as a marketable order in the 09:30-09:31 minute at <= 10 bps average cost", "entry"),
    ("entry_mkt_25bps", "Entry as a marketable order in the 09:30-09:31 minute at <= 25 bps average cost", "entry"),
    ("exit_mkt_10bps", "Exit as a marketable order in the 15:59-16:00 minute at <= 10 bps average cost", "exit"),
    ("exit_mkt_25bps", "Exit as a marketable order in the 15:59-16:00 minute at <= 25 bps average cost", "exit"),
]
PLANS = [   # (key, description, [criteria that must all hold])
    ("auction", "AUCTIONS: opening cross in + closing cross out, 10% of each cross", ["entry_open_10pct", "exit_close_10pct"]),
    ("patient", "PATIENT: 10% of first-hour volume in + 10% of last-hour volume out", ["entry_vwap_10pct", "exit_vwap_10pct"]),
    ("immediate_10bps", "IMMEDIATE <= 10 bps: marketable orders at 09:30 and 15:59", ["entry_mkt_10bps", "exit_mkt_10bps"]),
    ("immediate_25bps", "IMMEDIATE <= 25 bps: marketable orders at 09:30 and 15:59", ["entry_mkt_25bps", "exit_mkt_25bps"]),
]
PER_NAME_FRACTION = 0.5     # each side of a strategy trade is split equally across two names (MGM+WYNN | RRR+BYD)


def capacity_long(daily: pd.DataFrame) -> pd.DataFrame:
    """One row per (day, symbol): the $ that can be traded in ONE name under each criterion."""
    d = daily[["date", "symbol", "year", "period", "day_types"]].copy()
    d["entry_open_10pct"] = 0.10 * daily["open_cross_usd"]
    d["entry_vwap_10pct"] = 0.10 * daily["fh_cons_usd_est"]
    d["exit_close_10pct"] = 0.10 * daily["close_cross_usd"]
    d["exit_vwap_10pct"] = 0.10 * daily["lh_cons_usd_est"]
    for cb in CAP_BPS:
        for when, key in (("open", "entry"), ("close", "exit")):
            b, s = daily.get(f"cap{cb}_{when}_buy_usd"), daily.get(f"cap{cb}_{when}_sell_usd")
            d[f"{key}_mkt_{cb}bps"] = np.minimum(b, s) if b is not None and s is not None else np.nan
    for plan_key, _, crit in PLANS:
        d[f"plan_{plan_key}"] = d[crit].min(axis=1, skipna=False)
    return d


def deployable_tables(cap: pd.DataFrame, groups: list):
    """(per-name table, strategy-size table).  Strategy size = the base notional PER SIDE at weight 1 (each side is two
    names, so each name carries half): S_max = min over the four names of capacity / 0.5."""
    cols = [c[0] for c in CRITERIA] + [f"plan_{p[0]}" for p in PLANS]
    rows_name, rows_strat = [], []
    for gtype, gval, dates in groups:
        sub = cap[cap["date"].isin(dates)]
        if sub.empty:
            continue
        for sym in SYMBOLS:
            s = sub[sub["symbol"] == sym]
            for c in cols:
                st = summarize(s[c])
                rows_name.append({"group_type": gtype, "group": gval, "symbol": sym, "criterion": c, "n_days": st["n"],
                                  "capacity_usd_median": st["median"], "capacity_usd_mean": st["mean"],
                                  "capacity_usd_p10": st["p10"], "capacity_usd_p90": st["p90"],
                                  "share_days_500k_fits": float((s[c] >= 500_000).sum() / max(1, s[c].notna().sum())),
                                  "share_days_1m_fits": float((s[c] >= 1_000_000).sum() / max(1, s[c].notna().sum()))})
        wide = {c: sub.pivot(index="date", columns="symbol", values=c).reindex(columns=SYMBOLS) for c in cols}
        for c in cols:
            w = wide[c].dropna()                                    # days on which all four names have the number
            if w.empty:
                continue
            strat = w.min(axis=1) / PER_NAME_FRACTION
            binding = w.idxmin(axis=1)
            vc = binding.value_counts()
            rows_strat.append({"group_type": gtype, "group": gval, "criterion": c, "n_days": int(len(w)),
                               "max_strategy_per_side_usd_median": float(strat.median()),
                               "max_strategy_per_side_usd_p10": float(strat.quantile(0.10)),
                               "max_strategy_per_side_usd_p90": float(strat.quantile(0.90)),
                               "at_weight2_median": float(strat.median() / 2.0),
                               "binding_name": str(vc.index[0]), "binding_share_of_days": float(vc.iloc[0] / len(w)),
                               "binding_names_all": "; ".join(f"{k} {v / len(w):.0%}" for k, v in vc.items()),
                               "share_days_base_1m_fits": float((strat >= 1_000_000).mean())})
    return pd.DataFrame(rows_name), pd.DataFrame(rows_strat)


def deployable_limits(strat: pd.DataFrame) -> pd.DataFrame:
    """A tiny table for Step 4's capacity curve (src/step4_metrics.find_liquidity_limit looks for a numeric column whose name contains
    'deployable' in results/tables/liquidity_deployable*.csv): the largest base notional per side under each execution plan, on the
    median DEVELOPMENT day only (decision D40 - the 2025-26 days never reach the development backtest).  The column names of the two
    big deployable tables deliberately avoid that word so a min over them can never mix groups or 2025-26 rows."""
    rows = []
    for key, desc, _ in PLANS:
        r = strat[(strat["group_type"] == "all_dev") & (strat["criterion"] == f"plan_{key}")]
        if r.empty:
            continue
        r = r.iloc[0]
        rows.append({"rule": key, "description": desc, "deployable_usd_per_side_median": r["max_strategy_per_side_usd_median"],
                     "deployable_usd_per_side_p10": r["max_strategy_per_side_usd_p10"],
                     "deployable_usd_per_side_at_weight2_median": r["at_weight2_median"], "binding_name": r["binding_name"],
                     "share_days_1m_base_fits": r["share_days_base_1m_fits"], "n_days": r["n_days"], "sample": "development days 2018-2024"})
    return pd.DataFrame(rows)


CAPITAL_PLANS = [("auction", "Auctions (open cross in, close cross out; <= 10% of each)"),
                 ("patient", "Worked over the day's ends (<= 10% of first-hour / last-hour volume)"),
                 ("immediate_10bps", "Marketable orders at 09:30 / 15:59, <= 10 bps average cost"),
                 ("immediate_25bps", "Marketable orders at 09:30 / 15:59, <= 25 bps average cost")]
CAPITAL_STRATA = [("development 2018-2024", "all_dev", "2018-2024"),                      # the only stratum that may feed the backtest (D40)
                  ("2025-2026 days (liquidity description only, D40)", "post_dev", "2025-2026")]
STRATEGY_ROW = "STRATEGY base $ per side (smallest name / 0.5)"


def deployable_capital_table(dep: pd.DataFrame, strat: pd.DataFrame, au: pd.DataFrame) -> pd.DataFrame:
    """THE per-name DEPLOYABLE CAPITAL table (the liquidity input of the quant note).  One row per stratum and name: the $ that ONE
    trade (an entry plus an exit, smaller of the two) can use in that name under each execution plan on the median / 10th-percentile
    sampled day, and the share of days a base-size leg ($500k per name = $1M per side at weight 1) fits.  A STRATEGY row per stratum
    gives the largest base notional per side (smallest name / 0.5, the binding name in `*_binding`).  Strata: the development days
    (2018-2024) and, SEPARATELY, the 2025-26 days that only describe today's market (decision D40: they never feed the backtest)."""
    rows = []
    for label, gtype, gval in CAPITAL_STRATA:
        for s in SYMBOLS:
            row = {"stratum": label, "row": s, "listing_venue": LISTING_VENUE[s],
                   "adv_usd_median": _one(au, "yf_dollar_volume_median", group_type=gtype, group=gval, symbol=s)}
            for key, _ in CAPITAL_PLANS:
                cond = dict(group_type=gtype, group=gval, symbol=s, criterion=f"plan_{key}")
                row[f"{key}_n_days"] = _one(dep, "n_days", **cond)
                row[f"{key}_usd_median"] = _one(dep, "capacity_usd_median", **cond)
                row[f"{key}_usd_p10"] = _one(dep, "capacity_usd_p10", **cond)
                row[f"{key}_share_days_base_fits"] = _one(dep, "share_days_500k_fits", **cond)
                row[f"{key}_binding"] = ""
            rows.append(row)
        srow = {"stratum": label, "row": STRATEGY_ROW, "listing_venue": "", "adv_usd_median": float("nan")}
        for key, _ in CAPITAL_PLANS:
            cond = dict(group_type=gtype, group=gval, criterion=f"plan_{key}")
            srow[f"{key}_n_days"] = _one(strat, "n_days", **cond)
            srow[f"{key}_usd_median"] = _one(strat, "max_strategy_per_side_usd_median", **cond)
            srow[f"{key}_usd_p10"] = _one(strat, "max_strategy_per_side_usd_p10", **cond)
            srow[f"{key}_share_days_base_fits"] = _one(strat, "share_days_base_1m_fits", **cond)
            r = strat[(strat["group_type"] == gtype) & (strat["group"] == gval) & (strat["criterion"] == f"plan_{key}")]
            srow[f"{key}_binding"] = (f"{r['binding_name'].iloc[0]} ({100 * float(r['binding_share_of_days'].iloc[0]):.0f}% of days)"
                                      if len(r) else "")
        rows.append(srow)
    return pd.DataFrame(rows)


def profile_table(profile: pd.DataFrame, plan: pd.DataFrame) -> pd.DataFrame:
    """Median across development days of spread / depth at mid-minute marks through each window."""
    if profile.empty:
        return pd.DataFrame()
    dev_dates = set(plan[plan["period"] == "dev"]["date"])
    p = profile[profile["date"].isin(dev_dates)].copy()
    rows = []
    for (sym, window, k), g in p.groupby(["symbol", "window", "k"]):
        base = WINDOWS[window][0]
        clock = (pd.Timestamp(f"2000-01-01 {base}") + pd.Timedelta(seconds=int(k))).strftime("%H:%M:%S")
        rows.append({"symbol": sym, "window": window, "clock_et": clock,
                     "minutes_from_window_start": (int(k) - 30) / 60 + 0.5,
                     "n_days": int(g["date"].nunique()), "venues_quoting_median": float(g["quoting"].median()),
                     "qhs_bps_median": float(g["qhs_bps"].median()), "qhs_rl_bps_median": float(g["qhs_rl_bps"].median()),
                     "depth10_usd_median": float(g["depth10_usd"].median()), "depth25_usd_median": float(g["depth25_usd"].median())})
    return pd.DataFrame(rows).sort_values(["symbol", "window", "minutes_from_window_start"]).reset_index(drop=True)


def half_spread_multivenue(daily: pd.DataFrame) -> pd.DataFrame:
    """Multi-venue NBBO half-spread per name, in the layout of data/half_spread.csv, for the cost model's VARIANT in Step 3.

    DEVELOPMENT DAYS ONLY (decision D20/D40): the 2025-26 liquidity-description days never enter a number that could feed the
    development backtest.  `half_spread_bps` = the average of the median quoted half-spread at the fill minute (09:30-09:31)
    and at 15:59, because every trade pays one entry and one exit half-spread."""
    dev = daily[daily["period"] == "dev"]
    assert dev["date"].max() <= DEV_END, "a post-development day leaked into the cost-model input"
    rows = []
    for s in SYMBOLS:
        x = dev[dev["symbol"] == s]
        q_open, q_close = nanmedian0(x["qhs_open_bps"]), nanmedian0(x["qhs_close_bps"])
        rows.append({"symbol": s, "half_spread_bps": nanmean0([q_open, q_close]), "quoted_open_bps": q_open,
                     "quoted_close_bps": q_close, "quoted_first_hour_bps": nanmedian0(x["qhs_fh_bps"]),
                     "effective_close_bps": nanmedian0(x["eff_eff_bps_sizew"]),
                     "n_days": int(x["qhs_open_bps"].notna().sum()), "first_day": x["date"].min(), "last_day": x["date"].max()})
    return pd.DataFrame(rows)


# =====================================================================================================================
# 11. DRIVER: loop over the sampled days, build every table
# =====================================================================================================================
OUT = {"tables": TABLES, "plots": PLOTS, "md": STUDY_MD}      # --out-dir changes these (smoke tests must not touch results/)


def write_csv(df: pd.DataFrame, name: str) -> Path:
    path = Path(OUT["tables"]) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    df.round(6).to_csv(path, index=False)
    return path


def collect(plan: pd.DataFrame, excl: set, degraded: set) -> dict:
    """Run process_day on every sampled day (one day in memory at a time) and gather the small per-day results."""
    daily_rows, dv_rows, prof_rows, cov_rows = [], [], [], []
    walk_store = {}
    t_all = time.time()
    for n, (_, prow) in enumerate(plan.iterrows(), 1):
        date = prow["date"]
        t0 = time.time()
        r = process_day(date, prow, excl, degraded)
        daily_rows.extend(r["rows"].values())
        dv_rows.extend(r["depth_venue"])
        for key, v in r["walk"].items():
            walk_store[(date,) + key] = v
        prof_rows.extend(r["profile"])
        m = r["meta"]
        cov_rows.append({"date": date, "day_types": prow["day_types"], "period": prow["period"],
                         "book_venues_am": " ".join(m["venues_am"]), "book_venues_pm": " ".join(m["venues_pm"]),
                         "n_book_venues_am": len(m["venues_am"]), "n_book_venues_pm": len(m["venues_pm"]),
                         "trade_venues_found": len(m["vol"]["venues_found"]) if "vol" in m else 0,
                         "trade_venues_expected": len(m["vol"]["venues_expected"]) if "vol" in m else 0,
                         "trades_complete": bool(m["vol"]["complete"]) if "vol" in m else False,
                         "databento_degraded_day": bool(m["vol"]["degraded"]) if "vol" in m else False})
        if n % 10 == 0 or n == len(plan):
            pk = peak_memory_mb()
            print(f"  {n}/{len(plan)} days done ({time.time() - t_all:.0f}s total, last day {time.time() - t0:.1f}s), "
                  f"peak working set {pk[0]:.0f} MB, peak commit {pk[1]:.0f} MB")
    return {"daily": pd.DataFrame(daily_rows), "depth_venue": pd.DataFrame(dv_rows), "profile": pd.DataFrame(prof_rows),
            "coverage": pd.DataFrame(cov_rows), "walk": walk_store}


DAILY_SUMMARY_METRICS = ["qhs_open_bps", "qhs_open_rl_bps", "qhs_fh_bps", "qhs_close_bps", "qhs_close_rl_bps",
                         "eff_eff_bps_sizew", "eff_eff_bps_median", "eff_quoted_bps_at_prints",
                         "qhs_open_frac_ok", "qhs_open_frac_locked", "qhs_open_frac_crossed", "qhs_open_frac_missing",
                         "qhs_close_frac_ok", "qhs_close_frac_locked", "qhs_close_frac_crossed", "qhs_close_frac_missing",
                         "quoting_open", "quoting_close"]


def auction_check_table(daily: pd.DataFrame) -> pd.DataFrame:
    """How trustworthy are the auction numbers?  Per name and year (development days): how the closing cross was found, how
    the last imbalance 'paired shares' compare with the printed cross (Nasdaq ~1, NYSE ~1.5 in the early years), whether the
    opening auction finished inside the saved window, and opening cross vs the first minute's volume (must be <= 1)."""
    d = daily[daily["period"] == "dev"].copy()
    rows = []
    for (sym, yr), g in list(d.groupby(["symbol", "year"])) + [((sym, "all"), x) for sym, x in d.groupby("symbol")]:
        n = len(g)
        src = g["close_cross_source"].fillna("none")
        have_open = g["open_imb_complete"].dropna() if "open_imb_complete" in g else pd.Series(dtype=bool)   # days with an opening imbalance feed
        rows.append({"symbol": sym, "year": yr, "listing_venue": LISTING_VENUE[sym], "n_days": n,
                     "close_found_by_prints": float((src == "prints").mean()), "close_found_by_late_bars": float((src == "late_bars").mean()),
                     "close_not_found": float((src == "none").mean()),
                     "close_print_over_last_paired_median": float(g["close_print_vs_imb_ratio"].median()),
                     "close_print_over_last_paired_p10": float(g["close_print_vs_imb_ratio"].quantile(0.1)),
                     "close_print_over_last_paired_p90": float(g["close_print_vs_imb_ratio"].quantile(0.9)),
                     "close_cross_seconds_after_16_median": float(g["close_cross_sec_after_16"].median()),
                     "n_days_with_open_imbalance": int(len(have_open)),
                     "open_auction_finished_in_window": float(have_open.astype(bool).mean()) if len(have_open) else float("nan"),
                     "open_paired_over_first_minute_volume_median": float(g["open_cross_ratio_to_first_bar"].median()),
                     "open_paired_over_first_minute_volume_max": float(g["open_cross_ratio_to_first_bar"].max())})
    return pd.DataFrame(rows)


def build_tables(data: dict, plan: pd.DataFrame) -> dict:
    """Turn the collected per-day results into the liquidity_*.csv tables.  Returns the tables (also written to disk)."""
    groups = build_groups(plan)
    daily = attach_consolidated_volume(data["daily"].reset_index(drop=True))
    daily = add_volume_shares(daily)
    t = {"groups": groups, "daily": daily}
    t["quoted_spread"] = group_stats_table(daily, groups, DAILY_SUMMARY_METRICS)
    t["depth"] = depth_table(daily, groups)
    t["depth_venue"] = depth_venue_table(data["depth_venue"], groups)
    t["walk"] = walk_table(data["walk"], groups)
    t["venue_shares"] = venue_share_table(daily, groups)
    auction_metrics = ["close_cross_shares", "close_cross_usd", "close_cross_frac_of_day", "close_cross_sec_after_16",
                       "open_cross_shares", "open_cross_usd", "open_cross_frac_of_day", "open_cross_ratio_to_first_bar",
                       "close_print_vs_imb_ratio", "open_imb_age_sec", "fh_cons_shares_est", "fh_cons_usd_est", "fh_frac_of_lit",
                       "fh_frac_of_day", "lh_cons_shares_est", "lh_cons_usd_est", "lh_frac_of_lit", "lh_frac_of_day",
                       "yf_volume", "yf_dollar_volume"]
    t["auctions"] = group_stats_table(daily, groups, [m for m in auction_metrics if m in daily.columns])
    cml = cost_model_long(daily)
    t["cost_model_long"] = cml
    t["cost_model"] = cost_model_table(cml, groups)
    cap = capacity_long(daily)
    t["capacity_long"] = cap
    t["deployable"], t["deployable_strategy"] = deployable_tables(cap, groups)
    t["deployable_capital"] = deployable_capital_table(t["deployable"], t["deployable_strategy"], t["auctions"])
    t["profile"] = profile_table(data["profile"], plan)
    t["half_spread_mv"] = half_spread_multivenue(daily)
    t["coverage"] = data["coverage"]
    # --- write
    write_csv(daily, "liquidity_daily_detail.csv")
    write_csv(t["quoted_spread"], "liquidity_quoted_spread.csv")
    write_csv(t["depth"], "liquidity_depth.csv")
    write_csv(t["depth_venue"], "liquidity_depth_by_venue.csv")
    write_csv(t["walk"], "liquidity_walk_the_book.csv")
    write_csv(t["venue_shares"], "liquidity_venue_shares.csv")
    write_csv(t["auctions"], "liquidity_auctions.csv")
    write_csv(t["cost_model"], "liquidity_cost_model_check.csv")
    write_csv(cap, "liquidity_capacity_daily.csv")                    # one row per day and name: the $ each rule allows
    write_csv(t["deployable"], "liquidity_deployable.csv")
    write_csv(t["deployable_strategy"], "liquidity_deployable_strategy.csv")
    write_csv(deployable_limits(t["deployable_strategy"]), "liquidity_deployable_limits.csv")
    write_csv(t["deployable_capital"], "liquidity_deployable_capital.csv")                # the per-name DEPLOYABLE CAPITAL table
    write_csv(t["profile"], "liquidity_profile.csv")
    write_csv(t["coverage"], "liquidity_data_coverage.csv")
    write_csv(t["half_spread_mv"], "liquidity_half_spread_multivenue.csv")
    if Path(OUT["tables"]) == TABLES:          # a --out-dir smoke test must not touch data/
        (DATA / "liquidity").mkdir(parents=True, exist_ok=True)
        t["half_spread_mv"].round(6).to_csv(DATA / "liquidity" / "half_spread_multivenue.csv", index=False)
    t["auction_checks"] = auction_check_table(daily)
    write_csv(t["auction_checks"], "liquidity_auction_checks.csv")
    return t


# =====================================================================================================================
# 12. CHARTS  (matplotlib, static PNG; palette = the validated dataviz default, see the study's chart notes)
# =====================================================================================================================
# Colours: the first five categorical slots of the validated palette (adjacent pairs pass CVD >= 8 and normal-vision
# >= 15; the first three also pass all-pairs, which is what the small-multiple line charts use).  Three of the slots
# (aqua, yellow, magenta) are under 3:1 on the light surface, so every chart ALSO has a legend and direct labels, and every
# chart has a CSV twin in results/tables/ (the 'table view').
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
SYMBOL_COLOR = {"MGM": CAT[0], "WYNN": CAT[1], "RRR": CAT[2], "BYD": CAT[3]}      # fixed: a name keeps its colour
GROUP_COLOR = dict(zip(GROUP_ORDER, CAT[:5]))
OFFEX_COLOR = "#c3c2b7"                                                           # neutral grey for 'not on a lit venue'


def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
        "axes.titlecolor": INK, "axes.titleweight": "bold", "axes.titlesize": 10, "xtick.color": MUTED,
        "ytick.color": MUTED, "text.color": INK, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-", "axes.axisbelow": True,
        "legend.frameon": False, "legend.fontsize": 8.5, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round"})
    return plt


def _usd_fmt(x, pos=None):
    if x >= 1e6:
        return f"${x / 1e6:g}M"
    if x >= 1e3:
        return f"${x / 1e3:g}k"
    return f"${x:g}"


def _save(fig, name: str) -> Path:
    path = Path(OUT["plots"]) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    import matplotlib.pyplot as plt
    plt.close(fig)
    return path


CHART_TOP = 0.86       # axes end here (fraction of the figure height); the title and a (wrapped) subtitle sit above


def _titles(fig, title: str, subtitle: str):
    """Bold title and a grey subtitle wrapped to the figure width (at most two lines, so it can never run off the edge)."""
    import textwrap
    fig.text(0.012, 0.985, title, ha="left", va="top", fontsize=12, fontweight="bold", color=INK)
    lines = textwrap.wrap(subtitle, width=int(fig.get_figwidth() * 13.5))      # keep subtitles under two lines
    fig.text(0.012, 0.947, "\n".join(lines), ha="left", va="top", fontsize=8.5, color=INK2, linespacing=1.3)


def plot_depth_by_venue(t: dict) -> Path | None:
    dv = t["depth_venue"]
    if dv.empty:
        return None
    plt = _mpl()
    d = dv[(dv["group_type"] == "all_dev") & (dv["band_bps"] == 25)]
    if d.empty:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    n_days = int(d["n_days"].max())
    for ax, when in zip(axes, ("09:30-09:31", "15:59-16:00")):
        x = np.arange(len(SYMBOLS))
        bottom = np.zeros(len(SYMBOLS))
        for g in GROUP_ORDER:
            vals = np.array([d[(d["symbol"] == s) & (d["when"] == when) & (d["venue_group"] == g)]["mean_depth_usd"].sum()
                             for s in SYMBOLS])
            ax.bar(x, vals, 0.42, bottom=bottom, color=GROUP_COLOR[g], edgecolor=SURFACE, linewidth=1.5, label=g)
            bottom += vals
        for xi, tot in zip(x, bottom):
            ax.text(xi, tot, f_usd(tot), ha="center", va="bottom", fontsize=8.5, color=INK2)
        ax.set_xticks(x, SYMBOLS)
        ax.set_title("Fill minute 09:30-09:31" if when.startswith("09") else "Last minute before the close 15:59-16:00",
                     loc="left")
        ax.yaxis.set_major_formatter(plt.FuncFormatter(_usd_fmt))
        ax.set_ylim(0, bottom.max() * 1.15 if bottom.max() > 0 else 1)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("displayed $ within 25 bps of mid, both sides")
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, bbox_to_anchor=(0.5, 0.0))
    _titles(fig, "Displayed depth by venue, top-10 levels, within 25 bps of mid",
            f"Average over the sampled development days 2018-2024 ({n_days} days); each panel has its own scale. "
            "Depth beyond the 10th level of any venue is not visible.")
    fig.tight_layout(rect=(0, 0.06, 1, CHART_TOP))
    return _save(fig, "liquidity_depth_by_venue.png")


def _walk_curve(w: pd.DataFrame, symbol: str, when: str, book: str, max_exh: float = 0.5, min_filled: int = 30):
    """(order sizes, cost bps) where both sides are fillable often enough; NaN otherwise."""
    xs, ys = [], []
    for size in SIZES:
        r = w[(w["symbol"] == symbol) & (w["when"] == when) & (w["book"] == book) & (w["order_usd"] == size)]
        b, s = r[r["side"] == "buy"], r[r["side"] == "sell"]
        if len(b) != 1 or len(s) != 1:
            xs.append(size); ys.append(np.nan); continue
        ok = (b["exhausted_share"].iloc[0] <= max_exh and s["exhausted_share"].iloc[0] <= max_exh and
              b["n_filled"].iloc[0] >= min_filled and s["n_filled"].iloc[0] >= min_filled)
        xs.append(size)
        ys.append((b["cost_bps_median"].iloc[0] + s["cost_bps_median"].iloc[0]) / 2.0 if ok else np.nan)
    return np.array(xs, dtype=float), np.array(ys, dtype=float)


def plot_walk_the_book(t: dict) -> Path | None:
    w = t["walk"]
    if w.empty:
        return None
    plt = _mpl()
    w = w[w["group_type"] == "all_dev"]
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.4), sharex=True)
    books = [("all venues", CAT[0]), ("Nasdaq only", CAT[1]), ("NYSE only", CAT[2])]
    for r, when in enumerate(("09:30-09:31", "15:59-16:00")):
        for c, sym in enumerate(SYMBOLS):
            ax = axes[r, c]
            for book, col in books:
                xs, ys = _walk_curve(w, sym, when, book)
                if np.isfinite(ys).any():
                    ax.plot(xs, ys, color=col, lw=1.2, marker="o", ms=4, markeredgecolor=SURFACE, markeredgewidth=1.0,
                            label=book)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_ylim(0.8, 500)
            ax.set_yticks([1, 3, 10, 30, 100, 300], ["1", "3", "10", "30", "100", "300"])
            ax.set_xticks(SIZES, [_usd_fmt(s) for s in SIZES], rotation=45, ha="right")
            ax.minorticks_off()
            if r == 0:
                ax.set_title(sym, loc="left")
            if c == 0:
                ax.set_ylabel(("fill minute\n" if r == 0 else "15:59-16:00\n") + "cost vs mid (bps, log)")
    h, l = axes[0, 0].get_legend_handles_labels()
    for ax in axes.ravel():
        hh, ll = ax.get_legend_handles_labels()
        if len(ll) > len(l):
            h, l = hh, ll
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0))
    _titles(fig, "Cost of a marketable order that walks the displayed book (average of buy and sell)",
            "Median over 1-second snapshots on the sampled development days 2018-2024. A point is drawn only where the displayed "
            "top-10 books could fill the order in at least half the snapshots; a missing point = book exhausted.")
    fig.tight_layout(rect=(0, 0.05, 1, CHART_TOP))
    return _save(fig, "liquidity_walk_the_book.png")


def plot_venue_shares(t: dict) -> Path | None:
    daily = t["daily"]
    d = daily[(daily["period"] == "dev") & daily["share_lit"].notna()].copy()
    if d.empty:
        return None
    plt = _mpl()
    fig, axes = plt.subplots(1, 4, figsize=(13, 4.4), sharey=True)
    years = sorted(d["year"].unique())
    for ax, sym in zip(axes, SYMBOLS):
        s = d[d["symbol"] == sym]
        x = np.arange(len(years))
        bottom = np.zeros(len(years))
        for g in GROUP_ORDER:
            cols = [f"share_{v}" for v in VENUE_ORDER if VENUE_GROUP[v] == g]
            vals = np.array([s[s["year"] == y][cols].fillna(0).sum(axis=1).mean() if (s["year"] == y).any() else 0.0 for y in years])
            ax.bar(x, vals, 0.62, bottom=bottom, color=GROUP_COLOR[g], edgecolor=SURFACE, linewidth=1.2, label=g)
            bottom += vals
        off = np.array([s[s["year"] == y]["share_offex_residual"].mean() if (s["year"] == y).any() else 0.0 for y in years])
        ax.bar(x, off, 0.62, bottom=bottom, color=OFFEX_COLOR, edgecolor=SURFACE, linewidth=1.2, label="Off-exchange / uncaptured")
        ax.set_xticks(x, [str(y) for y in years], rotation=45, ha="right")
        ax.set_title(sym, loc="left")
        ax.set_ylim(0, 1.0)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, p: f"{v:.0%}"))
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("share of consolidated volume")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=6, bbox_to_anchor=(0.5, 0.0))
    _titles(fig, "Who trades the four names: venue shares of consolidated volume",
            "Mean of daily shares, sampled days where every venue's trade file was pulled. Before 2023-03-28 Databento has no feed for IEX, MEMX, "
            "MIAX Pearl, NYSE Chicago and NYSE National, so the grey block overstates true off-exchange volume in 2018-2022.")
    fig.tight_layout(rect=(0, 0.07, 1, CHART_TOP))
    return _save(fig, "liquidity_venue_shares.png")


def plot_deployable(t: dict) -> Path | None:
    dep, strat = t["deployable"], t["deployable_strategy"]
    if dep.empty:
        return None
    plt = _mpl()
    dep = dep[dep["group_type"] == "all_dev"]
    panels = [("entry_open_10pct", "Entry: 10% of opening cross"), ("entry_vwap_10pct", "Entry: 10% of first-hour volume"),
              ("entry_mkt_10bps", "Entry: marketable, <= 10 bps"), ("entry_mkt_25bps", "Entry: marketable, <= 25 bps"),
              ("exit_close_10pct", "Exit: 10% of closing cross"), ("exit_vwap_10pct", "Exit: 10% of last-hour volume"),
              ("exit_mkt_10bps", "Exit: marketable, <= 10 bps"), ("exit_mkt_25bps", "Exit: marketable, <= 25 bps")]
    fig, axes = plt.subplots(2, 4, figsize=(14, 6.2))
    x = np.arange(len(SYMBOLS))
    for ax, (crit, ttl) in zip(axes.ravel(), panels):
        vals = []
        for s in SYMBOLS:
            r = dep[(dep["symbol"] == s) & (dep["criterion"] == crit)]
            vals.append(float(r["capacity_usd_median"].iloc[0]) if len(r) else np.nan)
        vals = np.array(vals)
        bind = int(np.nanargmin(vals)) if np.isfinite(vals).any() else -1
        colors = [CAT[1] if i == bind else CAT[0] for i in range(len(SYMBOLS))]
        ax.bar(x, np.nan_to_num(vals), 0.5, color=colors, edgecolor=SURFACE, linewidth=1.2)
        for xi, v in zip(x, vals):
            ax.text(xi, (v if np.isfinite(v) else 0), f_usd(v) if np.isfinite(v) else "n/a",
                    ha="center", va="bottom", fontsize=8.5, color=INK2)
        ax.axhline(500_000, color=INK2, lw=0.9)
        ax.set_xticks(x, SYMBOLS)
        ax.set_title(ttl, loc="left", fontsize=9)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(_usd_fmt))
        ax.grid(axis="x", visible=False)
    axes[0, 0].set_ylabel("$ per name (median day)")
    axes[1, 0].set_ylabel("$ per name (median day)")
    for ax in axes.ravel():
        top = max([p.get_height() for p in ax.patches] + [0.0])
        ax.set_ylim(0, max(1.25 * top, 650_000))
    _titles(fig, "Deployable $ per name under each execution rule (orange = the binding, smallest name)",
            "Horizontal line = $500k per name, the base order at weight 1 (two names per side). Median over the sampled development days 2018-2024.")
    fig.tight_layout(rect=(0, 0, 1, CHART_TOP))
    return _save(fig, "liquidity_deployable.png")


def plot_cost_model(t: dict) -> Path | None:
    c = t["cost_model"]
    if c.empty:
        return None
    plt = _mpl()
    c = c[(c["group_type"] == "all_dev") & c["order_size"].str.fullmatch(r"\d+")].copy()
    c["order_usd"] = c["order_size"].astype(int)
    fig, axes = plt.subplots(1, 4, figsize=(13, 4.2), sharey=True)
    for ax, sym in zip(axes, SYMBOLS):
        s = c[c["symbol"] == sym]
        for when, col, lab in (("09:30-09:31", CAT[0], "measured, fill minute"), ("15:59-16:00", CAT[2], "measured, 15:59")):
            r = s[(s["when"] == when) & (s["n_obs"] >= 8)].sort_values("order_usd")
            if len(r):
                ax.plot(r["order_usd"], r["measured_bps_median"], color=col, lw=1.2, marker="o", ms=4,
                        markeredgecolor=SURFACE, markeredgewidth=1.0, label=lab)
        r = s[s["when"] == "15:59-16:00"].sort_values("order_usd")
        if len(r):
            ax.plot(r["order_usd"], r["model_ex_fee_bps_median"], color=CAT[1], lw=1.2, marker="o", ms=4,
                    markeredgecolor=SURFACE, markeredgewidth=1.0, label="project cost model (no fee)")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylim(0.8, 500)
        ax.set_yticks([1, 3, 10, 30, 100, 300], ["1", "3", "10", "30", "100", "300"])
        ax.set_xticks(SIZES, [_usd_fmt(v) for v in SIZES], rotation=45, ha="right")
        ax.minorticks_off()
        ax.set_title(sym, loc="left")
    axes[0].set_ylabel("cost vs mid (bps, log)")
    h, l = axes[0].get_legend_handles_labels()
    for ax in axes:
        hh, ll = ax.get_legend_handles_labels()
        if len(ll) > len(l):
            h, l = hh, ll
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0))
    _titles(fig, "Project cost model vs what the displayed book charges",
            "Model = half-spread + 0.7 x sigma60 x sqrt(Q / ADV60$) (fee excluded). Measured = walk the all-venue book. Median over development "
            "days; measured points need >= 8 days fillable on both sides.")
    fig.tight_layout(rect=(0, 0.08, 1, CHART_TOP))
    return _save(fig, "liquidity_cost_model_check.png")


def plot_profile(t: dict) -> Path | None:
    p = t["profile"]
    if p.empty:
        return None
    plt = _mpl()
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.2))
    for c, window in enumerate(("am", "pm")):
        for r, (col, ylab) in enumerate((("qhs_bps_median", "quoted half-spread (bps, log)"),
                                         ("depth25_usd_median", "displayed $ within 25 bps (log)"))):
            ax = axes[r, c]
            for sym in SYMBOLS:
                s = p[(p["symbol"] == sym) & (p["window"] == window)]
                if len(s) == 0:
                    continue
                xs = s["minutes_from_window_start"] + (0 if window == "am" else 0)
                ax.plot(xs, s[col].where(s[col] > 0), color=SYMBOL_COLOR[sym], lw=1.2, label=sym)
            ax.set_yscale("log")
            if r == 0:
                ax.set_title("First hour after the open (minutes after 09:30)" if window == "am"
                             else "Into the close (minutes after 15:30)", loc="left")
            ax.set_xlabel("minutes")
            if c == 0:
                ax.set_ylabel(ylab)
            if col.startswith("depth"):
                ax.yaxis.set_major_locator(plt.LogLocator(base=10, subs=(1.0, 3.0)))      # ticks at 1, 3, 10, 30 ...
                ax.yaxis.set_major_formatter(plt.FuncFormatter(_usd_fmt))
            ax.set_xlim(0, 60 if window == "am" else 30)
            if col.startswith("qhs"):
                ax.set_yticks([1, 2, 5, 10, 20, 50, 100], ["1", "2", "5", "10", "20", "50", "100"])
            ax.minorticks_off()
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.0))
    _titles(fig, "How fast liquidity arrives: spread and depth through the window",
            "Median over sampled development days at mid-minute marks (all venues pulled for the day, top-10 levels). The 09:30-09:31 "
            "book is the one a 09:30 market order faces. A gap = nothing displayed within 25 bps.")
    fig.tight_layout(rect=(0, 0.05, 1, CHART_TOP))
    return _save(fig, "liquidity_profile.png")


def make_plots(t: dict) -> list:
    out = []
    for fn in (plot_depth_by_venue, plot_walk_the_book, plot_venue_shares, plot_deployable, plot_cost_model, plot_profile):
        try:
            p = fn(t)
            if p:
                out.append(p)
                print(f"  wrote {p}")
        except Exception as e:                                       # a chart problem must never lose the tables
            print(f"  WARNING: {fn.__name__} failed: {type(e).__name__}: {e}")
    return out


# =====================================================================================================================
# 13. THE WRITTEN STUDY  (results/liquidity_study.md) - every number below is read from the tables, never typed in
# =====================================================================================================================
def _nan(x) -> bool:
    return x is None or (isinstance(x, (float, np.floating)) and not np.isfinite(x))


def f_num(x, nd: int = 1) -> str:
    return "n/a" if _nan(x) else f"{x:,.{nd}f}"


def f_usd(x) -> str:
    """$ with k / M suffix, 3 significant digits."""
    if _nan(x):
        return "n/a"
    x = float(x)
    if abs(x) >= 1e6:
        return f"${x / 1e6:.2f}M" if abs(x) < 1e7 else f"${x / 1e6:.1f}M"
    if abs(x) >= 1e3:
        return f"${x / 1e3:.0f}k" if abs(x) >= 1e4 else f"${x / 1e3:.1f}k"
    return f"${x:.0f}"


def f_pct(x, nd: int = 0) -> str:
    return "n/a" if _nan(x) else f"{100 * x:.{nd}f}%"


def md_table(headers: list, rows: list) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


def _one(df: pd.DataFrame, col: str, **cond):
    """First value of `col` in the rows matching the conditions (NaN if none)."""
    if df is None or df.empty or col not in df.columns:
        return float("nan")
    m = pd.Series(True, index=df.index)
    for k, v in cond.items():
        m &= df[k] == v
    r = df[m]
    return float(r[col].iloc[0]) if len(r) else float("nan")


def walk_summary(wk: pd.DataFrame, group: str, symbol: str, when: str, book: str, size: int, min_filled: int = 30):
    """(walk-the-book cost in bps averaged over the buy and the sell side, share of snapshots the displayed book could not fill,
    averaged over both sides).  The cost is NaN unless BOTH sides were filled in at least `min_filled` snapshots."""
    cells = [tuple(_one(wk, col, group_type=group, symbol=symbol, when=when, book=book, side=side, order_usd=size)
                   for col in ("cost_bps_median", "exhausted_share", "n_filled")) for side in ("buy", "sell")]
    ok = all((not _nan(c[0])) and c[2] >= min_filled for c in cells)
    return (float(np.mean([c[0] for c in cells])) if ok else float("nan")), nanmean0([c[1] for c in cells])


def walk_text(wk: pd.DataFrame, group: str, symbol: str, when: str, book: str, size: int) -> str:
    """'cost (share not fillable)' for a table cell, e.g. '3.4 (0%)' or 'n/a (87%)'."""
    cost, exh = walk_summary(wk, group, symbol, when, book, size)
    return f"{f_num(cost)} ({f_pct(exh)})" if not _nan(cost) else f"n/a ({f_pct(exh)})"


def spend_summary() -> dict:
    """Databento spend of this study (the pull's ledger rows) and of the whole project."""
    p = RAW_DB / "spend_log.csv"
    if not p.exists():
        return {}
    sp = pd.read_csv(p)
    mine = sp[sp["request"].str.match(r"^(book|trades|imbalance) ")]
    parts = mine["request"].str.split(" ", n=1, expand=True)[0]
    return {"job_total": float(mine["cost"].sum()), "project_total": float(sp["cost"].sum()), "n_requests": int(len(mine)),
            "by_kind": {k: float(mine[parts == k]["cost"].sum()) for k in ("book", "trades", "imbalance")}}


def data_inventory() -> dict:
    n_book = len(list(BOOK_DIR.glob("*/*_1s.parquet")))
    n_trades = len(list(TRADES_DIR.glob("*/*_1m.parquet")))
    n_imb = len(list(IMB_DIR.glob("*/*.parquet"))) if IMB_DIR.exists() else 0
    size = sum(f.stat().st_size for d in (BOOK_DIR, TRADES_DIR, IMB_DIR) if d.exists() for f in d.rglob("*.parquet"))
    return {"n_book_files": n_book, "n_trade_files": n_trades, "n_imbalance_files": n_imb, "bytes": size}


def ledger_flags() -> dict:
    out = {"crossed": 0, "degraded": 0, "missing_symbols": 0, "errors_other": 0}
    if COVERAGE_CSV.exists():
        cov = pd.read_csv(COVERAGE_CSV, dtype=str).fillna("")
        st = cov["status"]
        out["crossed"] = int(st.str.startswith("ERROR: crossed").sum())
        out["degraded"] = int(st.str.contains("dataset_condition degraded").sum())
        out["missing_symbols"] = int(st.str.contains("missing symbols").sum())       # a crossed file can lack a symbol too
        other = st.str.startswith(("ERROR", "BUDGET_STOP")) & ~st.str.startswith(("ERROR: crossed", "ERROR: missing symbols")) \
            & ~st.str.contains("dataset_condition degraded")
        out["errors_other"] = int(other.sum())
    return out


REFS = [   # (n, citation, url, what it supports) - full entries + HTTP checks are in docs/data/liquidity_sources.md
    (1, "Databento, 'XNYS.PILLAR (NYSE Integrated)' dataset page; schema docs for mbp-10, trades, imbalance",
     "https://databento.com/datasets/XNYS.PILLAR", "what the mbp-10 / trades / imbalance records contain; 15 exchanges + 30 ATSs; liquidity_sources.md §3-§4"),
    (2, "SEC, Regulation NMS final rule, Release No. 34-51808 (2005), Rule 611 (Order Protection Rule)",
     "https://www.sec.gov/files/rules/final/34-51808.pdf", "why the NBBO spans venues and a single-venue book is not 'the market'; liquidity_sources.md §6"),
    (3, "SEC, company_tickers_exchange.json (listing exchange of MGM, BYD = NYSE; WYNN, RRR = Nasdaq)",
     "https://www.sec.gov/files/company_tickers_exchange.json", "which venue runs each name's opening / closing auction; liquidity_sources.md §0"),
    (4, "Cboe Global Markets, 'US Equities Market Volume Summary' (2026-10-02 session: TRFs = 50.62% of consolidated volume)",
     "https://www.cboe.com/us/equities/market_share/", "market-wide off-exchange share, a point-in-time snapshot; liquidity_sources.md §5"),
    (5, "SEC Chair G. Gensler, remarks at the SIFMA Annual Meeting (2024-10-21): about 45 percent of 2023 share volume executed in dark markets",
     "https://www.sec.gov/newsroom/speeches-statements/gensler-sifma-102124", "market-wide off-exchange share; liquidity_sources.md §5"),
    (6, "FINRA, OTC Transparency weekly summary (Query API, group otcMarket, dataset weeklySummary); project use: src/step3b_finra_otc_volume.py",
     "https://api.finra.org/data/group/otcMarket/name/weeklySummary", "name-level off-exchange (ATS + non-ATS) weekly volume 2021-12 onwards; liquidity_sources.md §5.1"),
    (7, "NYSE Data Insights, 'NYSE Closing Auction: price discovery opportunities reach new highs' (2024-08-29): closing auction = 10.52% of NYSE-listed volume (Q2 2024)",
     "https://www.nyse.com/data-insights/nyse-closing-auction-price-discovery-opportunities-reach-new-highs", "closing-auction share of daily volume, NYSE-listed names; liquidity_sources.md §7"),
    (8, "Nasdaq, 'Nasdaq Closing Cross Frequently Asked Questions': 'Almost 10% of Nasdaq's average daily volume occurs in the closing auction'",
     "https://www.nasdaqtrader.com/content/ETFs/closing_cross_faqs.pdf", "closing-auction share of daily volume, Nasdaq-listed names; MOC cut-offs; liquidity_sources.md §7"),
    (9, "Tethys Technology, 'Auction Volume Report: Americas' (Dec 2024), Table 1: six-month median closing-auction share NYSE 12.48%, Nasdaq 10.08%",
     "https://www.tethystech.com/wp-content/uploads/2024/12/Auction-Volume-Report-Americas.pdf", "independent (industry) closing-auction share; liquidity_sources.md §7"),
    (10, "Nasdaq TotalView-ITCH 5.0 specification, section 1.6 Net Order Imbalance Indicator (NOII): Paired Shares, Imbalance Shares",
     "https://www.nasdaqtrader.com/content/technicalsupport/specifications/dataproducts/NQTVITCHspecification.pdf", "meaning of paired_qty used for the opening / closing cross size; liquidity_sources.md §4"),
    (11, "Toth, Lemperiere, Deremble, de Lataillade, Kockelkoren & Bouchaud (2011), 'Anomalous price impact and the critical nature of liquidity in financial markets', Phys. Rev. X 1, 021006",
     "https://arxiv.org/abs/1105.1694", "square-root impact; displayed depth understates what a patient metaorder can trade; liquidity_sources.md §8"),
    (12, "Almgren, Thum, Hauptmann & Li (2005), 'Direct Estimation of Equity Market Impact', Risk 18(7), 58-62",
     "https://www.cis.upenn.edu/~mkearns/finread/costestim.pdf", "temporary impact ~ (Q/ADV)^(3/5), not square-root; liquidity_sources.md §8"),
    (13, "Frazzini, Israel & Moskowitz (2018), 'Trading Costs', AQR / SSRN 3229719",
     "https://www.aqr.com/Insights/Research/Working-Paper/Trading-Costs", "realised institutional costs far below earlier estimates; liquidity_sources.md §8"),
    (14, "Bouchaud, Bonart, Donier & Gould (2018), 'Trades, Quotes and Prices', Cambridge University Press",
     "https://doi.org/10.1017/9781316659335", "order-book dynamics, V-shaped liquidity profile, square-root law; liquidity_sources.md §8"),
    (15, "Kyle (1985), 'Continuous Auctions and Insider Trading', Econometrica 53(6), 1315-1335",
     "https://doi.org/10.2307/1913210", "price impact increases with order flow relative to liquidity; liquidity_sources.md §8"),
    (16, "Hasbrouck (2007), 'Empirical Market Microstructure', Oxford University Press",
     "https://global.oup.com/academic/product/empirical-market-microstructure-9780195301649", "quoted vs effective spread definitions; liquidity_sources.md §8"),
    (17, "Databento, 'NYSE National Trades and BBO' dataset page (XCIS.TRADESBBO; trades + top of book only, from 2023-03-28)",
     "https://databento.com/datasets/XCIS.TRADESBBO", "why NYSE National has trades and a top-of-book but no depth; liquidity_sources.md §3"),
]


def write_report(t: dict, plan: pd.DataFrame, plots: list, run_info: dict) -> Path:
    """Compose results/liquidity_study.md from the tables."""
    daily, groups = t["daily"], t["groups"]
    qs, dp, dvn, wk = t["quoted_spread"], t["depth"], t["depth_venue"], t["walk"]
    vs, au, cmc = t["venue_shares"], t["auctions"], t["cost_model"]
    dep, strat = t["deployable"], t["deployable_strategy"]
    A = "all_dev"
    spend, inv, flags = spend_summary(), data_inventory(), ledger_flags()
    n_dev = int((plan["period"] == "dev").sum())
    n_post = int((plan["period"] == "post_dev").sum())
    cm = project_cost_model()
    L: list = []
    w = L.append

    # ------------------------------------------------------------------ header
    dev_types = {k: int(plan[(plan["period"] == "dev") & plan["day_types"].str.contains(k)].shape[0]) for k in ("entry", "exit", "random_dev")}
    n_snap = int(plan["day_types"].str.contains("current_snapshot").sum())
    n_2025 = int(((plan["year"] == 2025)).sum())
    venues_seen = sorted({v for s in t["coverage"]["book_venues_am"] for v in s.split()}, key=VENUE_ORDER.index)
    w("# Liquidity study: how much can this strategy deploy?\n")
    w(f"_Generated {run_info['stamp']} by `python -m src.step3b_liquidity_analysis` from the Databento multi-venue sample "
      f"(pull script `src/step3a_liquidity_pull.py`). Tables: `results/tables/liquidity_*.csv`; charts: `results/plots/liquidity_*.png`. "
      f"Citations in square brackets are listed at the end and verified in `docs/data/liquidity_sources.md`._\n")
    w("**Question (owner, 02:10):** \"emphasize the amount of liquidity [we] can deploy for this strat\" and \"if it's only Nasdaq's book make sure "
      "to include NYSE stuff as well\". The bottom line below is computed from the tables; section 1 has the evidence.\n")
    for line in bottom_line(t, plan):
        w(line)
    w("")
    for line in capital_section(t):            # section 0: the per-name DEPLOYABLE CAPITAL table
        w(line)

    # ------------------------------------------------------------------ 1. headline numbers
    w("## 1. The numbers the thesis will quote\n")
    w(f"**Sample.** {n_dev} development days (2018-05 .. 2024-12: {dev_types['entry']} entry-type, {dev_types['exit']} exit-type and "
      f"{dev_types['random_dev']} random control days; a date can carry two types) plus {n_snap} random days in 2026-06..2026-09 and "
      f"{n_2025} January-2025 days that are used for liquidity description only (decisions D20 / D40: no strategy is evaluated on 2025+, and no number from these days feeds the development backtest's cost model). Venues with a book feed in the "
      f"sample: {len(venues_seen)} ({', '.join(VENUE_LABEL[v] for v in venues_seen)}). Names: MGM and BYD are NYSE-listed, WYNN and RRR "
      f"Nasdaq-listed [3]. Databento spend of the whole pull: **${spend.get('job_total', float('nan')):.2f}** "
      f"(book ${spend.get('by_kind', {}).get('book', 0):.2f}, trades ${spend.get('by_kind', {}).get('trades', 0):.2f}, imbalance "
      f"${spend.get('by_kind', {}).get('imbalance', 0):.2f}; cap for this job $40; project total ${spend.get('project_total', float('nan')):.2f} of $125).\n")

    # 1.1 spreads
    w("### 1.1 Spreads (half-spread in basis points of mid; median of the sampled development days)\n")
    hs_model = {s: (cm.half_spread_bps.get(s, cm.default_half_spread_bps) if cm else float("nan")) for s in SYMBOLS}
    rows = []
    for s in SYMBOLS:
        rows.append([s, LISTING_VENUE[s].replace("XNYS", "NYSE").replace("XNAS", "Nasdaq"),
                     f_num(_one(qs, "qhs_open_bps_median", group_type=A, symbol=s)),
                     f_num(_one(qs, "qhs_open_rl_bps_median", group_type=A, symbol=s)),
                     f_num(_one(qs, "qhs_fh_bps_median", group_type=A, symbol=s)),
                     f_num(_one(qs, "qhs_close_bps_median", group_type=A, symbol=s), 2),
                     f_num(_one(qs, "eff_eff_bps_sizew_median", group_type=A, symbol=s), 2),
                     f_num(hs_model[s], 2)])
    w(md_table(["name", "listed", "quoted, 09:30-09:31", "same, round-lot NBBO", "quoted, first hour avg", "quoted, 15:59-16:00",
                "effective, last 30 s", "cost model assumes"], rows))
    w("\nQuoted = NBBO rebuilt across venues (best bid = highest venue bid, best ask = lowest venue ask [2]); effective = size-weighted distance of "
      "prints in 15:59:30-16:00:00 from the NBBO mid just before the print, signed by trade direction [16]. 'Round-lot NBBO' ignores price levels "
      "holding fewer than 100 shares. Locked / crossed moments are left out; their frequency is in section 6.\n")

    # 1.2 depth
    w("### 1.2 Displayed depth, all venues together (top-10 levels per venue; $ both sides; median day)\n")
    rows = []
    for s in SYMBOLS:
        rows.append([s] + [f_usd(_one(dp, "both_usd_median", group_type=A, symbol=s, when=wh, band_bps=b))
                           for wh in ("09:30-09:31", "15:59-16:00") for b in (10, 25, 50)])
    w(md_table(["name", "09:30 within 10 bps", "within 25 bps", "within 50 bps", "15:59 within 10 bps", "within 25 bps", "within 50 bps"], rows))
    w("\nAt 15:59 the 25 / 50 bps bands are lower bounds for the liquid names (their 10th price level is still inside the band; share of such snapshots "
      "in `liquidity_depth.csv`, column `share_snapshots_censored_by_top10`).\n")
    if len(dvn):
        w("**Where the depth sits** (share of the $ within 25 bps of mid, both sides, mean over the sampled development days; one row per name and time; "
          "all venues in `liquidity_depth_by_venue.csv`):\n")
        rows = []
        for s_ in SYMBOLS:
            for wh in ("09:30-09:31", "15:59-16:00"):
                x = dvn[(dvn["group_type"] == A) & (dvn["symbol"] == s_) & (dvn["when"] == wh) & (dvn["band_bps"] == 25)]
                if x.empty:
                    continue
                g = x.groupby("venue_group")["share_of_depth"].sum()
                rows.append([s_, wh] + [f_pct(float(g.get(grp, 0.0)), 0) for grp in GROUP_ORDER])
        w(md_table(["name", "when"] + GROUP_ORDER, rows))
        lst = []
        for s_ in SYMBOLS:
            x = dvn[(dvn["group_type"] == A) & (dvn["symbol"] == s_) & (dvn["when"] == "15:59-16:00") & (dvn["band_bps"] == 25) & (dvn["venue"] == LISTING_VENUE[s_])]
            lst.append(f"{s_} {f_pct(float(x['share_of_depth'].sum()), 0)} on {VENUE_LABEL[LISTING_VENUE[s_]]}")
        w("\nShare of the 15:59 depth held by each name's own listing venue: " + "; ".join(lst) + ". Whatever the exact split, a Nasdaq-only or NYSE-only book "
          "leaves out a large part of the displayed liquidity of two of the four names [2].\n")

    # 1.3 walk the book
    w("### 1.3 Cost of a marketable order that walks the displayed book (bps vs mid; average of buy and sell, all venues)\n")
    w("Cells show the median cost over 1-second snapshots, and in brackets the share of snapshots in which the displayed top-10 books could NOT fill "
      "the order. `n/a` = fewer than 30 filled snapshots.\n")
    for wh, label in (("09:30-09:31", "Fill minute 09:30-09:31"), ("15:59-16:00", "Last minute before the close 15:59-16:00")):
        rows = [[s] + [walk_text(wk, A, s, wh, "all venues", size) for size in SIZES] for s in SYMBOLS]
        w(f"**{label}**\n")
        w(md_table(["name"] + [_usd_fmt(x) for x in SIZES], rows))
        w("")
    w("**One book versus all venues** (order $500k, same snapshots; cost bps, share not fillable in brackets):\n")
    rows = [[s, wh] + [walk_text(wk, A, s, wh, book, 500_000) for book in ("all venues", "Nasdaq only", "NYSE only")]
            for s in SYMBOLS for wh in ("09:30-09:31", "15:59-16:00")]
    w(md_table(["name", "when", "all venues", "Nasdaq book only", "NYSE book only"], rows))
    w("")

    # 1.4 venue shares
    w("### 1.4 Who trades the names: venue shares of consolidated volume\n")
    d = daily[(daily["period"] == "dev") & daily["share_lit"].notna()]
    d_new = d[d["date"] >= "2023-03-28"]
    rows = []
    for label, dd in (("2023-03-28 .. 2024-12 (all 15 venue feeds exist)", d_new),
                      ("2018-05 .. 2023-03-27 (IEX, MEMX, Pearl, NYSE Chicago, NYSE National missing)", d[d["date"] < "2023-03-28"])):
        for s in SYMBOLS:
            x = dd[dd["symbol"] == s]
            if x.empty:
                continue
            grp = lambda g: x[[f"share_{v}" for v in VENUE_ORDER if VENUE_GROUP[v] == g]].fillna(0).sum(axis=1).median()
            rows.append([label if s == SYMBOLS[0] else "", s, int(len(x))] + [f_pct(grp(g), 1) for g in GROUP_ORDER] +
                        [f_pct(x["share_lit"].median(), 1), f_pct(x["share_offex_residual"].median(), 1)])
    w(md_table(["period", "name", "days", "Nasdaq", "NYSE", "NYSE Arca", "Cboe (4)", "other lit", "all lit", "off-exchange + uncaptured"], rows))
    if len(d_new) and "share_XCIS" in d_new:
        xc = d_new.groupby("symbol")["share_XCIS"].median()
        w("\nNYSE National (added to the pull on 2026-10-03; trades and top of book only [17]) is part of 'other lit' above. Its share of consolidated volume "
          f"(median day since 2023-03-28, {len(d_new) // len(SYMBOLS)} days): " + ", ".join(f"{s_} {f_pct(xc.get(s_, float('nan')), 2)}" for s_ in SYMBOLS) +
          " - the amount by which the lit total was understated, and the off-exchange residual overstated, before the top-up.")
    fin = pd.read_csv(FINRA_SUMMARY_CSV) if FINRA_SUMMARY_CSV.exists() else pd.DataFrame()
    if len(fin):
        w("\nCross-check against FINRA's own weekly ATS + non-ATS numbers [6] (2022-2024 median of weeks, over the same yfinance consolidated volume). "
          "If the lit-venue pull were complete, the residual in the last column above would equal FINRA's off-exchange share; the gap is what the pull does not "
          "capture (sampling, the yfinance denominator, and any lit venue Databento has no feed for) - NYSE National is now included:\n")
        rows2 = []
        for s_ in SYMBOLS:
            x = d_new[d_new["symbol"] == s_]
            f = fin[fin["symbol"] == s_]
            if len(x) and len(f):
                resid, fin_v = float(x["share_offex_residual"].median()), float(f["off_exchange_share_2022_24_median"].iloc[0])
                rows2.append([s_, f_pct(fin_v, 1), f_pct(resid, 1), f"{(resid - fin_v) * 100:+.1f} pts", int(len(x))])
        w(md_table(["name", "FINRA off-exchange share (2022-24, median of weeks)", "this study's residual (days 2023-03-28 .. 2024-12, median)",
                    "gap", "days"], rows2))
        w("\nMarket-wide, about 45% of 2023 volume ran off-exchange [5] and 50.6% on the 2026-10-02 session [4]; these four names sit below that.\n")

    # 1.5 auctions
    w("### 1.5 Auctions (the strategy enters at the 09:30 open and exits at the 16:00 close)\n")
    rows = []
    for s in SYMBOLS:
        rows.append([s, LISTING_VENUE[s].replace("XNYS", "NYSE").replace("XNAS", "Nasdaq"),
                     f_num(_one(au, "close_cross_shares_median", group_type=A, symbol=s, ), 0),
                     f_usd(_one(au, "close_cross_usd_median", group_type=A, symbol=s)),
                     f_pct(_one(au, "close_cross_frac_of_day_median", group_type=A, symbol=s), 1),
                     f_num(_one(au, "open_cross_shares_median", group_type=A, symbol=s), 0),
                     f_usd(_one(au, "open_cross_usd_median", group_type=A, symbol=s)),
                     f_pct(_one(au, "open_cross_frac_of_day_median", group_type=A, symbol=s), 1)])
    w(md_table(["name", "listing venue", "closing cross, shares", "closing cross, $", "closing cross, % of day volume",
                "opening cross, shares", "opening cross, $", "opening cross, % of day volume"], rows))
    w("\nPublished context: the NYSE closing auction was 10.52% of NYSE-listed volume in Q2 2024 [7]; Nasdaq says almost 10% of its average daily volume "
      "trades in its closing auction [8]; an industry report puts the six-month median at 12.48% (NYSE) and 10.08% (Nasdaq) [9]. "
      "Our per-name numbers are measured (method in section 4).\n")
    ac = t.get("auction_checks", pd.DataFrame())
    if len(ac):
        w("**How the auction numbers were found and checked** (development days; `liquidity_auction_checks.csv` has every year):\n")
        rows = []
        for s_ in SYMBOLS:
            r = ac[(ac["symbol"] == s_) & (ac["year"].astype(str) == "all")]
            if len(r):
                r = r.iloc[0]
                rows.append([s_, r["listing_venue"].replace("XNYS", "NYSE").replace("XNAS", "Nasdaq"), int(r["n_days"]),
                             f_pct(r["close_found_by_prints"]), f_pct(r["close_found_by_late_bars"]), f_pct(r["close_not_found"]),
                             f_num(r["close_print_over_last_paired_median"], 2), f_pct(r["open_auction_finished_in_window"]),
                             f_num(r["open_paired_over_first_minute_volume_median"], 2)])
        w(md_table(["name", "listing venue", "days", "closing cross found as prints", "found in late bars", "not found",
                    "printed cross / last paired shares (median)", "opening auction finished by 09:31", "opening paired shares / first-minute volume (median)"], rows))
        def _ratio(sym):
            r_ = ac[(ac["symbol"] == sym) & (ac["year"].astype(str) == "all")]
            return float(r_["close_print_over_last_paired_median"].iloc[0]) if len(r_) else float("nan")
        w(f"\nReading it: on Nasdaq the printed closing cross is {f_num(_ratio('WYNN'), 2)}x (WYNN) and {f_num(_ratio('RRR'), 2)}x (RRR) the feed's last paired "
          f"shares, so for those two names the opening number (paired shares of the last message before the open) is a faithful size of the cross. On NYSE the "
          f"printed cross is {f_num(_ratio('MGM'), 2)}x (MGM) and {f_num(_ratio('BYD'), 2)}x (BYD) the last paired shares, i.e. the NYSE paired quantity does not capture all of "
          f"what trades in the cross, so for MGM and BYD the opening-cross number is a LOWER bound (the first-minute volume on the listing venue is the upper bound). "
          f"The NYSE sometimes opened a name more than a minute late in 2018-2020; days on which the feed was still being updated 10 s after 09:30:00 are left out of the "
          f"opening statistics.\n")

    # 1.6 deployable per name
    w("### 1.6 Deployable $ per name (median day; in brackets the 10th-percentile day)\n")
    rows = []
    for crit, desc, _ in CRITERIA:
        row = [desc]
        for s in SYMBOLS:
            row.append(f"{f_usd(_one(dep, 'capacity_usd_median', group_type=A, symbol=s, criterion=crit))} "
                       f"({f_usd(_one(dep, 'capacity_usd_p10', group_type=A, symbol=s, criterion=crit))})")
        rows.append(row)
    w(md_table(["execution rule"] + SYMBOLS, rows))
    w("\nRules: 'marketable' = largest order whose average fill price stays within the stated number of bps of mid when it walks the all-venue displayed book "
      "in the 09:30-09:31 (entry) or 15:59-16:00 (exit) minute, the smaller of the buy and sell figure; '10%' = at most 10% of the volume that is available "
      "to the order (first-hour consolidated volume, or the closing cross). These limits are our assumptions, not market rules.\n")

    # 1.7 strategy size
    w("### 1.7 What that means for the size of a strategy trade\n")
    w("A trade is two names per side (MGM + WYNN long basket, RRR + BYD hedge), each carrying half of the side's notional. The largest base notional per side "
      "(at weight 1) is therefore 2 x the smallest name capacity. Weight 2 (the z-score cap) doubles each name's amount and halves the base size that fits.\n")
    rows = []
    for key, desc, crit in PLANS:
        r = strat[(strat["group_type"] == A) & (strat["criterion"] == f"plan_{key}")]
        if len(r):
            r = r.iloc[0]
            rows.append([desc, f_usd(r["max_strategy_per_side_usd_median"]), f_usd(r["max_strategy_per_side_usd_p10"]),
                         f_usd(r["at_weight2_median"]), f"{r['binding_name']} ({f_pct(r['binding_share_of_days'])} of days)",
                         f_pct(r["share_days_base_1m_fits"]), int(r["n_days"])])
    for crit, desc, _ in CRITERIA:
        r = strat[(strat["group_type"] == A) & (strat["criterion"] == crit)]
        if len(r):
            r = r.iloc[0]
            rows.append([desc, f_usd(r["max_strategy_per_side_usd_median"]), f_usd(r["max_strategy_per_side_usd_p10"]),
                         f_usd(r["at_weight2_median"]), f"{r['binding_name']} ({f_pct(r['binding_share_of_days'])} of days)",
                         f_pct(r["share_days_base_1m_fits"]), int(r["n_days"])])
    w(md_table(["execution rule", "max base size per side, median day", "10th-pct day", "at weight 2 (median)", "binding name",
                "days a $1M base fits", "days"], rows))
    sens = []
    for key in ("plan_auction", "plan_patient"):
        r = strat[(strat["group_type"] == A) & (strat["criterion"] == key)]
        if len(r):
            m = float(r["max_strategy_per_side_usd_median"].iloc[0])
            sens.append(f"{key.replace('plan_', '')}: 5% -> {f_usd(m / 2)}, 10% -> {f_usd(m)}, 20% -> {f_usd(m * 2)}")
    if sens:
        w("\nParticipation-rate sensitivity (the volume-based capacities are proportional to the rate; median day): " + "; ".join(sens) + ".")
    w("")

    # 1.8 cost model check
    w("### 1.8 Does the project cost model match the book?\n")
    rows = []
    for s in SYMBOLS:
        for wh in ("09:30-09:31", "15:59-16:00"):
            row = [s, wh]
            for b in SIZE_BUCKETS:
                x = cmc[(cmc["group_type"] == A) & (cmc["symbol"] == s) & (cmc["when"] == wh) & (cmc["order_size"] == b)]
                if len(x) and not _nan(x["measured_bps_median"].iloc[0]):
                    x = x.iloc[0]
                    row.append(f"{f_num(x['measured_bps_median'])} vs {f_num(x['model_ex_fee_bps_median'])} (k {f_num(x['implied_k_median'], 2)}, n {int(x['n_obs'])})")
                else:
                    row.append("n/a")
            rows.append(row)
    w(md_table(["name", "when"] + [f"{b}: measured vs model (bps)" for b in SIZE_BUCKETS], rows))
    w(f"\nModel = half-spread + 0.7 x sigma60 x sqrt(Q / ADV60$) with the half-spreads in `data/half_spread.csv` (MGM, WYNN) and "
      f"{cm.default_half_spread_bps:g} bps for RRR and BYD, fee ({cm.fee_bps:g} bp) excluded because the displayed book contains no fee. 'k' = the impact constant that "
      f"would reproduce the measured cost above the quoted half-spread ({cm.impact_k:g} in the model). n = day-size observations where both sides were fillable.\n")

    # 1.9 current snapshot
    snap = "current_snapshot"
    if (qs["group"] == snap).any():
        w("### 1.9 The 2026 snapshot (liquidity only; a different price / volume regime from 2018-2024)\n")
        rows = []
        for s_ in SYMBOLS:
            rows.append([s_, int(_one(qs, "n_days", group=snap, symbol=s_)),
                         f_num(_one(qs, "qhs_open_bps_median", group=snap, symbol=s_)),
                         f_num(_one(qs, "qhs_close_bps_median", group=snap, symbol=s_), 2),
                         f_usd(_one(dp, "both_usd_median", group=snap, symbol=s_, when="15:59-16:00", band_bps=25)),
                         f_usd(_one(au, "close_cross_usd_median", group=snap, symbol=s_)),
                         f_usd(_one(dep, "capacity_usd_median", group=snap, symbol=s_, criterion="plan_auction")),
                         f_usd(_one(dep, "capacity_usd_median", group=snap, symbol=s_, criterion="exit_mkt_25bps"))])
        w(md_table(["name", "days", "quoted 09:30 (bps)", "quoted 15:59 (bps)", "depth within 25 bps at 15:59", "closing cross, $",
                    "auction-to-auction plan, $ per name", "exit marketable <= 25 bps, $ per name"], rows))
        for key, lab in (("plan_auction", "Auction-to-auction"), ("plan_patient", "Worked over the day's ends")):
            r = strat[(strat["group"] == snap) & (strat["criterion"] == key)]
            if len(r):
                r = r.iloc[0]
                w(f"\n{lab}, 2026 snapshot: largest base notional per side {f_usd(r['max_strategy_per_side_usd_median'])} on the median day "
                  f"({f_usd(r['max_strategy_per_side_usd_p10'])} on a 10th-percentile day), binding name {r['binding_name']} ({f_pct(r['binding_share_of_days'])} of days).")
        w("")

    # 1.10 ready-made inputs for the participation-capped VWAP variant
    w("### 1.10 Ready-made inputs for the participation-capped VWAP fill (notes/ANALYSIS_PLAN.md, 'EXECUTION REALISM VARIANT')\n")
    rows = []
    for s_ in SYMBOLS:
        rows.append([s_, f_pct(_one(vs, "share_XNAS_median", group_type=A, symbol=s_), 1),
                     f_pct(_one(au, "fh_frac_of_day_median", group_type=A, symbol=s_), 1),
                     f_pct(_one(au, "lh_frac_of_day_median", group_type=A, symbol=s_), 1),
                     f_pct(_one(au, "open_cross_frac_of_day_median", group_type=A, symbol=s_), 1),
                     f_pct(_one(au, "close_cross_frac_of_day_median", group_type=A, symbol=s_), 1),
                     f_usd(_one(au, "yf_dollar_volume_median", group_type=A, symbol=s_))])
    w(md_table(["name", "Nasdaq share of consolidated volume (scale XNAS bars by 1 / this)", "first hour (09:30-10:30) share of the day",
                "last hour (15:00-16:00, incl. closing cross) share of the day", "opening cross share of the day", "closing cross share of the day",
                "median consolidated $ volume per day"], rows))
    w("\nFirst / last hour shares of the day are estimated: lit venues' pattern of CONTINUOUS volume (both crosses taken out, because they are entirely lit) applied to "
      "consolidated volume minus the crosses, plus the hour's own cross. Medians over the sampled development days; per-year values are in "
      "`liquidity_venue_shares.csv` and `liquidity_auctions.csv`.\n")

    # 1.11 multi-venue half-spreads for the Step 3 cost-model variant (development days only)
    hsm = t["half_spread_mv"]
    w("### 1.11 Multi-venue half-spreads for Step 3's cost-model variant (development days only, D40)\n")
    old_hs = load_half_spreads() if load_half_spreads else {}
    rows = []
    for s in SYMBOLS:
        r = hsm[hsm["symbol"] == s]
        if r.empty:
            continue
        r = r.iloc[0]
        rows.append([s, f_num(old_hs.get(s, cm.default_half_spread_bps if cm else float("nan")), 2) + ("" if s in old_hs else " (default)"),
                     f_num(r["quoted_open_bps"], 2), f_num(r["quoted_close_bps"], 2), f_num(r["half_spread_bps"], 2),
                     f_num(r["effective_close_bps"], 2), int(r["n_days"]), f"{r['first_day']} .. {r['last_day']}"])
    w(md_table(["name", "half-spread the cost model uses now (bps)", "quoted 09:30-09:31", "quoted 15:59", "variant value = average of the two",
                "effective, last 30 s", "days", "first .. last day used"], rows))
    w("\nWritten to `data/liquidity/half_spread_multivenue.csv` (same layout as `data/half_spread.csv`, so Step 3 can load it as a variant). Only days on or "
      "before 2024-12-31 are used; the 2025-26 days are description only (decision D40) and the script asserts it. The two quoted values differ by an order of "
      "magnitude because the continuous market is thin in the first minute and tight at the close, while the cost model charges ONE half-spread per side. "
      "The average of the two is the neutral choice for a round trip (the backtest enters at the first 1-minute bar and exits at the closing price); using "
      "only the 15:59 value would flatter the entry and using only the 09:30 value would overcharge the exit.\n")

    # 1.12 how fast liquidity arrives after the open (from the profile table, development days)
    prof = t["profile"]
    if len(prof):
        w("### 1.12 How fast liquidity arrives after the 09:30 open (development days, median; half-spread in bps / displayed $ within 25 bps)\n")
        marks = ["09:30:30", "09:35:30", "09:45:30", "10:00:30", "10:29:30"]
        rows = []
        for s_ in SYMBOLS:
            row = [s_]
            for mk in marks:
                x = prof[(prof["symbol"] == s_) & (prof["window"] == "am") & (prof["clock_et"] == mk)]
                row.append(f"{f_num(x['qhs_bps_median'].iloc[0])} / {f_usd(x['depth25_usd_median'].iloc[0])}" if len(x) else "n/a")
            rows.append(row)
        w(md_table(["name"] + marks, rows))
        w("\nEach cell is the median, over days, of the book at that second of the morning (all venues pulled for the day, top-10 levels). A $0 depth means "
          "nothing was displayed within 25 bps of the NBBO mid at that moment, because the spread itself was wider than that.\n")

    # ------------------------------------------------------------------ 2. what was measured
    w("## 2. What was measured, in plain English\n")
    w(f"For every sampled day the pull saved, for MGM, WYNN, RRR and BYD, (a) the top-10 order book of every U.S. lit venue that has a Databento depth feed [1], "
      f"as the last state of each second, in two windows (09:30-10:30 and 15:30-16:05), plus every book event in 09:30-09:31 and 15:59-16:00; "
      f"(b) every venue's trades as 1-minute bars for the regular session plus the raw prints 15:59:30-16:02:00; (c) the Nasdaq / NYSE / Arca auction-imbalance "
      f"messages 09:25-09:31 and 15:50-16:01. On disk now: {inv['n_book_files']:,} book snapshot files, {inv['n_trade_files']:,} trade-bar files, "
      f"{inv['n_imbalance_files']:,} imbalance files ({inv['bytes'] / 1e9:.2f} GB). This script reads them one file at a time and reduces each to small arrays.\n")

    # ------------------------------------------------------------------ 3. spreads
    w("## 3. Quoted and effective spreads by year\n")
    rows = []
    years = sorted(plan["year"].unique())
    for s in SYMBOLS:
        for wh_col, lab in (("qhs_open_bps_median", "quoted 09:30-09:31"), ("qhs_close_bps_median", "quoted 15:59"), ("eff_eff_bps_sizew_median", "effective, last 30 s")):
            rows.append([s, lab] + [f_num(_one(qs, wh_col, group_type="year", group=str(y), symbol=s), 2) for y in years])
    w(md_table(["name", "measure (bps)"] + [str(y) for y in years], rows))
    w("\n2025 = the January-2025 liquidity days, 2026 = the random 2026 snapshot days (liquidity only). Each cell is the median over days of that "
      "year's daily value. The time profile through the open and into the close is in `liquidity_profile.png` / `liquidity_profile.csv`.\n")
    w("**By day type** (entry = day after the OPSNET release, exit = day after the NGCB release, random_dev = control days; development days only; "
      "current_snapshot = 2026 days):\n")
    rows = []
    for s_ in SYMBOLS:
        for dtp in ("entry", "exit", "random_dev", "current_snapshot"):
            g = "day_type"
            rows.append([s_, dtp, int(_one(qs, "n_days", group_type=g, group=dtp, symbol=s_)) if not _nan(_one(qs, "n_days", group_type=g, group=dtp, symbol=s_)) else 0,
                         f_num(_one(qs, "qhs_open_bps_median", group_type=g, group=dtp, symbol=s_)),
                         f_num(_one(qs, "qhs_close_bps_median", group_type=g, group=dtp, symbol=s_), 2),
                         f_num(_one(qs, "eff_eff_bps_sizew_median", group_type=g, group=dtp, symbol=s_), 2),
                         f_usd(_one(dp, "both_usd_median", group_type=g, group=dtp, symbol=s_, when="09:30-09:31", band_bps=25)),
                         f_usd(_one(dp, "both_usd_median", group_type=g, group=dtp, symbol=s_, when="15:59-16:00", band_bps=25))])
    w(md_table(["name", "day type", "days", "quoted 09:30 (bps)", "quoted 15:59 (bps)", "effective, last 30 s (bps)",
                "depth within 25 bps at 09:30", "depth within 25 bps at 15:59"], rows))
    w("")

    # ------------------------------------------------------------------ 4. method
    w("## 4. Method (so the numbers can be re-derived)\n")
    w("- **Grid.** The book 'at second G' is the last snapshot whose 1-second bucket is <= G (the book at the end of second G). A quiet second keeps the "
      "previous book; the feed publishes every change, so this is exact once a venue's first record of the window has arrived. Fill minute = the 59 grid "
      "seconds 09:30:00-09:30:58; last minute = 15:59:00-15:59:58; first hour = all 3,600 seconds of 09:30-10:30.\n"
      "- **NBBO.** At each second: best bid = max over venues of the level-0 bid, best ask = min of the level-0 asks [2]. A venue whose own best bid >= its own "
      "best ask is dropped for that second. If the resulting bid >= ask the second is flagged locked (=) or crossed (>) and excluded from every statistic; a "
      "second with a side missing is excluded too. Files the pull's ledger flags as crossed >5% of the window (stale orders) or Databento-'degraded' days are "
      "left out of the consolidated book.\n"
      "- **Depth.** For each band (5 / 10 / 25 / 50 bps of the NBBO mid) the $ (price x shares) of all levels of all venues priced within the band, per side.\n"
      "- **From seconds to tables.** Per day, the quoted spread and depth are averages over that minute's usable seconds; the tables then show the median "
      "(and mean, 10th and 90th percentile) across the days of a group. Walk-the-book costs pool every usable second of every day in the group. Groups: "
      "`all_dev` (2018-05..2024-12), each `day_type`, each `year`, and the liquidity-only 2025-26 days; a date with two day types counts in both.\n"
      "- **Walk the book.** A marketable order of $Q takes the best-priced displayed levels across all venues (Reg NMS order protection makes the routing "
      "assumption reasonable [2]) until $Q is filled; cost = |VWAP / mid - 1| in bps. 'Nasdaq only' / 'NYSE only' use one venue's levels but the same all-venue "
      "mid; a day on which that venue's file has no record of the name at all (NYSE for the Nasdaq-listed WYNN / RRR before about 2019-11) is left out of that "
      "comparison. If the displayed levels cannot fill $Q the snapshot counts as 'not fillable' (the table shows that share).\n"
      "- **Capacity at x bps.** The largest $Q such that the average fill price is within x bps of mid (solved exactly along the cumulative book).\n"
      "- **Effective spread.** Each print in 15:59:30-16:00:00 (the tick slice that was saved) vs the all-venue mid just before it, from the key-minute event files. "
      "Direction = Databento 'side' (B = buyer-initiated); where it is 'N' the tick test is used. A print exactly at the mid counts as 0. "
      "The side field agrees with the tick test on "
      f"{f_pct(daily['eff_side_agree'].mean(), 1) if 'eff_side_agree' in daily else 'n/a'} of directional prints.\n"
      "- **Venue shares.** Each venue's regular-session volume (09:30 through the 16:00 minute, which holds the closing cross) from the 1-minute bars divided by the "
      "consolidated daily volume in `data/ohlcv_daily.csv` (yfinance; third-party). 'Off-exchange + uncaptured' = 1 - all lit venues pulled. Days with any missing "
      "venue file are left out of these shares.\n"
      "- **Closing auction.** Databento's per-print `flags` in the saved slice (0 / 128 / 130) do not mark auction prints, so the cross is identified by timing and "
      "size: the biggest cluster of prints sharing one timestamp at or after 16:00:00 on the name's listing venue (Nasdaq: one cross print; NYSE: "
      "many prints with the same timestamp and price). The NYSE feed stamped these prints late in the early years (median about a minute after 16:00 in 2018-2019, "
      "sometimes beyond the saved tick slice), so when the cluster is missing or is only a small part of what the listing venue printed after 16:00, the listing "
      "venue's one-minute bars after 16:00 (stored to 16:05) are used instead; if neither exists the day has no closing-cross number "
      "(`close_cross_source` in `liquidity_daily_detail.csv` says which was used). **Opening auction.** The paired shares in the last auction-imbalance message before 09:30:00 on the listing "
      "venue [10]; this equals the cross size when nothing changes in the final instant, and is checked against the first-minute volume in `liquidity_auctions.csv`.\n"
      "- **First- and last-hour consolidated volume.** The opening and closing crosses are entirely lit while roughly a third of the continuous volume trades "
      "off-exchange, so one lit-to-consolidated factor would overstate both hours. Take the crosses out first: first hour = (lit first-hour volume - opening cross) / "
      "continuous lit volume x (consolidated volume - both crosses) + opening cross; last hour = (lit 15:00-15:59 volume / continuous lit volume) x (consolidated "
      "volume - both crosses) + closing cross. This assumes lit and off-exchange continuous volume follow the same intraday pattern. On days without an "
      "opening-cross number the opening cross counts as 0 (`open_cross_known` = False in `liquidity_daily_detail.csv`), so the first hour is a little too high there; "
      "for MGM and BYD the number is a lower bound (section 1.5), so part of that error remains on every day.\n"
      "- **Deployable $.** Section 1.6 rules x the sampled days; daily numbers are in `liquidity_daily_detail.csv`.\n")

    # ------------------------------------------------------------------ 5/6. figures
    w("## 5. Charts\n")
    for p in plots:
        name = Path(p).name
        w(f"![{name[:-4].replace('_', ' ')}](plots/{name})\n")      # the report sits in results/, the charts in results/plots/
        w(f"`results/plots/{name}`\n")

    # ------------------------------------------------------------------ 9. caveats
    w("## 6. Caveats (read before quoting any number)\n")
    for c in caveat_list(t, plan, flags, daily):
        w(f"- {c}")
    w("")

    # ------------------------------------------------------------------ files
    w("## 7. Files\n")
    w("`liquidity_quoted_spread.csv`, `liquidity_depth.csv`, `liquidity_depth_by_venue.csv`, `liquidity_walk_the_book.csv`, `liquidity_venue_shares.csv`, "
      "`liquidity_auctions.csv`, `liquidity_cost_model_check.csv`, `liquidity_deployable.csv`, `liquidity_deployable_strategy.csv`, `liquidity_deployable_capital.csv` "
      "(the per-name DEPLOYABLE CAPITAL table of section 0), `liquidity_deployable_limits.csv`, `liquidity_capacity_daily.csv`, `liquidity_profile.csv`, "
      "`liquidity_auction_checks.csv`, `liquidity_half_spread_multivenue.csv` (development days only; also `data/liquidity/half_spread_multivenue.csv`), "
      "`liquidity_data_coverage.csv` (which venues each day had), `liquidity_daily_detail.csv` (one row per day and name; every other table is built from it; its "
      "columns `qhs_1000_bps`, `qhs_1025_bps` and `qhs_1530_bps` are the mean quoted half-spread at the five minute marks 10:00-10:04, 10:25-10:29 and 15:30-15:34, "
      "which the cost model of the intraday study charges). "
      "Every group table has rows for `all_dev` (2018-2024), each `day_type`, each `year`, and the 2025-26 liquidity-only days.\n")

    # ------------------------------------------------------------------ references
    w(f"_Run statistics: {len(plan)} days processed in {run_info.get('seconds', float('nan')):.0f} s; peak memory of the analysis process "
      f"{run_info.get('peak_ws_mb', float('nan')):.0f} MB working set / {run_info.get('peak_commit_mb', float('nan')):.0f} MB commit "
      f"(per-process guard 4,096 MB)._\n")
    w("## 8. References\n")
    for n, cite, url, supports in REFS:
        w(f"[{n}] {cite}. <{url}>. Supports: {supports}.")
    w("\nAccess dates, HTTP status checks, fetch traps and terms of use for every link: `docs/data/liquidity_sources.md`.\n")

    path = Path(OUT["md"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L), encoding="utf-8")
    return path


def capital_section(t: dict) -> list:
    """Section 0 of the study: the per-name DEPLOYABLE CAPITAL table (development days first, the 2025-26 description-only days
    second, decision D40).  Every number is read from t['deployable_capital'] (= results/tables/liquidity_deployable_capital.csv)."""
    cap = t["deployable_capital"]
    L = ["## 0. Deployable capital per name (the liquidity input of the quant note)\n",
         "How many dollars ONE trade (an entry plus an exit, the smaller of the two on each sampled day) can put into each name under four execution "
         "plans, on the median sampled day (in brackets: the 10th-percentile day). 'Auctions' = at most 10% of the opening cross going in and 10% of the closing "
         "cross coming out; 'worked over the day's ends' = at most 10% of the consolidated first-hour / last-hour volume; 'marketable' = an order that walks the "
         "displayed multi-venue book and averages no more than 10 (or 25) bps from mid. A strategy trade has two names per side (MGM + WYNN against RRR + BYD), "
         "each carrying half the side's notional, so the largest base notional per side that fits is the smallest name's capacity divided by 0.5. "
         "These limits are our assumptions, not market rules; hidden and off-exchange liquidity is not counted (caveats in section 6).\n"]
    labels = {"auction": "auctions", "patient": "worked over the ends", "immediate_10bps": "marketable <= 10 bps", "immediate_25bps": "marketable <= 25 bps"}
    for label, gtype, gval in CAPITAL_STRATA:
        c = cap[cap["stratum"] == label]
        if c.empty:
            continue
        note = ("" if gtype == "all_dev" else " These days describe today's market; they never feed the development backtest (D40).")
        L.append(f"**{label}**{note}\n")
        headers = ["name (listing venue)", "median $ volume per day"] + [f"{labels[k]}, $ per name" for k, _ in CAPITAL_PLANS] + [
            "days a $500k leg fits (auctions / worked / 10 bps / 25 bps)"]
        rows = []
        for _, r in c.iterrows():
            is_strat = r["row"] == STRATEGY_ROW
            name = r["row"] if is_strat else f"{r['row']} ({'NYSE' if r['listing_venue'] == 'XNYS' else 'Nasdaq'})"
            vals = [f"**{f_usd(r[f'{k}_usd_median'])}** ({f_usd(r[f'{k}_usd_p10'])})" for k, _ in CAPITAL_PLANS]
            fits = " / ".join(f_pct(r[f"{k}_share_days_base_fits"]) for k, _ in CAPITAL_PLANS)
            if is_strat:
                vals = [f"{v}; binding {r[f'{k}_binding']}" for v, (k, _) in zip(vals, CAPITAL_PLANS)]
                fits = fits + " (a $1M base per side fits)"
            rows.append([name, "" if is_strat else f_usd(r["adv_usd_median"])] + vals + [fits])
        L.append(md_table(headers, rows))
        L.append("")
    return L


def caveat_list(t: dict, plan: pd.DataFrame, flags: dict, daily: pd.DataFrame) -> list:
    """Every caveat, with the measured size of the effect where the data allow."""
    d = daily[daily["period"] == "dev"]
    cens50 = d["cens_close_50"].mean() if "cens_close_50" in d else float("nan")
    cens25 = d["cens_close_25"].mean() if "cens_close_25" in d else float("nan")
    lock_open = d["qhs_open_frac_locked"].mean() if "qhs_open_frac_locked" in d else float("nan")
    cross_open = d["qhs_open_frac_crossed"].mean() if "qhs_open_frac_crossed" in d else float("nan")
    lock_close = d["qhs_close_frac_locked"].mean() if "qhs_close_frac_locked" in d else float("nan")
    cross_close = d["qhs_close_frac_crossed"].mean() if "qhs_close_frac_crossed" in d else float("nan")
    miss_open = d["qhs_open_frac_missing"].mean() if "qhs_open_frac_missing" in d else float("nan")
    ramp = []
    for sym in SYMBOLS:
        x = d[d["symbol"] == sym]
        if len(x) and "quoting_open_s0" in x:
            ramp.append(f"{sym} {x['quoting_open_s0'].mean():.1f} / {x['quoting_open_s30'].mean():.1f} / {x['quoting_open_s58'].mean():.1f}")
    ramp_txt = ("; average number of venues with a quote at 09:30:00 / 09:30:30 / 09:30:58 (of " +
                f"{d['n_venue_files_am'].mean():.1f} venue feeds present per day): " + ", ".join(ramp)) if ramp else ""
    return [
        "**Displayed liquidity only.** The books show visible orders. Hidden, reserve / iceberg and midpoint orders are not in them, and trades that print "
        "off-exchange (dark pools, wholesalers, internalisers) are invisible to a venue book, so true executable size is larger than the depth tables - but "
        "those fills are not guaranteed to be available to this strategy either.",
        f"**Top-10 truncation.** Each venue shows ten price levels. For liquid names at one-cent ticks ten levels span only ~10-30 bps, so depth within 50 bps, "
        f"and the cost of big orders, are lower bounds and 'not fillable' means 'not fillable from the displayed ten levels per venue', not 'the market could not "
        f"absorb it' (Toth et al. show depth understates what a patient order can trade [11]). Share of 15:59 snapshots in which at least one venue's tenth level is "
        f"still inside the band: {f_pct(cens25)} (25 bps), {f_pct(cens50)} (50 bps).",
        "**Odd lots.** The book includes odd-lot orders; the NBBO from raw level-0 prices (the specification) can be set by a 1-share order. The round-lot NBBO "
        "column shows the effect; walk-the-book costs use all displayed shares.",
        "**1-second snapshots.** Only the last book state of each second is stored (plus every event in the two key minutes). Intra-second quote flicker is not "
        f"seen. Venues are separate feeds, so the NBBO is locked or crossed for brief moments: {f_pct(lock_open, 2)} locked / {f_pct(cross_open, 2)} crossed of "
        f"fill-minute seconds and {f_pct(lock_close, 2)} / {f_pct(cross_close, 2)} at 15:59; those seconds are excluded.",
        f"**Start-of-window state is unknown.** A venue's book is known only after its first record in the window, so in the first seconds after 09:30 quiet "
        f"venues contribute nothing and depth is a lower bound ({f_pct(miss_open, 2)} of fill-minute seconds had no two-sided NBBO at all{ramp_txt}).",
        "**The 09:30 minute is not where an auction-based fill happens.** The backtest fills at the 1-minute bar open, effectively the opening print. The "
        "marketable-order numbers in the fill minute are the cost of NOT using the auction: they are a stress case for a market order at 09:30, and the right "
        "comparison for an auction fill is the opening-cross volume (section 1.5).",
        f"**Sample days.** {len(plan)} dated days, not every day: entry / exit days come from the release calendar (the days the strategy trades), "
        f"{int((plan['day_types'] == 'random_dev').sum())} random control days, plus {int((plan['period'] == 'post_dev').sum())} liquidity-only days in 2025-26. "
        "Liquidity on event days may differ from an average day. Group tables with few days are noisy; `n_days` is in every row.",
        "**Regime.** 2026 snapshot days sit in a different price / volume regime from 2018-2024; they are reported separately and never mixed into the development "
        "numbers (decisions D20 / D40: no strategy evaluation on 2025+; the 24 post-2024 days are a separate stratum).",
        "**Venue coverage.** Before 2023-03-28 Databento has no feeds for IEX, MEMX, MIAX Pearl, NYSE Chicago and NYSE National, so those days omit them (together "
        "a few percent of volume; the grey 'off-exchange + uncaptured' block is overstated by that much in 2018-2022). NYSE National (XCIS) has only trades + "
        "top-of-book (no depth) [17] and was added to the pull on 2026-10-03: its trades are in the venue shares, its top-of-book is in the NBBO. Three newer exchanges "
        "have no Databento dataset at all (LTSE, the Texas Stock Exchange, 24X; the Cboe page shows 0.00% / 0.19% / 0.05% of the 2026-10-02 session [4]), so on "
        "the 2026 snapshot days the lit total is still understated by up to about a quarter of one percent of consolidated volume.",
        f"**Data-quality flags in the pull ledger.** {flags['crossed']} book files crossed most of the window (stale orders; left out), {flags['degraded']} ledger rows "
        f"on Databento 'degraded' days (2023-11-21, 2023-12-01; those venue-days are left out), {flags['missing_symbols']} files lacking a symbol (e.g. NYSE had no "
        "WYNN / RRR quotes before ~2019-11; those venue-name pairs contribute nothing), "
        f"{flags['errors_other']} other failed requests (re-pulled on resume).",
        "**Consolidated volume is yfinance's.** A third-party redistribution of consolidated-tape volume, used only as the denominator of venue shares and the "
        "first-hour estimate; its methodology can differ from the SIP's. Off-exchange 'residual' is a residual, not a measurement; FINRA's own weekly numbers [6] "
        "are the cross-check.",
        "**First- and last-hour consolidated volume are estimates** (lit continuous pattern applied to consolidated volume net of the two crosses; no off-exchange intraday "
        f"data were pulled). The opening cross is unknown, and counted as 0, on {f_pct(1.0 - d['open_cross_known'].mean()) if 'open_cross_known' in d else 'n/a'} of the "
        "development name-days.",
        "**Auction sizes are identified by rule** (largest same-timestamp cluster after 16:00 on the listing venue; last imbalance message before 09:30), "
        "not read from an official cross-volume field. The closing figure is checked against the imbalance feed's last paired shares in `liquidity_auctions.csv`.",
        "**Participation (10%) and cost caps (10 / 25 bps) are choices.** 'Deployable' means 'fits under these limits in the observed flow'; it ignores the "
        "information content of the trades and the competition of other news-driven traders on the same days. Impact beyond the displayed book follows the "
        "square-root-type laws [11][12][14][15], not these snapshots; realised institutional costs have been found far below naive estimates [13].",
        "**Cost-model comparison.** The model is a per-side cost of a day-scale execution (square-root in Q / ADV); the book walk is the cost of taking displayed "
        "liquidity instantly. They answer different questions, so a gap is a sign to read, not an error to subtract. The measured figure needs both sides fillable.",
        "**Effective spread** uses only the 30-second slice before the close that the pull stored at tick level; it is not an all-day average. The project's "
        "`data/half_spread.csv` (D7) comes from 20 random days of Databento tbbo over the whole session.",
        "**Time zones / prices.** All times are New York time (daylight saving handled); prices are float32 dollars from Databento rounded to 4 decimals.",
    ]


def bottom_line(t: dict, plan: pd.DataFrame) -> list:
    """Five or six bullets, every number read from the tables (nothing typed in)."""
    A = "all_dev"
    dep, strat, wk, cmc = t["deployable"], t["deployable_strategy"], t["walk"], t["cost_model"]
    qs, dp, au = t["quoted_spread"], t["depth"], t["auctions"]
    L = []

    def strat_row(key):
        r = strat[(strat["group_type"] == A) & (strat["criterion"] == key)]
        return r.iloc[0] if len(r) else None

    for key, label in (("plan_auction", "Auction-to-auction (opening cross in, closing cross out; at most 10% of each cross)"),
                       ("plan_patient", "Worked over the day's ends (10% of first-hour volume in, 10% of last-hour volume out)")):
        pat = strat_row(key)
        if pat is None:
            continue
        names = " / ".join(f"{s} {f_usd(_one(dep, 'capacity_usd_median', group_type=A, symbol=s, criterion=key))}" for s in SYMBOLS)
        L.append(f"- **{label}:** the largest base notional per side that fits is **{f_usd(pat['max_strategy_per_side_usd_median'])}** on the median sampled day "
                 f"({f_usd(pat['max_strategy_per_side_usd_p10'])} on a 10th-percentile day; {f_usd(pat['at_weight2_median'])} when the weight is 2). "
                 f"Binding name **{pat['binding_name']}** ({f_pct(pat['binding_share_of_days'])} of the {int(pat['n_days'])} days with all four names measured); "
                 f"a $1M-per-side base fits on {f_pct(pat['share_days_base_1m_fits'])} of those days. Per name (median day, smaller of entry and exit): {names}.")
    spr = " / ".join(f"{s} {f_num(_one(qs, 'qhs_open_bps_median', group_type=A, symbol=s))}" for s in SYMBOLS)
    spr_c = " / ".join(f"{s} {f_num(_one(qs, 'qhs_close_bps_median', group_type=A, symbol=s), 1)}" for s in SYMBOLS)
    cap25 = " / ".join(f"{s} {f_usd(_one(dep, 'capacity_usd_median', group_type=A, symbol=s, criterion='entry_mkt_25bps'))}" for s in SYMBOLS)
    L.append(f"- **A market order in the 09:30-09:31 minute:** median quoted half-spread {spr} bps (at 15:59: {spr_c}), and the largest "
             f"order that fills at <= 25 bps average cost is {cap25} per name. The fill at the opening print (which the backtest assumes) is an auction "
             f"fill, not a market-order fill; the opening-cross volume (1.5) is the relevant capacity.")
    d25c = " / ".join(f"{s} {f_usd(_one(dp, 'both_usd_median', group_type=A, symbol=s, when='15:59-16:00', band_bps=25))}" for s in SYMBOLS)
    c500 = []
    for s in SYMBOLS:
        vals = [_one(wk, "cost_bps_median", group_type=A, symbol=s, when="15:59-16:00", book="all venues", side=sd, order_usd=500_000) for sd in ("buy", "sell")]
        c500.append(f"{s} {f_num(nanmean0(vals)) if np.isfinite(vals).any() else 'n/a'}")
    L.append(f"- **At 15:59:** displayed $ within 25 bps of mid (both sides, median day) {d25c}; a marketable $500k order costs "
             f"{' / '.join(c500)} bps on average.")
    cc = " / ".join(f"{s} {f_pct(_one(au, 'close_cross_frac_of_day_median', group_type=A, symbol=s), 0)} ({f_usd(_one(au, 'close_cross_usd_median', group_type=A, symbol=s))})" for s in SYMBOLS)
    L.append(f"- **The closing auction:** closing cross as a share of the day's consolidated volume (and in $): {cc}.")
    # one book vs all venues: how often can a $500k order NOT be filled at 15:59?
    parts = []
    for s in SYMBOLS:
        listing = "Nasdaq only" if LISTING_VENUE[s] == "XNYS" else "NYSE only"          # the OTHER venue's book = the wrong single book
        e_all = nanmean0([_one(wk, "exhausted_share", group_type=A, symbol=s, when="15:59-16:00", book="all venues", side=sd, order_usd=500_000) for sd in ("buy", "sell")])
        e_one = nanmean0([_one(wk, "exhausted_share", group_type=A, symbol=s, when="15:59-16:00", book=listing, side=sd, order_usd=500_000) for sd in ("buy", "sell")])
        parts.append(f"{s}: {f_pct(e_one)} with the {listing.replace(' only', '')} book alone vs {f_pct(e_all)} with all venues")
    L.append("- **One venue's book is not the market [2]** (share of 15:59 snapshots in which a $500k order cannot be filled from the displayed "
             "levels, using the book of the venue that does NOT list the name): " + "; ".join(parts) + ".")
    # cost model
    msgs = []
    for s in SYMBOLS:
        for wh, lab in (("15:59-16:00", "15:59"), ("09:30-09:31", "09:30")):
            x = cmc[(cmc["group_type"] == A) & (cmc["symbol"] == s) & (cmc["when"] == wh) & (cmc["order_size"] == "base ($500k-$1M)")]
            if len(x) and not _nan(x["measured_bps_median"].iloc[0]):
                msgs.append((s, lab, float(x["measured_bps_median"].iloc[0]), float(x["model_ex_fee_bps_median"].iloc[0])))
    if msgs:
        higher = [m for m in msgs if m[1] == "15:59" and m[3] > m[2]]
        lower_open = [m for m in msgs if m[1] == "09:30" and m[3] < m[2]]
        L.append(f"- **Cost model vs the book ($500k-$1M orders):** at 15:59 the model charges more than the displayed book for {len(higher)} of "
                 f"{sum(1 for m in msgs if m[1] == '15:59')} names (model is conservative for a close-time marketable order), while at 09:30 it charges less than the "
                 f"book for {len(lower_open)} of {sum(1 for m in msgs if m[1] == '09:30')} names: " +
                 "; ".join(f"{m[0]} {m[1]} model {m[3]:.1f} vs book {m[2]:.1f} bps" for m in msgs) + ".")
    return L


# =====================================================================================================================
# 14. MAIN
# =====================================================================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true", help="only run the hand-made-book checks and exit")
    ap.add_argument("--max-days", type=int, default=None,
                    help="smoke test: use only this many evenly spaced sampled days (pair with --out-dir so results/ is untouched)")
    ap.add_argument("--out-dir", default=None, help="write tables/, plots/ and liquidity_study.md under this folder instead of results/")
    ap.add_argument("--no-plots", action="store_true", help="skip the charts")
    args = ap.parse_args()

    selftest()
    if args.selftest:
        return
    if args.out_dir:
        base = Path(args.out_dir)
        OUT["tables"], OUT["plots"], OUT["md"] = base / "tables", base / "plots", base / "liquidity_study.md"
    t0 = time.time()
    plan = load_plan()
    if args.max_days and args.max_days < len(plan):
        keep = np.unique(np.linspace(0, len(plan) - 1, args.max_days).round().astype(int))
        plan = plan.iloc[keep].reset_index(drop=True)
    excl, degraded = load_exclusions()
    print(f"Liquidity analysis: {len(plan)} sampled days ({int((plan['period'] == 'dev').sum())} development, "
          f"{int((plan['period'] == 'post_dev').sum())} liquidity-only 2025-26); "
          f"{len(excl)} excluded venue files, {len(degraded)} degraded venue-days")
    data = collect(plan, excl, degraded)
    print("Building tables ...")
    tables = build_tables(data, plan)
    plots = [] if args.no_plots else make_plots(tables)
    pk = peak_memory_mb()
    info = {"stamp": time.strftime("%Y-%m-%d %H:%M"), "seconds": time.time() - t0, "peak_ws_mb": pk[0], "peak_commit_mb": pk[1]}
    path = write_report(tables, plan, plots, info)
    pk = peak_memory_mb()
    print(f"Wrote {path}")
    print(f"Done in {time.time() - t0:.0f} s.  PEAK MEMORY of this process: working set {pk[0]:.0f} MB, commit {pk[1]:.0f} MB "
          f"(guard: 4096 MB per process)")


if __name__ == "__main__":
    main()
