"""
step3e_fullday_liquidity.py  --  can we WORK an order through the whole 2025-26 trading day?

LIQUIDITY DESCRIPTION ONLY (decision D40): no signals, trades or P&L are computed for 2025+. A "worked order" below is a
hypothetical marketable order used to measure what the displayed book and the traded volume allow. Nothing here is a
strategy return, and nothing feeds the development backtest.

Reads  data/raw/databento/book_holdout/<date>_<XNAS|XNYS>_{am,midday,pm}.parquet   (book, 1-second states; step3c)
       data/raw/databento/book_holdout/<date>_<XNAS|XNYS>_{am,pm}_trades.parquet   (trades per second; step3c --window trades)
       (the midday files carry the trades of their own window in the columns tr_n / tr_sh / tr_usd)
Writes results/tables/liquidity_fullday_profile.csv   half-hour profile per name (spread, depth, traded volume)
       results/tables/liquidity_fullday_worked.csv    worked-order results per name, side, algorithm, window and size
       results/tables/liquidity_fullday_maxsize.csv   the key table: biggest size that completes by the close
       results/tables/liquidity_fullday_tiers.csv     D57 tiers: trailing-5-day volume, tier sizes, tier cost, $100k tier shares
       results/tables/liquidity_fullday_daily.csv     one row per name and day (volumes, capacities)
       data/liquidity_fullday_orders.parquet          every simulated order (big; not in results/)
       results/liquidity_fullday_check.md             plain-English findings and the verdict

How the minute-by-minute book is built (plain words)
  * The session is cut into minutes from 09:30 (390 minutes; 210 on the 3 early-close days). At the START of each minute
    we take the last known state of Nasdaq (XNAS) and NYSE (XNYS) (the last 1-second snapshot that ended before it).
  * Two-venue book: best bid = highest bid on either venue, best ask = lowest ask on either venue, mid = their average.
    Minutes where the two venues cross each other (bid >= ask) or one side is empty are not tradable: nothing fills.
  * The first minute (09:30-09:31) is left out everywhere: it holds the opening-cross print and a book that is still
    forming. Working orders start at 09:31. The closing cross (16:00) is not in the data; "by the close" means by 16:00 in
    the continuous market.
  * Volume = dollars traded on the two venues in that minute (Nasdaq + NYSE trade records, auctions excluded as above).

The worked orders
  * A SLICE is a marketable order: it eats the best prices first on both venues combined, but never goes further from
    that minute's mid than LIMIT_BPS (25 bps) - like a limit order priced 25 bps through the mid. Slices are filled against
    the book of that minute only; the book is whatever the data shows at the start of the next minute (refills included).
  * TWAP: the order is cut into equal slices, one per working minute. A slice the book cannot take is carried to the
    next minute. (Our own size as a share of two-venue volume is reported next to it.)
  * POV (participation): in every minute we take min(p x that minute's two-venue dollar volume, what the book shows
    inside the limit), with p = 2%, 5%, 10%. Done when the cumulative fills reach the order size.
  * Windows: "day" = 09:31 to the close; "lasthour" = the last hour before the close (15:00-16:00; 12:00-13:00 early close).
  * Costs (basis points, buys and sells): IMPACT = average price paid vs the mids of the minutes in which we traded
    (what crossing the spread and walking the book cost); SHORTFALL = average price vs the mid at the start (09:31, or
    15:00 for lasthour), which also contains the random price move while we work - on a buy+sell average the move cancels.
  * Completion: the order completes by the close if the cumulative fills reach its size before the window ends.
"""
import src  # noqa: F401  (installs the memory guard - project rule)

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from src.config import RESULTS, TABLES, DATA, TZ
from src.step3c_holdout_book_pull import SYMBOLS, PX_COLS, SZ_COLS, out_path, parquet_ok, session_table

# ---------------------------------------------------------------- settings
VENUES = ("XNAS", "XNYS")
LISTING = {"MGM": "NYSE", "WYNN": "Nasdaq", "RRR": "Nasdaq", "BYD": "NYSE"}
NS_MIN = 60 * 1_000_000_000                 # nanoseconds in a minute
LIMIT_BPS = 25.0                            # a slice never goes further than this from that minute's mid
PARTICIPATION = (0.02, 0.05, 0.10)          # share of the minute's two-venue volume
TWAP_SIZES = (100_000, 300_000)             # the two fixed sizes the owner asked for
SIZE_GRID = (10_000, 15_000, 20_000, 30_000, 40_000, 50_000, 60_000, 75_000, 100_000, 125_000, 150_000, 200_000, 250_000,
             300_000, 400_000, 500_000, 600_000, 750_000, 1_000_000, 1_500_000, 2_000_000, 3_000_000, 4_000_000, 5_000_000,
             7_500_000, 10_000_000)         # order sizes tried against the participation caps
TIERS = (0.02, 0.05, 0.10)                  # D57 tiers: share of the trailing 5-day average volume
TRAIL_DAYS = 5
FIRST_WORK_MIN = 1                          # 09:31 (minute 0 holds the opening cross)
BUCKET_MIN = 30                             # profile granularity
FILL_MARKS = 5                              # hs_bps_fill_mean = the spread over the first 5 minute marks of a half hour
LAST_HOUR_MIN = 60
DONE_TOL = 1e-9

ORDERS_PQ = DATA / "liquidity_fullday_orders.parquet"
PROFILE_CSV = TABLES / "liquidity_fullday_profile.csv"
WORKED_CSV = TABLES / "liquidity_fullday_worked.csv"
MAXSIZE_CSV = TABLES / "liquidity_fullday_maxsize.csv"
TIERS_CSV = TABLES / "liquidity_fullday_tiers.csv"
DAILY_CSV = TABLES / "liquidity_fullday_daily.csv"
REPORT_MD = RESULTS / "liquidity_fullday_check.md"


# ---------------------------------------------------------------- small helpers
def session_minutes(close_ny: str) -> int:
    """Minutes from 09:30 to the close: 390 for 16:00, 210 for 13:00."""
    return int((pd.Timestamp(f"2000-01-01 {close_ny}") - pd.Timestamp("2000-01-01 09:30")).total_seconds() // 60)


def ts_ns(series: pd.Series) -> np.ndarray:
    """tz-aware timestamps -> int64 nanoseconds since 1970 (UTC)."""
    return series.dt.tz_convert("UTC").dt.as_unit("ns").astype("int64").to_numpy()


def minute_volume(ts: np.ndarray, vals: np.ndarray, open_ns: int, n_min: int) -> np.ndarray:
    """Sum `vals` (trade dollars) into session minutes 0..n_min-1; ts = second-bucket start in ns."""
    m = (ts - open_ns) // NS_MIN
    ok = (m >= 0) & (m < n_min)
    return np.bincount(m[ok].astype(int), weights=vals[ok], minlength=n_min)


# ---------------------------------------------------------------- reading one day
def load_trades(date: str, venue: str):
    """{symbol: (ts_ns, usd, shares)} for the whole session of one venue (three trade sources), or None if a file is missing."""
    parts = []
    for w in ("am_trades", "midday", "pm_trades"):
        p = out_path(date, venue, w)
        if not parquet_ok(p):
            return None
        parts.append(pd.read_parquet(p, columns=["symbol", "ts_1s", "tr_usd", "tr_sh"]))
    df = pd.concat(parts, ignore_index=True)
    return {sym: (ts_ns(g["ts_1s"]), g["tr_usd"].to_numpy("float64"), g["tr_sh"].to_numpy("float64"))
            for sym, g in df.groupby("symbol")}


def load_books(date: str, venue: str):
    """{symbol: (ts_ns, bid_px, bid_sz, ask_px, ask_sz)} (levels shaped (n, 10)) over the whole session, or None."""
    parts = []
    for w in ("am", "midday", "pm"):
        p = out_path(date, venue, w)
        if not parquet_ok(p):
            return None
        parts.append(pd.read_parquet(p, columns=["symbol", "ts_1s"] + PX_COLS + SZ_COLS))
    df = pd.concat(parts, ignore_index=True)
    out = {}
    for sym, g in df.groupby("symbol"):
        g = g.sort_values("ts_1s", kind="stable")
        px = lambda side: g[[f"{side}_px_{i:02d}" for i in range(10)]].to_numpy("float64")
        sz = lambda side: g[[f"{side}_sz_{i:02d}" for i in range(10)]].to_numpy("float64")
        out[sym] = (ts_ns(g["ts_1s"]), px("bid"), sz("bid"), px("ask"), sz("ask"))
    return out


def state_at(book, t_ns: np.ndarray):
    """Book of ONE venue known at each time in t_ns = the last 1-second state that ended at or before that time.
    Returns (bid_px, bid_sz, ask_px, ask_sz), each (len(t_ns), 10); NaN price / zero size where nothing was seen yet."""
    n = len(t_ns)
    if book is None:
        return np.full((n, 10), np.nan), np.zeros((n, 10)), np.full((n, 10), np.nan), np.zeros((n, 10))
    ts, bp, bs, ap, az = book
    idx = np.searchsorted(ts, t_ns - 1_000_000_000, side="right") - 1          # bucket start <= t - 1 s
    seen = (idx >= 0)[:, None]
    j = np.clip(idx, 0, None)
    return (np.where(seen, bp[j], np.nan), np.where(seen, bs[j], 0.0), np.where(seen, ap[j], np.nan), np.where(seen, az[j], 0.0))


# ---------------------------------------------------------------- the two-venue book at every minute (vectorised)
def book_metrics(bpx, bsz, apx, asz) -> dict:
    """Arrays of shape (n_minutes, 20) (both venues side by side) -> per-minute dict:
    valid (two-sided and not crossed), mid, hs_bps (half-spread), d10 / d25 (dollars within 10 / 25 bps of mid,
    average of the bid side and the ask side)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        bok = (bsz > 0) & np.isfinite(bpx) & (bpx > 0)
        aok = (asz > 0) & np.isfinite(apx) & (apx > 0)
        best_bid = np.where(bok, bpx, -np.inf).max(axis=1)
        best_ask = np.where(aok, apx, np.inf).min(axis=1)
        valid = np.isfinite(best_bid) & np.isfinite(best_ask) & (best_ask > best_bid)
        mid = np.where(valid, (best_bid + best_ask) / 2.0, np.nan)
        out = {"valid": valid, "mid": mid, "hs_bps": np.where(valid, (best_ask - best_bid) / 2.0 / mid * 1e4, np.nan)}
        for b in (10, 25):
            bid_d = np.where(bok & (bpx >= mid[:, None] * (1 - b / 1e4)), bpx * bsz, 0.0).sum(axis=1)
            ask_d = np.where(aok & (apx <= mid[:, None] * (1 + b / 1e4)), apx * asz, 0.0).sum(axis=1)
            out[f"d{b}"] = np.where(valid, (bid_d + ask_d) / 2.0, np.nan)
    return out


class Side:
    """One side of the two-venue book at every minute, levels sorted best-first, with running totals.
    side "buy" lifts the asks (cheapest first); "sell" hits the bids (highest first)."""

    def __init__(self, px, sz, mid, valid, side: str, limit_bps: float = LIMIT_BPS):
        buy = side == "buy"
        ok = (sz > 0) & np.isfinite(px) & (px > 0) & valid[:, None]
        key = np.where(ok, px if buy else -px, np.inf)                 # smaller key = better price
        order = np.argsort(key, axis=1, kind="stable")
        self.px = np.take_along_axis(np.where(ok, px, 0.0), order, axis=1)
        self.sz = np.take_along_axis(np.where(ok, sz, 0.0), order, axis=1)
        usd = self.px * self.sz
        self.cum_usd = np.cumsum(usd, axis=1)
        self.cum_sh = np.cumsum(self.sz, axis=1)
        with np.errstate(invalid="ignore"):
            limit_key = mid * (1 + limit_bps / 1e4) if buy else -(mid * (1 - limit_bps / 1e4))
            within = np.take_along_axis(key, order, axis=1) <= limit_key[:, None]      # NaN mid -> False
        self.avail = (usd * within).sum(axis=1)                        # dollars displayed inside the limit price
        self.mid, self.buy = mid, buy

    def shares_for(self, rows: np.ndarray, f: np.ndarray) -> np.ndarray:
        """Shares traded when f[i] dollars are filled at minute rows[i] (f <= avail there): best prices first,
        the last level used only in part."""
        cu, cs = self.cum_usd[rows], self.cum_sh[rows]
        f = np.asarray(f, dtype="float64")
        j = np.minimum((cu < f[:, None]).sum(axis=1), cu.shape[1] - 1)    # levels used up completely before the last one
        r = np.arange(len(rows))
        prev_u = np.where(j > 0, cu[r, np.maximum(j - 1, 0)], 0.0)
        prev_s = np.where(j > 0, cs[r, np.maximum(j - 1, 0)], 0.0)
        px_j = self.px[rows, j]
        return np.where(f > 0, prev_s + (f - prev_u) / np.where(px_j > 0, px_j, 1.0), 0.0)


# ---------------------------------------------------------------- orders
def _cost_bps(buy: bool, paid_usd: float, shares: float, ref_price: float) -> float:
    """(average price vs a reference price) in bps, positive = worse for us. paid_usd = dollars spent (buy) or received (sell)."""
    if shares <= 0 or not np.isfinite(ref_price) or ref_price <= 0:
        return np.nan
    ratio = paid_usd / (shares * ref_price)
    return (ratio - 1.0) * 1e4 if buy else (1.0 - ratio) * 1e4


def pov_path(side: Side, vol: np.ndarray, rows: np.ndarray, p: float) -> dict:
    """What a participation order could fill at each working minute: min(p x volume, displayed inside the limit)."""
    f = np.minimum(p * vol[rows], side.avail[rows])
    sh = side.shares_for(rows, f)
    mid = side.mid[rows]
    return {"rows": rows, "f": f, "sh": sh, "mid": mid, "cum_f": np.cumsum(f),
            "cum_sh": np.cumsum(sh), "cum_ref": np.cumsum(np.where(sh > 0, sh * np.nan_to_num(mid), 0.0))}


def pov_order(side: Side, path: dict, size: float, arrival_mid: float) -> dict:
    """Run one order of `size` dollars along a participation path. Completed orders get costs and a time."""
    cum = path["cum_f"]
    if len(cum) == 0 or cum[-1] < size * (1 - DONE_TOL):
        return {"done_usd": float(cum[-1]) if len(cum) else 0.0, "completed": False, "ttc_min": np.nan,
                "impact_bps": np.nan, "shortfall_bps": np.nan}
    c = int(np.searchsorted(cum, size * (1 - DONE_TOL), side="left"))       # minute (index in path) in which it finishes
    prev_f = cum[c - 1] if c > 0 else 0.0
    prev_sh = path["cum_sh"][c - 1] if c > 0 else 0.0
    prev_ref = path["cum_ref"][c - 1] if c > 0 else 0.0
    f_last = size - prev_f
    sh_last = float(side.shares_for(path["rows"][c:c + 1], np.array([f_last]))[0])
    shares = prev_sh + sh_last
    ref = prev_ref + sh_last * path["mid"][c]
    return {"done_usd": float(size), "completed": True, "ttc_min": c + 1,
            "impact_bps": _cost_bps(side.buy, size, ref, 1.0) if ref > 0 else np.nan,
            "shortfall_bps": _cost_bps(side.buy, size, shares, arrival_mid)}


def twap_fills(side: Side, rows: np.ndarray, size: float) -> np.ndarray:
    """Dollars filled at each working minute by an equal-slice order; what the book could not take is carried forward."""
    avail = side.avail[rows].tolist()
    base = size / len(rows)
    f, carry, done = [], 0.0, 0.0
    for a in avail:
        target = max(0.0, min(base + carry, size - done))
        x = min(target, a)
        f.append(x)
        carry = target - x
        done += x
    return np.array(f)


def twap_order(side: Side, rows: np.ndarray, size: float, arrival_mid: float) -> dict:
    f = twap_fills(side, rows, size)
    done = float(f.sum())
    if done < size * (1 - DONE_TOL):
        return {"done_usd": done, "completed": False, "ttc_min": np.nan, "impact_bps": np.nan, "shortfall_bps": np.nan}
    sh = side.shares_for(rows, f)
    mid = np.nan_to_num(side.mid[rows])
    last = int(np.nonzero(f > 0)[0].max())
    return {"done_usd": done, "completed": True, "ttc_min": last + 1,
            "impact_bps": _cost_bps(side.buy, done, float((sh * mid).sum()), 1.0),
            "shortfall_bps": _cost_bps(side.buy, done, float(sh.sum()), arrival_mid)}


def first_valid_mid(side: Side, rows: np.ndarray) -> float:
    ok = np.nonzero(np.isfinite(side.mid[rows]) & (side.avail[rows] > 0))[0]
    return float(side.mid[rows][ok[0]]) if len(ok) else np.nan


# ---------------------------------------------------------------- one day
def day_volumes(job) -> list:
    """Pass A (cheap): per name, the day's two-venue dollar and share volume over the working minutes and over the last hour."""
    date, close_ny = job
    n_min = session_minutes(close_ny)
    open_ns = pd.Timestamp(f"{date} 09:30", tz=TZ).value
    tr = {v: load_trades(date, v) for v in VENUES}
    if any(t is None for t in tr.values()):
        return []
    rows = []
    for sym in SYMBOLS:
        usd, sh = np.zeros(n_min), np.zeros(n_min)
        for v in VENUES:
            if sym in tr[v]:
                ts, u, s = tr[v][sym]
                usd += minute_volume(ts, u, open_ns, n_min)
                sh += minute_volume(ts, s, open_ns, n_min)
        rows.append({"date": date, "symbol": sym, "close_ny": close_ny, "n_min": n_min,
                     "vol_day_usd": usd[FIRST_WORK_MIN:].sum(), "vol_lasthour_usd": usd[n_min - LAST_HOUR_MIN:].sum(),
                     "vol_day_sh": sh[FIRST_WORK_MIN:].sum(), "vol_lasthour_sh": sh[n_min - LAST_HOUR_MIN:].sum()})
    return rows


def trailing_table(vol: pd.DataFrame) -> pd.DataFrame:
    """Per name and day: trailing 5-day AVERAGE (the 5 trading days before it, this day excluded) of the last-hour and
    whole-day two-venue dollar volume. NaN for the first 5 days of the sample."""
    v = vol.sort_values(["symbol", "date"]).copy()
    for c in ("vol_lasthour_usd", "vol_day_usd"):
        v["trail5_" + c.replace("vol_", "").replace("_usd", "")] = (
            v.groupby("symbol")[c].transform(lambda x: x.shift(1).rolling(TRAIL_DAYS).mean()))
    return v


def analyse_day(job):
    """Pass B: everything for one day. job = (date, close_ny, {symbol: (trail5_lasthour_usd, trail5_day_usd)}).
    Returns (profile rows, order rows, day rows) as DataFrames, or None if a file is missing."""
    date, close_ny, trail = job
    n_min = session_minutes(close_ny)
    open_ns = pd.Timestamp(f"{date} 09:30", tz=TZ).value
    t_ns = open_ns + NS_MIN * np.arange(n_min)
    books = {v: load_books(date, v) for v in VENUES}
    trades = {v: load_trades(date, v) for v in VENUES}
    if any(b is None for b in books.values()) or any(t is None for t in trades.values()):
        return None
    day_rows, order_rows, prof_rows = [], [], []
    work_day = np.arange(FIRST_WORK_MIN, n_min)
    work_last = np.arange(n_min - LAST_HOUR_MIN, n_min)
    windows = {"day": work_day, "lasthour": work_last}
    for sym in SYMBOLS:
        parts = [state_at(books[v].get(sym), t_ns) for v in VENUES]
        bpx, bsz, apx, asz = (np.concatenate([p[i] for p in parts], axis=1) for i in range(4))
        vol = np.zeros(n_min)
        for v in VENUES:
            if sym in trades[v]:
                ts, u, _ = trades[v][sym]
                vol += minute_volume(ts, u, open_ns, n_min)
        bm = book_metrics(bpx, bsz, apx, asz)

        # ---- half-hour profile (working minutes only)
        m = np.arange(FIRST_WORK_MIN, n_min)
        frame = pd.DataFrame({"bucket": m // BUCKET_MIN, "valid": bm["valid"][m], "hs_bps": bm["hs_bps"][m],
                              "d10": bm["d10"][m], "d25": bm["d25"][m], "vol": vol[m]})
        for b, g in frame.groupby("bucket"):
            prof_rows.append({"date": date, "symbol": sym, "bucket": int(b), "n_minutes": len(g),
                              "valid_share": g["valid"].mean(), "hs_bps": g["hs_bps"].median(),
                              "hs_fill": g["hs_bps"].iloc[:FILL_MARKS].mean(),
                              "d10": g["d10"].median(), "d25": g["d25"].median(),
                              "vol_usd_30min": g["vol"].sum() * BUCKET_MIN / len(g)})     # normalised to a full 30 minutes

        # ---- worked orders
        tr = trail.get(sym, (np.nan, np.nan))
        row = {"date": date, "symbol": sym, "close_ny": close_ny, "n_min": n_min,
               "valid_share": float(bm["valid"][work_day].mean()), "vol_day_usd": vol[work_day].sum(),
               "vol_lasthour_usd": vol[work_last].sum(), "trail5_lasthour": tr[0], "trail5_day": tr[1]}
        for side_name in ("buy", "sell"):
            side = Side(apx if side_name == "buy" else bpx, asz if side_name == "buy" else bsz,
                        bm["mid"], bm["valid"], side_name)
            for wname, rows in windows.items():
                arrival = first_valid_mid(side, rows)
                wvol = float(vol[rows].sum())
                for p in PARTICIPATION:
                    path = pov_path(side, vol, rows, p)
                    capacity = float(path["cum_f"][-1])                  # the biggest order this algorithm could finish
                    row[f"cap_{side_name}_{wname}_pov{int(p * 100)}"] = capacity
                    for size in SIZE_GRID:
                        r = pov_order(side, path, size, arrival)
                        order_rows.append({"date": date, "symbol": sym, "side": side_name, "algo": f"POV{int(p * 100)}",
                                           "window": wname, "kind": "grid", "size": size, "own_share": size / wvol if wvol else np.nan, **r})
                for size in TWAP_SIZES:
                    r = twap_order(side, rows, size, arrival)
                    order_rows.append({"date": date, "symbol": sym, "side": side_name, "algo": "TWAP", "window": wname,
                                       "kind": "fixed", "size": size, "own_share": size / wvol if wvol else np.nan, **r})
                # D57 tier-sized orders (size = tier x trailing 5-day average LAST-HOUR volume), worked as TWAP
                if np.isfinite(tr[0]):
                    for t in TIERS:
                        size = t * tr[0]
                        r = twap_order(side, rows, size, arrival)
                        order_rows.append({"date": date, "symbol": sym, "side": side_name, "algo": "TWAP", "window": wname,
                                           "kind": f"tier{int(t * 100)}", "size": size, "own_share": size / wvol if wvol else np.nan, **r})
        day_rows.append(row)
    return pd.DataFrame(prof_rows), pd.DataFrame(order_rows), pd.DataFrame(day_rows)


# ---------------------------------------------------------------- summaries
def summarise_profile(prof: pd.DataFrame, days: pd.DataFrame) -> pd.DataFrame:
    """Median day per name and half-hour (normal 390-minute days only).  hs_bps_fill_mean is the one average: the mean over the
    days of the mean half-spread at the first FILL_MARKS minute marks of the half hour, which is what an order sent at its
    start pays on average.  The cost model of the intraday study charges it (src/mft/costs.py)."""
    normal = set(days.loc[days.close_ny == "16:00", "date"])
    p = prof[prof.date.isin(normal)]
    total = p.groupby(["symbol", "date"])["vol_usd_30min"].transform("sum")
    p = p.assign(vol_share=p["vol_usd_30min"] / total)
    out = []
    for (sym, b), g in p.groupby(["symbol", "bucket"]):
        t0 = 570 + b * BUCKET_MIN
        out.append({"symbol": sym, "bucket": int(b), "start": f"{t0 // 60:02d}:{t0 % 60:02d}", "n_days": g["date"].nunique(),
                    "hs_bps_median": g["hs_bps"].median(), "hs_bps_bad90": g["hs_bps"].quantile(0.9),
                    "hs_bps_fill_mean": g["hs_fill"].mean(),
                    "depth10_median": g["d10"].median(), "depth10_bad10": g["d10"].quantile(0.1),
                    "depth25_median": g["d25"].median(), "depth25_bad10": g["d25"].quantile(0.1),
                    "vol_usd_median": g["vol_usd_30min"].median(), "vol_share_median": g["vol_share"].median(),
                    "valid_share_median": g["valid_share"].median()})
    return pd.DataFrame(out)


def shortfall_stats(done: pd.DataFrame, paired: bool):
    """Mean and median shortfall (bps) of completed orders. paired=True (buys and sells pooled): first average the buy and the
    sell of the SAME day, so the random price move of that day (which helps one side and hurts the other) cancels."""
    if paired:
        byd = done.groupby("date")["shortfall_bps"].agg(["mean", "count"])
        x = byd.loc[byd["count"] == 2, "mean"]
    else:
        x = done["shortfall_bps"]
    return (float(x.mean()), float(x.median())) if len(x) else (np.nan, np.nan)


def summarise_orders(orders: pd.DataFrame, days: pd.DataFrame) -> pd.DataFrame:
    """Per name, side(+both), algorithm, window, kind and size: completion share and costs of completed orders.
    Normal days only. For tier rows (size changes every day) the size column holds the median size."""
    normal = set(days.loc[days.close_ny == "16:00", "date"])
    o = orders[orders.date.isin(normal)].copy()
    o["size_key"] = np.where(o["kind"].str.startswith("tier"), 0.0, o["size"])          # tiers: one group per tier, any size
    out = []
    for side in ("buy", "sell", "both"):
        s = o if side == "both" else o[o.side == side]
        for (sym, algo, win, kind, _), g in s.groupby(["symbol", "algo", "window", "kind", "size_key"]):
            done = g[g.completed]
            sf_mean, sf_median = shortfall_stats(done, paired=(side == "both"))
            out.append({"symbol": sym, "side": side, "algo": algo, "window": win, "kind": kind,
                        "size": float(g["size"].median()), "n_orders": len(g), "n_days": g["date"].nunique(),
                        "completed_share": float(g["completed"].mean()),
                        "ttc_min_median": float(done["ttc_min"].median()) if len(done) else np.nan,
                        "impact_bps_mean": float(done["impact_bps"].mean()) if len(done) else np.nan,
                        "impact_bps_median": float(done["impact_bps"].median()) if len(done) else np.nan,
                        "shortfall_bps_mean": sf_mean, "shortfall_bps_median": sf_median,
                        "own_share_median": float(g["own_share"].median())})
    return pd.DataFrame(out)


def max_size_table(worked: pd.DataFrame) -> pd.DataFrame:
    """Key table: per name, participation cap and window, the biggest grid size that completes by the close on at least
    90% (and at least 50%) of the days (buys and sells pooled), with its average cost on the days it completed."""
    w = worked[(worked.side == "both") & (worked.kind == "grid")]
    out = []
    for (sym, algo, win), g in w.groupby(["symbol", "algo", "window"]):
        g = g.sort_values("size")
        row = {"symbol": sym, "algo": algo, "window": win}
        for q, tag in ((0.9, "p90"), (0.5, "p50")):
            ok = g[g.completed_share >= q]
            if ok.empty:
                row.update({f"max_size_{tag}": 0.0, f"impact_bps_{tag}": np.nan, f"shortfall_bps_{tag}": np.nan,
                            f"ttc_min_{tag}": np.nan, f"completed_share_{tag}": np.nan})
            else:
                r = ok.iloc[-1]                                              # biggest size that still meets the bar
                row.update({f"max_size_{tag}": r["size"], f"impact_bps_{tag}": r["impact_bps_mean"],
                            f"shortfall_bps_{tag}": r["shortfall_bps_mean"], f"ttc_min_{tag}": r["ttc_min_median"],
                            f"completed_share_{tag}": r["completed_share"]})
        out.append(row)
    return pd.DataFrame(out)


def tier_table(days: pd.DataFrame, orders: pd.DataFrame, share: pd.DataFrame, share_old: pd.DataFrame = None) -> pd.DataFrame:
    """D57 tiers per name: trailing-5-day average two-venue volume (last hour and whole day), what 2/5/10% of it is, the
    cost of working tier-sized orders as TWAP, and how a $100k order falls into the tiers."""
    d = days[(days.close_ny == "16:00") & days.trail5_lasthour.notna()]
    o = orders[orders.date.isin(set(d.date)) & orders.kind.str.startswith("tier")]
    out = []
    for sym in SYMBOLS:
        g = d[d.symbol == sym]
        r = {"symbol": sym, "n_days": len(g),
             "trail5_lasthour_median": g.trail5_lasthour.median(), "trail5_lasthour_p10": g.trail5_lasthour.quantile(0.1),
             "trail5_lasthour_p90": g.trail5_lasthour.quantile(0.9),
             "trail5_day_median": g.trail5_day.median(), "trail5_day_p10": g.trail5_day.quantile(0.1),
             "trail5_day_p90": g.trail5_day.quantile(0.9),
             "two_venue_share_of_consolidated": float(share.loc[share.symbol == sym, "two_venue_share"].median()) if len(share) else np.nan,
             "two_venue_share_earlier_24d": (float(share_old.loc[share_old.symbol == sym, "two_venue_share"].median())
                                             if share_old is not None and len(share_old) else np.nan)}
        for t in TIERS:
            k = int(t * 100)
            r[f"size_lasthour_{k}pct_median"] = t * r["trail5_lasthour_median"]
            r[f"size_lasthour_{k}pct_p10"] = t * r["trail5_lasthour_p10"]
            r[f"size_day_{k}pct_median"] = t * r["trail5_day_median"]
            r[f"size_day_{k}pct_p10"] = t * r["trail5_day_p10"]
            for win in ("lasthour", "day"):
                x = o[(o.symbol == sym) & (o.kind == f"tier{k}") & (o.window == win)]
                done = x[x.completed]
                r[f"tier{k}_{win}_completed"] = float(x.completed.mean()) if len(x) else np.nan
                r[f"tier{k}_{win}_impact_bps"] = float(done.impact_bps.mean()) if len(done) else np.nan
                r[f"tier{k}_{win}_shortfall_bps"] = shortfall_stats(done, paired=True)[0]
        # how does a $100k order sit in the D57 tiers? (share of days; on two-venue volume as measured)
        ratio = 100_000 / g.trail5_lasthour
        r["usd100k_normal_le2pct"] = float((ratio <= 0.02).mean())
        r["usd100k_half_2to5pct"] = float(((ratio > 0.02) & (ratio <= 0.05)).mean())
        r["usd100k_skip_gt5pct"] = float((ratio > 0.05).mean())
        r["usd100k_median_pct_of_lasthour"] = float(ratio.median())
        # scale-up: consolidated volume ~ two-venue volume / share. Two readings of the share: measured on every day (continuous
        # 09:31-16:00 vs the full consolidated day: a lower bound) and the earlier 24-day check that includes the closing cross
        for tag, key in (("consolidated_equiv", "two_venue_share_of_consolidated"), ("consolidated_equiv_earlier", "two_venue_share_earlier_24d")):
            sh = r[key]
            if np.isfinite(sh) and sh > 0:
                ratio_c = 100_000 / (g.trail5_lasthour / sh)
                r[f"usd100k_normal_le2pct_{tag}"] = float((ratio_c <= 0.02).mean())
                r[f"usd100k_half_2to5pct_{tag}"] = float(((ratio_c > 0.02) & (ratio_c <= 0.05)).mean())
                r[f"usd100k_skip_gt5pct_{tag}"] = float((ratio_c > 0.05).mean())
        out.append(r)
    return pd.DataFrame(out)


def venue_share_all_days(days: pd.DataFrame) -> pd.DataFrame:
    """Two-venue share of CONSOLIDATED daily share volume (data/ohlcv_daily.csv) for every day we have. The consolidated
    figure includes both auctions, ours the continuous market from 09:31 only: the share is therefore a lower bound."""
    o = pd.read_csv(DATA / "ohlcv_daily.csv", usecols=["date", "ticker", "volume"], parse_dates=["date"])
    o["date"] = o["date"].dt.strftime("%Y-%m-%d")
    o = o.rename(columns={"ticker": "symbol", "volume": "consolidated_sh"})
    m = days.merge(o, on=["date", "symbol"], how="left")
    m = m[(m.close_ny == "16:00") & (m.consolidated_sh > 0)]
    m = m.assign(two_venue_share=m["vol_day_sh"] / m["consolidated_sh"])
    return m[["date", "symbol", "vol_day_sh", "consolidated_sh", "two_venue_share"]]


# ---------------------------------------------------------------- the written report
def _usd(x) -> str:
    if x is None or not np.isfinite(x):
        return "n/a"
    if abs(x) >= 1e6:
        return f"${x / 1e6:.2f}M"
    if abs(x) >= 1e4:
        return f"${x / 1e3:.0f}k"
    if abs(x) >= 1e3:
        return f"${x / 1e3:.1f}k"
    return f"${x:,.0f}"


def _bps(x, nd=1) -> str:
    return "n/a" if x is None or not np.isfinite(x) else f"{x:.{nd}f}"


def _pct(x, nd=0) -> str:
    return "n/a" if x is None or not np.isfinite(x) else f"{x * 100:.{nd}f}%"


def _mins(x) -> str:
    if x is None or not np.isfinite(x):
        return "n/a"
    return f"{x:.0f} min" if x < 120 else f"{x / 60:.1f} h"


def pick(df: pd.DataFrame, **kw):
    """The single row of df matching all keyword filters (None if absent)."""
    m = np.ones(len(df), dtype=bool)
    for k, v in kw.items():
        m &= (df[k] == v).to_numpy()
    r = df[m]
    return r.iloc[0] if len(r) else None


# ---------------------------------------------------------------- verdict and caveats (text built from the tables above)
def _names(lst) -> str:
    return ", ".join(lst) if lst else "none"


def build_verdict(worked: pd.DataFrame, maxsize: pd.DataFrame, tiers: pd.DataFrame) -> list:
    W = lambda **kw: pick(worked, **kw)

    def lowest_cap(sym, size, win):
        """Smallest participation cap (in %) at which the order finishes by the close on >= 90% of days, else None."""
        for p in PARTICIPATION:
            r = W(symbol=sym, side="both", algo=f"POV{int(p * 100)}", window=win, size=float(size), kind="grid")
            if r is not None and r["completed_share"] >= 0.9:
                return int(round(p * 100))
        return None

    def share_done(sym, size, win, p):
        r = W(symbol=sym, side="both", algo=f"POV{p}", window=win, size=float(size), kind="grid")
        return np.nan if r is None else r["completed_share"]

    def twap(sym, size, win):
        return W(symbol=sym, side="both", algo="TWAP", window=win, size=float(size), kind="fixed")

    L = ["## 5. Verdict: is $100k per stock workable?\n"]
    cap = {(size, win): {s: lowest_cap(s, size, win) for s in SYMBOLS} for size in TWAP_SIZES for win in ("day", "lasthour")}
    for size in TWAP_SIZES:
        for win, title in (("day", "worked over the whole day"), ("lasthour", "worked in the last hour only")):
            c = cap[(size, win)]
            by = {p: [s for s in SYMBOLS if c[s] == p] for p in (2, 5, 10)}
            none = [s for s in SYMBOLS if c[s] is None]
            L.append(f"- **{_usd(size)} per stock, {title}.** Finishes by the close on at least 90% of days at a 2% participation cap: {_names(by[2])}; "
                     f"needs 5%: {_names(by[5])}; needs 10%: {_names(by[10])}; does not reliably finish even at 10%: {_names(none)}.")
    L.append("")

    # the cost of the $100k order
    tw_day = [twap(s, 100_000, "day") for s in SYMBOLS]
    tw_hr = [twap(s, 100_000, "lasthour") for s in SYMBOLS]
    L.append(f"**Cost of a $100k order.** Spread plus book-walking only (no fees): worked evenly over the whole day (TWAP) the impact is "
             + ", ".join(f"{s} {_bps(r['impact_bps_mean'])}" for s, r in zip(SYMBOLS, tw_day)) + " bps; in the last hour only: "
             + ", ".join(f"{s} {_bps(r['impact_bps_mean'])}" for s, r in zip(SYMBOLS, tw_hr)) + " bps. "
             "The last hour is cheaper because the spread is tightest then (section 3) and its volume is the heaviest, but a participation-capped order has only that "
             "one hour to finish. An order that takes liquidity as fast as its cap allows (POV) front-loads into the open, where spreads are widest, "
             "so POV costs more than TWAP in the whole-day table.\n")

    # per stock
    for s in SYMBOLS:
        t = tiers[tiers.symbol == s].iloc[0]
        d100 = {p: share_done(s, 100_000, "day", p) for p in (2, 5, 10)}
        h100 = {p: share_done(s, 100_000, "lasthour", p) for p in (2, 5, 10)}
        tw = twap(s, 100_000, "day")
        L.append(f"- **{s}.** $100k is {_pct(tw['own_share_median'], 1)} of an average day's two-venue volume and {_pct(t['usd100k_median_pct_of_lasthour'], 1)} of the trailing-5-day "
                 f"last-hour volume. Finishes by the close at a 2% / 5% / 10% cap on {_pct(d100[2], 1)} / {_pct(d100[5], 1)} / {_pct(d100[10], 1)} of days over the whole day and on "
                 f"{_pct(h100[2], 1)} / {_pct(h100[5], 1)} / {_pct(h100[10], 1)} of days in the last hour alone. D57 tiers on the two-venue volume we measured: "
                 f"normal {_pct(t['usd100k_normal_le2pct'])} / half size {_pct(t['usd100k_half_2to5pct'])} / skip {_pct(t['usd100k_skip_gt5pct'])} of days; "
                 f"on a consolidated-equivalent volume (section 4): normal {_pct(min(t['usd100k_normal_le2pct_consolidated_equiv'], t['usd100k_normal_le2pct_consolidated_equiv_earlier']))} to {_pct(max(t['usd100k_normal_le2pct_consolidated_equiv'], t['usd100k_normal_le2pct_consolidated_equiv_earlier']))} of days.")
    L.append("")

    # overall line (every claim below is computed from the tables)
    def worst(win):
        vals = [cap[(100_000, win)][s] for s in SYMBOLS]
        w = 99 if any(v is None for v in vals) else max(vals)
        return w, [s for s, v in zip(SYMBOLS, vals) if (v is None and w == 99) or v == w]
    (worst_day, bind_day), (worst_hr, bind_hr) = worst("day"), worst("lasthour")
    show = lambda v: "more than 10%" if v == 99 else f"{v}%"
    mx = {s: {p: pick(maxsize, symbol=s, algo=f"POV{p}", window="day") for p in (2, 5, 10)} for s in SYMBOLS}
    thinnest = min(SYMBOLS, key=lambda s: mx[s][5]["max_size_p90"])
    if worst_day == 99:
        head = (f"**Bottom line. $100k per stock is NOT reliably workable on the two venues alone:** even at a 10% participation cap over the whole day "
                f"{_names(bind_day)} fails to finish by the close on more than 1 day in 10.")
    else:
        head = (f"**Bottom line. Yes: $100k per stock is workable on the two venues alone.** Over the whole day every name finishes on at least 90% of days at a participation cap of "
                f"{show(worst_day)} of two-venue volume or less (binding name: {_names(bind_day)}); in the last hour alone the cap needed is {show(worst_hr)} (binding: {_names(bind_hr)}).")
    L.append(head + f" The cost is {_bps(min(r['impact_bps_mean'] for r in tw_hr))}-{_bps(max(r['impact_bps_mean'] for r in tw_day))} bps per leg of spread and book-walking "
             f"depending on name and window (no fees). What limits size is the *volume we are willing to take*, not displayed depth: with a 5% cap the biggest order that finishes "
             f"by the close on 90% of days is " + ", ".join(f"{s} {_usd(mx[s][5]['max_size_p90'])}" for s in SYMBOLS) + " over the whole day; with a 2% cap "
             + ", ".join(f"{s} {_usd(mx[s][2]['max_size_p90'])}" for s in SYMBOLS) + f". {thinnest} is the thinnest name and the one that decides the size of the whole trade.\n")

    def phrase(s, size):
        d, h = cap[(size, "day")][s], cap[(size, "lasthour")][s]
        return (f"{s}: " + (f"{d}% cap over the day" if d else "not reliably, even at 10%, over the day") + "; "
                + (f"{h}% cap in the last hour" if h else "not reliably, even at 10%, in the last hour"))
    L.append("**$300k per stock** (smallest participation cap that finishes on at least 90% of days): " + " | ".join(phrase(s, 300_000) for s in SYMBOLS) + ".\n")

    # D57 tiers: where $100k falls, and what the tiers cost
    normal2 = {s: tiers[tiers.symbol == s].iloc[0]["usd100k_normal_le2pct"] for s in SYMBOLS}
    normalc = {s: tiers[tiers.symbol == s].iloc[0]["usd100k_normal_le2pct_consolidated_equiv"] for s in SYMBOLS}
    low = [s for s in SYMBOLS if normal2[s] < 0.9]
    step = {s: (tiers[tiers.symbol == s].iloc[0]["tier10_lasthour_impact_bps"] - tiers[tiers.symbol == s].iloc[0]["tier2_lasthour_impact_bps"]) for s in SYMBOLS}
    done10 = {s: tiers[tiers.symbol == s].iloc[0]["tier10_lasthour_completed"] for s in SYMBOLS}
    L.append("**D57 tiers.** Applied to the two-venue volume we measured, $100k is in the normal tier (up to 2% of the trailing-5-day last-hour volume) on "
             + ", ".join(f"{s} {_pct(normal2[s])}" for s in SYMBOLS) + " of days"
             + (f"; so {_names(low)} would usually be in the half-size tier (2-5%)" if low else "; no name would need the half-size tier")
             + ". If instead the tiers are read on consolidated volume (two-venue volume scaled up by the section 0 share), the share of normal-tier days is "
             + ", ".join(f"{s} {_pct(normalc[s])}" for s in SYMBOLS) + ". "
             f"Working a tier-sized order evenly over the last hour costs about {_bps(min(step.values()))}-{_bps(max(step.values()))} bps more at the 10% tier than at the 2% tier "
             f"(section 4), and finishes on {_pct(min(done10.values()))}-{_pct(max(done10.values()))} of days"
             + (": on this data the tier boundaries are risk limits on how much of the volume we take, not a point where the cost jumps.\n" if max(step.values()) < 3
                else ": the cost does rise noticeably from tier to tier.\n"))
    return L


def build_caveats() -> list:
    return [
        "## 6. Caveats (read before quoting any number)\n",
        "- **Two venues only.** Nasdaq and NYSE are 33-44% of consolidated volume over the day (about a quarter in the continuous market). Other lit venues (Arca, Cboe, MEMX, IEX ...) "
        "and off-exchange trading are not in the book or the volume used here, so capacity is understated (by roughly 2.3x - 4x) and the participation caps are relative to the two-venue volume. "
        "Those venues' fees and rebates differ from Nasdaq's and NYSE's and are unobserved; **no fees are included in any cost shown.**\n",
        "- **A simulation on resting displayed size, not actual fills.** Each slice is assumed to fill against the book as it stood at the start of the minute, and the book is "
        "assumed to be refilled by the next minute (that is what the data shows, but our own orders would also be visible and quotes could be pulled: no adverse selection or signalling is modelled). "
        "Only marketable orders are modelled; a passive order could save part of the spread but may not fill.\n",
        "- **Volume is read for the same minute** (a participation order takes p x the volume printed in that minute, which a live algorithm only knows as it happens). Our own fills would also "
        "add to the volume, so a true p% share would be p/(1+p) of the total: a small effect.\n",
        "- **Auctions are outside the test.** The first minute (opening cross) is skipped and the closing cross (16:00) is not in the data, so 'finishes by the close' means by 16:00 in the continuous market. "
        "Closing-auction capacity is in `results/liquidity_study.md`.\n",
        "- Each venue shows only 10 price levels per side; slices never go beyond 25 bps from the mid, so a deep walk is cut off rather than priced. Minutes where the two-venue book is crossed "
        "(a stale quote on one venue) or empty are treated as untradable.\n",
        "- Shortfall includes the random price move while the order is worked; it is averaged over each day's buy and sell so it cancels, but it is noisy day by day. Impact is the cleaner cost measure.\n",
        "- The three early-close days (2025-07-03, 2025-11-28, 2025-12-24) are in the daily table but not in any median. Days with a missing file are skipped (count at the top).\n",
        "- Description of today's market only. Nothing here was used to select, tune or evaluate any strategy (D40), and it does not feed the development backtest.\n",
    ]


def write_report(info: dict, profile: pd.DataFrame, worked: pd.DataFrame, maxsize: pd.DataFrame, tiers: pd.DataFrame,
                 share_all: pd.DataFrame, share_old: pd.DataFrame) -> None:
    L = []
    W = lambda **kw: pick(worked, **kw)
    sh_med = share_all.groupby("symbol")["two_venue_share"].median().reindex(SYMBOLS)
    L.append("# Full-day liquidity check (2025-01 to 2026-09): can an order be WORKED through the whole session?\n")
    L.append("_Generated by `python -m src.step3e_fullday_liquidity` from the Databento pulls in `src/step3c_holdout_book_pull.py` "
             "(first hour + midday + last hour of the order book, and the trades of every window). **Liquidity description only "
             "(decision D40): no signal, trade or P&L was computed for 2025+; a 'worked order' is a hypothetical marketable order "
             "used to measure what the book and the volume allow.** Tables: `results/tables/liquidity_fullday_{profile,worked,maxsize,tiers,daily}.csv`._\n")

    L.append("## What was measured\n")
    L.append(f"- {info['n_days']} trading days ({info['first']} to {info['last']}), the WHOLE regular session 09:30-16:00 (the 3 early-close days "
             f"2025-07-03, 2025-11-28 and 2025-12-24, 09:30-13:00, are complete in the data but left out of every median below, so {info['n_normal']} "
             f"normal days are used). {info['n_missing']} days had a missing file and are skipped. Names: MGM, WYNN, RRR, BYD.\n"
             "- Book = the top 10 price levels of **Nasdaq (XNAS) and NYSE (XNYS) added together**, read at the start of every minute. Volume = dollars "
             "traded on those same two venues in each minute (trade records).\n"
             "- The first minute (09:30-09:31, opening-cross print) is left out and orders start at 09:31. The closing cross is not in the data: "
             "'by the close' means by 16:00 in the continuous market. A minute where the two venues cross each other or one side is empty is not tradable "
             "(share of working minutes with a usable book, median day: " + ", ".join(f"{s} {_pct(info['valid'].get(s, np.nan), 1)}" for s in SYMBOLS) + ").\n"
             f"- Worked orders (buy and sell separately, then pooled): each slice is a marketable order that eats the best prices first but never goes "
             f"further than {LIMIT_BPS:.0f} bps from that minute's mid, and it is filled against that minute's book only (the next minute shows a fresh, refilled book). "
             "TWAP = equal slices every minute (unfilled part carried on). POV 2% / 5% / 10% = in each minute take at most that share of the minute's two-venue "
             "dollar volume, or whatever the book shows inside the limit if less. Windows: whole day (09:31-close) or last hour only.\n"
             "- **Costs, in bps.** *Impact* = average price paid vs the mids of the minutes in which we traded (spread crossed + book walked). "
             "*Shortfall* = average price vs the mid at the start of the window; it also contains the random price move while the order is worked, which "
             "cancels when each day's buy and sell are averaged (done here for the pooled rows) but not within one side. Exchange fees are not included (see section 0).\n")

    # ---- scale-up
    L.append("## 0. Two venues are only part of the market (read this first)\n")
    old = share_old.groupby("symbol")["two_venue_share"].median().reindex(SYMBOLS) if len(share_old) else pd.Series(dtype=float)
    L.append("Nasdaq + NYSE are only a minority of all trading. Share of the *consolidated* daily share volume (`data/ohlcv_daily.csv`) that printed on these two venues:\n")
    L.append("| name | earlier 24-day check, whole day incl. the 16:00 closing cross (`liquidity_holdout_check.md`) | this data, every normal day, continuous trading 09:31-16:00 only (a lower bound: the consolidated figure also holds both auctions) | consolidated volume is about this many times our two-venue volume |")
    L.append("|---|---|---|---|")
    for sym in SYMBOLS:
        o, c = old.get(sym, np.nan), sh_med[sym]
        lo, hi = sorted([1 / o if np.isfinite(o) else 1 / c, 1 / c])
        L.append(f"| {sym} | {_pct(o, 0)} | {_pct(c, 0)} | {lo:.1f}x - {hi:.1f}x |")
    L.append("\n**Scale-up note.** Everything below is measured on **two venues only, which are 33-44% of consolidated volume over the whole day (about a quarter of it in the continuous "
             "market alone)**. A cap of p% of two-venue volume is therefore only about p x 0.25-0.45 % of consolidated volume (5% of two-venue = about 1.3-2.2% of consolidated). "
             "Conversely, if a rule is written on consolidated volume (like D57's 2% / 5% tiers) but every share has to be bought on these two venues, "
             "2% of consolidated = roughly 5-8% of two-venue volume. If the same order were spread over all venues in proportion, the sizes in the tables "
             "could be roughly 2.3x - 4x larger; that is NOT tested here because the other venues' books were not pulled. "
             "**Other venues' fees also differ from Nasdaq's and NYSE's (taker fees, rebates, access fees): unobserved here**, so the costs shown are spread and book-walking cost only.\n")

    # ---- key table
    L.append("## 1. Key table: the biggest order that completes by the close\n")
    L.append("Largest size on the grid (10k, 15k, 20k ... 10M) that finishes before the end of the window on at least 90% of days (buys and sells pooled), "
             "with the average cost on the days it finishes and the median time it takes. A size above the table's entry fails to finish on more than 1 day in 10.\n")
    for win, title in (("day", "Worked over the whole day (09:31-16:00)"), ("lasthour", "Worked in the last hour only (15:00-16:00)")):
        L.append(f"**{title}** - cell = size (impact bps / shortfall bps / median time to finish)\n")
        L.append("| name | 2% of two-venue volume | 5% | 10% |")
        L.append("|---|---|---|---|")
        for sym in SYMBOLS:
            cells = []
            for p in PARTICIPATION:
                r = pick(maxsize, symbol=sym, algo=f"POV{int(p * 100)}", window=win)
                cells.append("none (< $10k)" if r is None or r["max_size_p90"] == 0 else
                             f"**{_usd(r['max_size_p90'])}** ({_bps(r['impact_bps_p90'])} / {_bps(r['shortfall_bps_p90'])} / {_mins(r['ttc_min_p90'])})")
            L.append(f"| {sym} | " + " | ".join(cells) + " |")
        L.append("")
    L.append("**The median day** (largest size that finishes on at least half of the days), whole day:\n")
    L.append("| name | 2% | 5% | 10% |")
    L.append("|---|---|---|---|")
    for sym in SYMBOLS:
        cells = []
        for p in PARTICIPATION:
            r = pick(maxsize, symbol=sym, algo=f"POV{int(p * 100)}", window="day")
            cells.append("none" if r is None or r["max_size_p50"] == 0 else
                         f"{_usd(r['max_size_p50'])} ({_bps(r['impact_bps_p50'])} / {_bps(r['shortfall_bps_p50'])} / {_mins(r['ttc_min_p50'])})")
        L.append(f"| {sym} | " + " | ".join(cells) + " |")
    L.append("")

    # ---- $100k and $300k
    L.append("## 2. The two sizes asked about: $100k and $300k per stock\n")
    for size in TWAP_SIZES:
        for win, title, vname in (("day", "whole day (09:31-16:00)", "day"), ("lasthour", "last hour only (15:00-16:00)", "last-hour")):
            L.append(f"**{_usd(size)} per stock, {title}** - buys and sells shown separately; time and shortfall pooled (the shortfall averages each day's buy and sell). "
                     "'Our share' = the order as a share of that window's two-venue volume (median day).\n")
            L.append(f"| name | algorithm | finishes by the close (buy / sell) | median time (pooled) | impact bps (buy / sell) | shortfall bps (pooled) | our share of {vname} volume |")
            L.append("|---|---|---|---|---|---|---|")
            for sym in SYMBOLS:
                for algo in ("TWAP", "POV2", "POV5", "POV10"):
                    kw = dict(symbol=sym, algo=algo, window=win, size=float(size), kind="fixed" if algo == "TWAP" else "grid")
                    rb, rs, r = W(side="buy", **kw), W(side="sell", **kw), W(side="both", **kw)
                    if r is None or rb is None or rs is None:
                        continue
                    L.append(f"| {sym} | {algo} | {_pct(rb['completed_share'])} / {_pct(rs['completed_share'])} | {_mins(r['ttc_min_median'])} | "
                             f"{_bps(rb['impact_bps_mean'])} / {_bps(rs['impact_bps_mean'])} | {_bps(r['shortfall_bps_mean'])} | {_pct(r['own_share_median'], 1)} |")
            L.append("")

    # ---- profile
    L.append("## 3. Intraday profile, half hour by half hour (median normal day; in brackets the bad-tail day: 90th percentile for spread, 10th for depth)\n")
    L.append("Spread and depth are read at the start of each minute and medianed over the minutes of the half hour. Depth = dollars within 10 / 25 bps of the "
             "mid, one side of the book (average of bid and ask side), two venues together. Traded = dollars traded on the two venues in the half hour "
             "(the first bucket leaves out the opening-cross minute and is scaled to 30 minutes). `liquidity_fullday_profile.csv` also has "
             "`hs_bps_fill_mean`, the average over days of the half-spread at the first five minute marks of the half hour: the cost model of the intraday study "
             "charges that number, because a trade pays the average spread at its own time and not the median one.\n")
    for sym in SYMBOLS:
        L.append(f"**{sym} ({LISTING[sym]}-listed)**\n")
        L.append("| from | half-spread bps | depth within 10 bps | depth within 25 bps | traded $ in the half hour | share of day |")
        L.append("|---|---|---|---|---|---|")
        for r in profile[profile.symbol == sym].sort_values("bucket").itertuples():
            L.append(f"| {r.start} | {_bps(r.hs_bps_median)} ({_bps(r.hs_bps_bad90)}) | {_usd(r.depth10_median)} ({_usd(r.depth10_bad10)}) | "
                     f"{_usd(r.depth25_median)} ({_usd(r.depth25_bad10)}) | {_usd(r.vol_usd_median)} | {_pct(r.vol_share_median, 1)} |")
        L.append("")

    first, mid_b, last = (profile[profile.bucket == b].set_index("symbol") for b in (0, 5, profile.bucket.max()))
    L.append("**Reading the profile.** The half-spread is widest at the open and falls all day: "
             + "; ".join(f"{s} {_bps(first.loc[s, 'hs_bps_median'])} bps at 09:30, {_bps(mid_b.loc[s, 'hs_bps_median'])} at 12:00, {_bps(last.loc[s, 'hs_bps_median'])} at 15:30" for s in SYMBOLS)
             + ". Depth within 25 bps (one side) grows the same way: "
             + "; ".join(f"{s} {_usd(first.loc[s, 'depth25_median'])} -> {_usd(mid_b.loc[s, 'depth25_median'])} -> {_usd(last.loc[s, 'depth25_median'])}" for s in SYMBOLS)
             + ". Volume is U-shaped with a very heavy finish: the last half hour (15:30-16:00, closing cross not included) carries "
             + ", ".join(f"{s} {_pct(last.loc[s, 'vol_share_median'])}" for s in SYMBOLS)
             + " of the day's two-venue volume (median day). So the open is the costliest time to take liquidity, the early afternoon is the quietest, and the last hour is where an order is cheapest and easiest to work.\n")

    # ---- D57 tiers
    L.append("## 4. The D57 tiers (2% / 5% / 10% of the trailing 5-day average volume)\n")
    L.append("Trailing 5-day average = the mean of the five trading days BEFORE the day in question (that day excluded), two-venue dollar volume. "
             "Median over days, with the thin-day case (10th percentile) in brackets.\n")
    L.append("| name | last-hour volume (5-day avg) | whole-day volume (5-day avg) | 2% of last hour | 5% of last hour | 10% of last hour | 2% of whole day | 5% of whole day | 10% of whole day |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for r in tiers.itertuples():
        L.append(f"| {r.symbol} | {_usd(r.trail5_lasthour_median)} ({_usd(r.trail5_lasthour_p10)}) | {_usd(r.trail5_day_median)} ({_usd(r.trail5_day_p10)}) | "
                 f"{_usd(r.size_lasthour_2pct_median)} ({_usd(r.size_lasthour_2pct_p10)}) | {_usd(r.size_lasthour_5pct_median)} ({_usd(r.size_lasthour_5pct_p10)}) | "
                 f"{_usd(r.size_lasthour_10pct_median)} ({_usd(r.size_lasthour_10pct_p10)}) | {_usd(r.size_day_2pct_median)} ({_usd(r.size_day_2pct_p10)}) | "
                 f"{_usd(r.size_day_5pct_median)} ({_usd(r.size_day_5pct_p10)}) | {_usd(r.size_day_10pct_median)} ({_usd(r.size_day_10pct_p10)}) |")
    L.append("\n**Where does $100k fall?** Share of days on which $100k is within the normal tier (<= 2% of the trailing-5-day last-hour volume), the half-size tier (2-5%) or the skip tier (> 5%). "
             "First on the two-venue volume we measured, then on a consolidated-equivalent volume (two-venue volume divided by the name's two-venue share from section 0; "
             "the tiers were written with total volume in mind, and the share is uncertain, so both readings are shown):\n")
    L.append("| name | $100k as % of last-hour volume (median day) | two venues as measured: normal / half / skip | consolidated-equivalent, two venues = their measured continuous share (about 25%) | consolidated-equivalent, two venues = 33-44% (earlier check) |")
    L.append("|---|---|---|---|---|")
    for r in tiers.itertuples():
        trip = lambda tag: f"{_pct(getattr(r, 'usd100k_normal_le2pct' + tag))} / {_pct(getattr(r, 'usd100k_half_2to5pct' + tag))} / {_pct(getattr(r, 'usd100k_skip_gt5pct' + tag))}"
        L.append(f"| {r.symbol} | {_pct(r.usd100k_median_pct_of_lasthour, 1)} | {trip('')} | {trip('_consolidated_equiv')} | {trip('_consolidated_equiv_earlier')} |")
    L.append("\n**Do the tiers hold up? Cost of working a tier-sized order** (size = tier share x that day's trailing-5-day last-hour volume, worked as TWAP over the last hour; "
             "in brackets: over the whole day). Cell = finishes by the close / impact bps / shortfall bps.\n")
    L.append("| name | 2% tier | 5% tier | 10% tier |")
    L.append("|---|---|---|---|")
    for r in tiers.itertuples():
        cells = []
        for k in (2, 5, 10):
            cells.append(f"{_pct(getattr(r, f'tier{k}_lasthour_completed'))} / {_bps(getattr(r, f'tier{k}_lasthour_impact_bps'))} / {_bps(getattr(r, f'tier{k}_lasthour_shortfall_bps'))} "
                         f"({_pct(getattr(r, f'tier{k}_day_completed'))} / {_bps(getattr(r, f'tier{k}_day_impact_bps'))} / {_bps(getattr(r, f'tier{k}_day_shortfall_bps'))})")
        L.append(f"| {r.symbol} | " + " | ".join(cells) + " |")
    L.append("")
    L.extend(build_verdict(worked, maxsize, tiers))
    L.extend(build_caveats())
    REPORT_MD.write_text("\n".join(L), encoding="utf-8")


# ---------------------------------------------------------------- main
def run(workers: int = 3, limit_days: int = 0):
    sessions = session_table()
    if limit_days:
        sessions = sessions.iloc[:limit_days]
    jobs = [(r.date, r.close_ny) for r in sessions.itertuples(index=False)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        vol = pd.DataFrame([r for res in pool.map(day_volumes, jobs, chunksize=4) for r in res])
        if vol.empty:
            raise SystemExit("no complete days found (need am, midday, pm book files and am/pm trade files for both venues)")
        vol = trailing_table(vol)
        trail = {d: {r.symbol: (r.trail5_lasthour, r.trail5_day) for r in g.itertuples()} for d, g in vol.groupby("date")}
        jobs_b = [(d, c, trail.get(d, {})) for d, c in jobs if d in trail]
        results = [r for r in pool.map(analyse_day, jobs_b, chunksize=2) if r is not None]
    prof = pd.concat([r[0] for r in results], ignore_index=True)
    orders = pd.concat([r[1] for r in results], ignore_index=True)
    day_b = pd.concat([r[2] for r in results], ignore_index=True)
    keep_b = ["date", "symbol", "valid_share"] + [c for c in day_b.columns if c.startswith("cap_")]
    days = vol.merge(day_b[keep_b], on=["date", "symbol"], how="inner")
    days["early_close"] = days["close_ny"] != "16:00"
    return sessions, days, prof, orders


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--days", type=int, default=0, help="only the first N sessions (testing)")
    args = ap.parse_args()
    sessions, days, prof, orders = run(args.workers, args.days)
    from src.step3d_holdout_liquidity import venue_share_table
    TABLES.mkdir(parents=True, exist_ok=True)
    orders.to_parquet(ORDERS_PQ, index=False)
    profile = summarise_profile(prof, days)
    worked = summarise_orders(orders, days)
    maxsize = max_size_table(worked)
    share_all = venue_share_all_days(days)
    share_old = venue_share_table()
    tiers = tier_table(days, orders, share_all, share_old)
    days.to_csv(DAILY_CSV, index=False)
    profile.to_csv(PROFILE_CSV, index=False)
    worked.to_csv(WORKED_CSV, index=False)
    maxsize.to_csv(MAXSIZE_CSV, index=False)
    tiers.to_csv(TIERS_CSV, index=False)
    info = {"n_days": days["date"].nunique(), "first": days["date"].min(), "last": days["date"].max(),
            "n_normal": int((days.drop_duplicates("date")["close_ny"] == "16:00").sum()),
            "n_missing": len(sessions) - days["date"].nunique(),
            "valid": days[~days["early_close"]].groupby("symbol")["valid_share"].median().to_dict()}
    write_report(info, profile, worked, maxsize, tiers, share_all, share_old)
    print(f"wrote {REPORT_MD.name} and 5 tables; {info['n_days']} days, {len(orders)} simulated orders")


if __name__ == "__main__":
    main()
