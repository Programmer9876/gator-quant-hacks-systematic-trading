"""
step3d_holdout_liquidity.py  --  how much liquidity did the 2025-26 order book really show?

LIQUIDITY DESCRIPTION ONLY (decision D40): no signals, trades or P&L are computed for 2025+.

Reads  data/raw/databento/book_holdout/<date>_<VENUE>_<am|pm>.parquet   (made by step3c; ONE day-window at a time)
Writes results/tables/liquidity_holdout_book.csv        one row per day, name and window
       results/tables/liquidity_holdout_summary.csv     median day and a bad-tail day per name, window and period
       results/tables/liquidity_holdout_venue_share.csv two-venue share of consolidated volume (sample days)
       results/liquidity_holdout_check.md               plain-English findings and the verdict

Method, in plain words
  * Once per minute (the book state at the end of each of the 60 minutes of the window) we look at the
    displayed top-10 levels of Nasdaq (XNAS) and NYSE (XNYS) together.
  * Two-venue book: best bid = highest bid on either venue, best ask = lowest ask on either venue,
    mid = their average. Depth at the same price on both venues is added up. Samples where the two
    venues cross (bid >= ask) are skipped and counted.
  * Quoted half-spread = (best ask - best bid) / 2 / mid, in basis points (bps).
  * Dollar depth within 5/10/25/50 bps of mid, on the bid side and on the ask side (price x shares).
    Each venue shows only 10 levels, so for the widest band (50 bps) the number can be a lower bound;
    'share_censored_10/25/50' say how often that happens.
  * Walk-the-book cost: a marketable order of $100k/$250k/$500k/$1M eats the best prices first; cost =
    (average fill price vs mid) in bps, average of the buy and the sell. If the displayed book is too thin
    to fill the order, that minute has no cost and counts against 'fill_*' (the share of minutes it fits).
  * cap10_usd / cap25_usd: the biggest single marketable order (smaller of buy and sell) whose average
    cost stays within 10 / 25 bps of mid.
  * The daily row holds the median over the minutes of that window.
"""
import src  # noqa: F401  (installs the memory guard - project rule)

import numpy as np
import pandas as pd

from src.config import RAW_DB, RESULTS, TABLES, DATA
from src.step3c_holdout_book_pull import (OUT_DIR, SYMBOLS, PX_COLS, SZ_COLS, out_path, parquet_ok, session_table,
                                           day_windows)

BANDS = (5, 10, 25, 50)                              # depth bands in bps
ORDER_SIZES = (100_000, 250_000, 500_000, 1_000_000)  # walk-the-book order sizes in dollars
VENUES = ("XNAS", "XNYS")
LISTING = {"MGM": "NYSE", "WYNN": "Nasdaq", "RRR": "Nasdaq", "BYD": "NYSE"}
BOOK_CSV = TABLES / "liquidity_holdout_book.csv"
SUMMARY_CSV = TABLES / "liquidity_holdout_summary.csv"
SHARE_CSV = TABLES / "liquidity_holdout_venue_share.csv"
REPORT_MD = RESULTS / "liquidity_holdout_check.md"

# Development-period (2018-2024) numbers from results/liquidity_study.md (typed in by hand, source: that file)
DEV = {
    "auction_base": 18_000, "worked_base": 411_000,
    "auction_name": {"MGM": 99_000, "WYNN": 170_000, "RRR": 10_000, "BYD": 19_000},
    "worked_name": {"MGM": 3_060_000, "WYNN": 4_750_000, "RRR": 205_000, "BYD": 503_000},
    "cap25_name": {"MGM": 196_000, "WYNN": 126_000, "RRR": 0, "BYD": 0},       # marketable <= 25 bps
    "depth25_1559": {"MGM": 4_590_000, "WYNN": 2_190_000, "RRR": 423_000, "BYD": 1_110_000},   # both sides, 15:59
    "walk500k_1559": {"MGM": 3.5, "WYNN": 4.6, "RRR": 119.1, "BYD": 10.1},     # bps, $500k at 15:59
    "hs_1559": {"MGM": 1.5, "WYNN": 0.9, "RRR": 2.6, "BYD": 1.7},              # half-spread bps at 15:59
    "hs_0930": {"MGM": 7.6, "WYNN": 12.8, "RRR": 57.8, "BYD": 32.9},           # half-spread bps 09:30-09:31
    # the same study's 24 days in 2025-26 (with all venues + volume data)
    "auction_base_2526": 26_000, "worked_base_2526": 589_000, "worked_base_2526_p10": 341_000,
    "worked_name_2526": {"MGM": 1_510_000, "WYNN": 2_460_000, "RRR": 295_000, "BYD": 643_000},
}


# ---------------------------------------------------------------- walk-the-book maths (pure functions, tested)
def walk_avg_price(px, sz, notional: float, side: str):
    """Average fill price of a marketable order of `notional` dollars. side "buy" lifts asks (cheapest first),
    "sell" hits bids (highest first). px/sz are arrays of price levels and share sizes (levels may be unsorted).
    Returns None if the displayed levels cannot fill the whole order."""
    px, sz = np.asarray(px, dtype="float64"), np.asarray(sz, dtype="float64")
    ok = (sz > 0) & np.isfinite(px) & (px > 0)
    px, sz = px[ok], sz[ok]
    if len(px) == 0:
        return None
    order = np.argsort(px if side == "buy" else -px, kind="stable")
    px, sz = px[order], sz[order]
    cum_usd = np.cumsum(px * sz)
    if cum_usd[-1] < notional:
        return None
    j = int(np.searchsorted(cum_usd, notional))          # first level where the order is complete
    usd_before = cum_usd[j - 1] if j > 0 else 0.0
    shares_before = float(np.sum(sz[:j]))
    shares = shares_before + (notional - usd_before) / px[j]
    return notional / shares


def walk_cost_bps(px, sz, mid: float, notional: float, side: str):
    """Cost in bps of mid of that marketable order (always >= 0 for a normal book); None if it cannot be filled."""
    avg = walk_avg_price(px, sz, notional, side)
    if avg is None:
        return None
    return ((avg / mid - 1.0) if side == "buy" else (1.0 - avg / mid)) * 1e4


def max_notional_within(px, sz, mid: float, cap_bps: float, side: str) -> float:
    """Largest marketable order, in dollars, whose AVERAGE cost stays at or below cap_bps of mid.
    (If the whole displayed book is inside the cap, returns the whole displayed depth.)"""
    px, sz = np.asarray(px, dtype="float64"), np.asarray(sz, dtype="float64")
    ok = (sz > 0) & np.isfinite(px) & (px > 0)
    px, sz = px[ok], sz[ok]
    s = 1.0 if side == "buy" else -1.0
    order = np.argsort(px if side == "buy" else -px, kind="stable")
    px, sz = px[order], sz[order]
    limit = mid * (1.0 + s * cap_bps / 1e4)                 # worst average price we accept
    usd, shares = 0.0, 0.0
    for p, z in zip(px, sz):
        new_avg = (usd + p * z) / (shares + z)
        if s * new_avg <= s * limit:                        # whole level still inside the cap
            usd, shares = usd + p * z, shares + z
            continue
        # only part of this level fits: solve (usd + p*y) / (shares + y) = limit for y
        y = (limit * shares - usd) / (p - limit)
        if y > 0:
            usd += p * y
        break
    return float(usd)


# ---------------------------------------------------------------- one book sample (both venues, one minute)
def analyse_sample(bpx, bsz, apx, asz, venue_of_level):
    """bpx/bsz/apx/asz: flat arrays with the 10 levels of EVERY venue (side by side); venue_of_level: venue index per
    level (same length). Returns a dict of metrics, or None with a reason string if the book is unusable."""
    bok = (bsz > 0) & np.isfinite(bpx) & (bpx > 0)
    aok = (asz > 0) & np.isfinite(apx) & (apx > 0)
    if not bok.any() or not aok.any():
        return None, "empty"
    best_bid, best_ask = bpx[bok].max(), apx[aok].min()
    if best_ask <= best_bid:
        return None, "crossed"
    mid = (best_bid + best_ask) / 2.0
    out = {"hs_bps": (best_ask - best_bid) / 2.0 / mid * 1e4}
    bpx_ok, bsz_ok, apx_ok, asz_ok = bpx[bok], bsz[bok], apx[aok], asz[aok]
    for b in BANDS:
        out[f"bid_d{b}"] = float(np.sum(bpx_ok * bsz_ok, where=bpx_ok >= mid * (1 - b / 1e4)))
        out[f"ask_d{b}"] = float(np.sum(apx_ok * asz_ok, where=apx_ok <= mid * (1 + b / 1e4)))
    # depth within 25 bps held by each venue (both sides), to see where the liquidity sits
    for v, name in enumerate(VENUES):
        vb, va = venue_of_level[bok] == v, venue_of_level[aok] == v
        out[f"d25_{name}"] = float(np.sum(bpx_ok * bsz_ok, where=vb & (bpx_ok >= mid * (1 - 25 / 1e4)))
                                   + np.sum(apx_ok * asz_ok, where=va & (apx_ok <= mid * (1 + 25 / 1e4))))
    # censoring: a venue's 10th (deepest) level is still inside the band -> the depth in that band is a lower bound
    deepest = np.arange(len(bpx)) % 10 == 9
    for b in (10, 25, 50):
        cb = (bok & deepest & (bpx >= mid * (1 - b / 1e4))).any()
        ca = (aok & deepest & (apx <= mid * (1 + b / 1e4))).any()
        out[f"censored_{b}"] = float(cb or ca)
    for n in ORDER_SIZES:
        buy = walk_cost_bps(apx, asz, mid, n, "buy")
        sell = walk_cost_bps(bpx, bsz, mid, n, "sell")
        out[f"cost_{n // 1000}k"] = (buy + sell) / 2.0 if (buy is not None and sell is not None) else np.nan
        out[f"fill_{n // 1000}k"] = 1.0 if (buy is not None and sell is not None) else 0.0
    for cap in (10, 25):
        out[f"cap{cap}_usd"] = min(max_notional_within(apx, asz, mid, cap, "buy"),
                                   max_notional_within(bpx, bsz, mid, cap, "sell"))
    return out, "ok"


# ---------------------------------------------------------------- reading one day-window
def load_levels(date_str: str, window: str, venue: str):
    """Read ONE file. Returns {symbol: (ts_ns, bid_px, bid_sz, ask_px, ask_sz)} with level arrays shaped (n, 10)."""
    path = out_path(date_str, venue, window)
    if not parquet_ok(path):
        return None
    df = pd.read_parquet(path)
    out = {}
    for sym, g in df.groupby("symbol"):
        g = g.sort_values("ts_1s")
        ts = g["ts_1s"].dt.tz_convert("UTC").astype("int64").to_numpy()      # nanoseconds since 1970 (UTC)
        px = lambda side: g[[f"{side}_px_{i:02d}" for i in range(10)]].to_numpy("float64")
        sz = lambda side: g[[f"{side}_sz_{i:02d}" for i in range(10)]].to_numpy("float64")
        out[sym] = (ts, px("bid"), sz("bid"), px("ask"), sz("ask"))
    return out


def window_marks(date_str: str, window: str, close_ny: str) -> np.ndarray:
    """Sampling times (ns, UTC): the last second of each of the 60 minutes of the window (state at the minute's end)."""
    start, _ = day_windows(date_str, close_ny)[window]
    return np.array([(start + pd.Timedelta(minutes=k + 1) - pd.Timedelta(seconds=1)).value for k in range(60)])


def analyse_day_window(date_str: str, window: str, close_ny: str):
    """Load the two venue files one after the other, sample each minute, return rows (one per symbol)."""
    books = {}
    for venue in VENUES:                                   # one file at a time
        books[venue] = load_levels(date_str, window, venue)
    if any(b is None for b in books.values()):
        return []
    marks = window_marks(date_str, window, close_ny)
    rows = []
    for sym in SYMBOLS:
        # book state of each venue at each mark = last 1-second snapshot at or before the mark
        state = []
        for venue in VENUES:
            if sym not in books[venue]:
                state.append(None)
                continue
            ts, bp, bs, ap, asz = books[venue][sym]
            idx = np.searchsorted(ts, marks, side="right") - 1          # -1 = nothing seen yet
            state.append((idx, bp, bs, ap, asz))
        samples, n_crossed, n_empty, edge = [], 0, 0, None
        edge_k = len(marks) - 1 if window == "pm" else 0       # 15:59-16:00 or 09:30-09:31
        venue_of_level = np.repeat(np.arange(len(VENUES)), 10)
        for k in range(len(marks)):
            parts = []
            for st in state:
                if st is None or st[0][k] < 0:
                    parts.append(None)
                else:
                    i = st[0][k]
                    parts.append((st[1][i], st[2][i], st[3][i], st[4][i]))
            # a venue with no state yet simply contributes no levels
            empty = (np.full(10, np.nan), np.zeros(10), np.full(10, np.nan), np.zeros(10))
            parts = [p if p is not None else empty for p in parts]
            bpx = np.concatenate([p[0] for p in parts]); bsz = np.concatenate([p[1] for p in parts])
            apx = np.concatenate([p[2] for p in parts]); asz = np.concatenate([p[3] for p in parts])
            res, why = analyse_sample(bpx, bsz, apx, asz, venue_of_level)
            if res is not None:
                samples.append(res)
                if k == edge_k:
                    edge = res
            elif why == "crossed":
                n_crossed += 1
            else:
                n_empty += 1
        row = {"date": date_str, "symbol": sym, "window": window, "n_samples": len(samples),
               "share_crossed": n_crossed / len(marks), "share_empty": n_empty / len(marks)}
        if samples:
            frame = pd.DataFrame(samples)
            med = frame.median(numeric_only=True)            # median over minutes (NaN costs are ignored)
            for c in frame.columns:
                if c.startswith("fill_") or c.startswith("censored_"):
                    row[("share_" + c) if c.startswith("censored_") else c] = float(frame[c].mean())
                else:
                    row[c] = float(med[c])
        if edge is not None:                                   # the one sample in the minute next to the auction
            row["edge_depth25_both"] = edge["bid_d25"] + edge["ask_d25"]
            row["edge_hs_bps"], row["edge_cost_500k"] = edge["hs_bps"], edge["cost_500k"]
            row["edge_fill_500k"], row["edge_cap25_usd"] = edge["fill_500k"], edge["cap25_usd"]
        rows.append(row)
    return rows


# ---------------------------------------------------------------- tables
HIGHER_BETTER = ["depth5", "depth10", "depth25", "depth50", "fill_100k", "fill_250k", "fill_500k", "fill_1000k",
                 "cap10_usd", "cap25_usd", "n_samples", "edge_depth25_both", "edge_fill_500k", "edge_cap25_usd"]
LOWER_BETTER = ["hs_bps", "cost_100k", "cost_250k", "cost_500k", "cost_1000k", "share_crossed", "edge_hs_bps", "edge_cost_500k"]


def add_side_average(daily: pd.DataFrame) -> pd.DataFrame:
    d = daily.copy()
    for b in BANDS:
        d[f"depth{b}"] = (d[f"bid_d{b}"] + d[f"ask_d{b}"]) / 2.0          # average of the two sides
    return d


def summarise(daily: pd.DataFrame) -> pd.DataFrame:
    """Median day and a bad-tail day (10th percentile when higher is better, 90th when lower is better)."""
    d = add_side_average(daily)
    d["year"] = d["date"].str[:4]
    out = []
    for period, sub in [("all", d), ("2025", d[d.year == "2025"]), ("2026", d[d.year == "2026"])]:
        for (sym, win), g in sub.groupby(["symbol", "window"]):
            row = {"symbol": sym, "window": win, "period": period, "n_days": len(g)}
            for m in HIGHER_BETTER + LOWER_BETTER + ["d25_XNAS", "d25_XNYS", "share_censored_10", "share_censored_25", "share_censored_50"]:
                if m not in g.columns or m == "n_samples":
                    continue
                x = g[m].dropna()
                row[f"{m}_median"] = x.median() if len(x) else np.nan
                if m in HIGHER_BETTER:
                    row[f"{m}_bad10"] = x.quantile(0.10) if len(x) else np.nan
                elif m in LOWER_BETTER:
                    row[f"{m}_bad90"] = x.quantile(0.90) if len(x) else np.nan
            out.append(row)
    return pd.DataFrame(out)


def venue_share_table() -> pd.DataFrame:
    """Share of the consolidated regular-session volume traded on Nasdaq + NYSE, for 2025+ days that have full-day
    1-minute trade bars from the earlier liquidity pull (24 days). Consolidated volume = data/ohlcv_daily.csv."""
    o = pd.read_csv(DATA / "ohlcv_daily.csv", usecols=["date", "ticker", "volume"], parse_dates=["date"])
    o = o[o.ticker.isin(SYMBOLS)]
    o["date"] = o["date"].dt.strftime("%Y-%m-%d")
    rows = []
    base = RAW_DB / "venue_trades"
    for day_dir in sorted(p for p in base.iterdir() if p.is_dir() and p.name >= "2025-01-01"):
        vol = {}
        for v in VENUES:
            f = day_dir / f"{v}_1m.parquet"
            if not f.exists():
                continue
            b = pd.read_parquet(f, columns=["symbol", "minute", "volume"])
            mod = b["minute"].dt.hour * 60 + b["minute"].dt.minute
            b = b[(mod >= 570) & (mod <= 960)]                      # 09:30 .. the 16:00 minute
            for sym, x in b.groupby("symbol")["volume"].sum().items():
                vol.setdefault(sym, {})[v] = float(x)
        for sym in SYMBOLS:
            cons = o[(o.date == day_dir.name) & (o.ticker == sym)]["volume"]
            if sym in vol and len(cons) and cons.iloc[0] > 0:
                rows.append({"date": day_dir.name, "symbol": sym,
                             "xnas_share": vol[sym].get("XNAS", 0.0) / cons.iloc[0],
                             "xnys_share": vol[sym].get("XNYS", 0.0) / cons.iloc[0],
                             "consolidated_volume": cons.iloc[0]})
    t = pd.DataFrame(rows)
    if len(t):
        t["two_venue_share"] = t["xnas_share"] + t["xnys_share"]
    return t


def adv_table() -> pd.DataFrame:
    """Median consolidated daily $ volume per name in the holdout period (yfinance daily file)."""
    o = pd.read_csv(DATA / "ohlcv_daily.csv", usecols=["date", "ticker", "dollar_volume"], parse_dates=["date"])
    o = o[o.ticker.isin(SYMBOLS) & (o.date >= "2025-01-02") & (o.date <= "2026-09-30")]
    return o.groupby("ticker")["dollar_volume"].median().reindex(SYMBOLS)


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


def get(summary, sym, win, metric, stat="median", period="all"):
    r = summary[(summary.symbol == sym) & (summary.window == win) & (summary.period == period)]
    if r.empty:
        return np.nan
    col = f"{metric}_{stat}"
    return float(r.iloc[0][col]) if col in r.columns else np.nan


# ---------------------------------------------------------------- the written report
def write_report(daily: pd.DataFrame, summary: pd.DataFrame, share: pd.DataFrame, adv: pd.Series, n_missing: int) -> None:
    S = lambda sym, win, m, stat="median", period="all": get(summary, sym, win, m, stat, period)
    n_days = daily["date"].nunique()
    first, last = daily["date"].min(), daily["date"].max()
    L = []
    L.append("# Holdout-period liquidity check (2025-01 to 2026-09): how deep was the real order book?\n")
    L.append(f"_Generated by `python -m src.step3d_holdout_liquidity` from the Databento mbp-10 pull in "
             f"`src/step3c_holdout_book_pull.py`. **Liquidity description only (decision D40): no signal, trade or P&L "
             f"was computed for 2025+.** Tables: `results/tables/liquidity_holdout_book.csv` (daily), "
             f"`liquidity_holdout_summary.csv` (median and bad-tail day), `liquidity_holdout_venue_share.csv`._\n")

    L.append("## What was measured\n")
    L.append(f"- {n_days} trading days ({first} to {last}), two windows a day: the first hour (09:30-10:30) and the last hour "
             f"(15:00-16:00; 12:00-13:00 on the three early-close days). {n_missing} day-windows had a missing file and are skipped.\n"
             "- Book = the top 10 price levels of **Nasdaq (XNAS) and NYSE (XNYS) added together**, sampled once a minute "
             "(60 samples per window). Everything is for MGM, WYNN, RRR and BYD.\n"
             "- Spread, depth and the cost of walking the book are defined in the header of `src/step3d_holdout_liquidity.py`. "
             "A typical figure below is the median over the minutes of a day, then the median (or a bad-tail) over days.\n"
             "- This is *resting displayed size*, nothing else. It is a floor for the liquidity, not the total: see the caveats at the end.\n")

    # ---- spreads and depth
    L.append("## 1. Spread and displayed depth (median day; in brackets the bad-tail day = 10th percentile for depth, 90th for spread)\n")
    for win, title in (("pm", "Last hour (15:00-16:00)"), ("am", "First hour (09:30-10:30)")):
        L.append(f"**{title}** - dollars on ONE side of the book (bid or ask, average of the two) within a distance of the mid\n")
        L.append("| name | half-spread bps | within 5 bps | within 10 bps | within 25 bps | within 50 bps | minutes with a crossed 2-venue book |")
        L.append("|---|---|---|---|---|---|---|")
        for sym in SYMBOLS:
            cells = [f"{S(sym, win, 'hs_bps'):.1f} ({S(sym, win, 'hs_bps', 'bad90'):.1f})"]
            for b in BANDS:
                cells.append(f"{_usd(S(sym, win, f'depth{b}'))} ({_usd(S(sym, win, f'depth{b}', 'bad10'))})")
            cells.append(f"{S(sym, win, 'share_crossed') * 100:.1f}%")
            L.append(f"| {sym} ({LISTING[sym]}) | " + " | ".join(cells) + " |")
        L.append("")
    L.append("Each venue shows only 10 price levels per side, so a depth figure is a **lower bound** whenever a venue's 10th level is still inside the band. "
             "Share of last-hour minutes where that holds (10 / 25 / 50 bps band): "
             + "; ".join(f"{s} " + " / ".join(f"{S(s, 'pm', f'share_censored_{b}') * 100:.0f}%" for b in (10, 25, 50)) for s in SYMBOLS) + ".\n")

    # ---- walk the book
    L.append("## 2. Cost of a marketable order that walks the displayed two-venue book (bps of mid; median day; share of minutes the book can fill it)\n")
    for win, title in (("pm", "Last hour (15:00-16:00)"), ("am", "First hour (09:30-10:30)")):
        L.append(f"**{title}**\n")
        L.append("| name | $100k | $250k | $500k | $1M | biggest single order within 10 bps | within 25 bps |")
        L.append("|---|---|---|---|---|---|---|")
        for sym in SYMBOLS:
            cells = []
            for n in ("100k", "250k", "500k", "1000k"):
                c, f = S(sym, win, f"cost_{n}"), S(sym, win, f"fill_{n}")
                cells.append((f"{c:.1f}" if (np.isfinite(c) and f >= 0.5) else "can't fill") + f" ({f * 100:.0f}% fill)")
            cells += [_usd(S(sym, win, "cap10_usd")), _usd(S(sym, win, "cap25_usd"))]
            L.append(f"| {sym} | " + " | ".join(cells) + " |")
        L.append("")
    L.append("'Biggest single order within X bps' = the largest marketable order whose average price is within X bps of mid "
             "(smaller of buy and sell).\n")

    # ---- year split
    L.append("## 3. Did it change between 2025 and 2026? (last hour, one-side depth within 25 bps, and half-spread)\n")
    L.append("| name | 2025 depth | 2026 depth | 2025 half-spread bps | 2026 half-spread bps |")
    L.append("|---|---|---|---|---|")
    for sym in SYMBOLS:
        L.append(f"| {sym} | {_usd(S(sym, 'pm', 'depth25', period='2025'))} | {_usd(S(sym, 'pm', 'depth25', period='2026'))} | "
                 f"{S(sym, 'pm', 'hs_bps', period='2025'):.1f} | {S(sym, 'pm', 'hs_bps', period='2026'):.1f} |")
    L.append("")

    # ---- versus the development study
    L.append("## 4. Compared with the development-period study (`results/liquidity_study.md`)\n")
    L.append("Like for like as far as possible: the study's numbers are single snapshots at 15:59 and in the 09:30-09:31 minute using ALL 15 venue feeds; "
             "the 2025-26 numbers here are the same single minute (the last minute of the pm window / the first minute of the am window, median day) "
             "but with only Nasdaq + NYSE. A lower figure here can therefore just reflect the missing venues.\n")
    L.append("| name | depth within 25 bps at 15:59, both sides: 2018-24 all venues | 2025-26 two venues | "
             "$500k walk at 15:59 (bps): 2018-24 | 2025-26 (fill share) | "
             "half-spread 15:59 (bps): 2018-24 | 2025-26 | half-spread 09:30-09:31 (bps): 2018-24 | 2025-26 |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for sym in SYMBOLS:
        c, f = S(sym, "pm", "edge_cost_500k"), S(sym, "pm", "edge_fill_500k")
        c_txt = f"{c:.1f}" if (np.isfinite(c) and f >= 0.5) else "can't fill"
        L.append(f"| {sym} | {_usd(DEV['depth25_1559'][sym])} | {_usd(S(sym, 'pm', 'edge_depth25_both'))} | {DEV['walk500k_1559'][sym]:.1f} | "
                 f"{c_txt} ({f * 100:.0f}%) | {DEV['hs_1559'][sym]:.1f} | {S(sym, 'pm', 'edge_hs_bps'):.1f} | "
                 f"{DEV['hs_0930'][sym]:.1f} | {S(sym, 'am', 'edge_hs_bps'):.1f} |")
    L.append("")

    # ---- venue share
    L.append("## 5. Share of consolidated volume traded on these two venues\n")
    if len(share):
        ss = share.groupby("symbol")[["xnas_share", "xnys_share", "two_venue_share"]].median().reindex(SYMBOLS)
        nd = share.groupby("symbol")["date"].nunique().reindex(SYMBOLS)
        L.append(f"The order-book pull covers only two hours a day, so a full-day share cannot be built from it. The earlier liquidity pull "
                 f"has full-day Nasdaq and NYSE trade bars for {int(nd.max())} days of 2025-26; against consolidated daily volume "
                 f"(`data/ohlcv_daily.csv`) the median day shows:\n")
        L.append("| name | on Nasdaq | on NYSE | both together |")
        L.append("|---|---|---|---|")
        for sym in SYMBOLS:
            L.append(f"| {sym} | {ss.loc[sym, 'xnas_share'] * 100:.1f}% | {ss.loc[sym, 'xnys_share'] * 100:.1f}% | {ss.loc[sym, 'two_venue_share'] * 100:.1f}% |")
        L.append("\nThe remaining ~35-60% of volume prints on Cboe, Arca, other lit venues and off-exchange (dark pools, wholesalers).\n")
    else:
        L.append("Not available: no full-day venue trade files for 2025+ were found.\n")

    # ---- verdict
    L.append("## 6. Verdict\n")
    SLICE = 0.25     # working a name over the 60 minutes, we take at most 25% of the displayed size within the band each minute

    def worked(win, metric, stat="median"):
        """Per-name size of an order worked over the hour on the displayed book alone (no refills assumed)."""
        return {s: 60 * SLICE * S(s, win, metric, stat) for s in SYMBOLS}

    def base_of(d):
        k = min(d, key=lambda s: d[s])
        return k, d[k] / 0.5                    # two names per side: each carries half of the side's notional

    w10, w10b = worked("pm", "depth10"), worked("pm", "depth10", "bad10")
    w25, w25b = worked("pm", "depth25"), worked("pm", "depth25", "bad10")
    a25, a25b = worked("am", "depth25"), worked("am", "depth25", "bad10")
    cap25 = {s: S(s, "pm", "cap25_usd") for s in SYMBOLS}
    cap25b = {s: S(s, "pm", "cap25_usd", "bad10") for s in SYMBOLS}
    (k10, b10), (k10b, b10b) = base_of(w10), base_of(w10b)
    (k25, b25), (k25b, b25b) = base_of(w25), base_of(w25b)
    (ka, ba), (kab, bab) = base_of(a25), base_of(a25b)
    (kc, bc), (kcb, bcb) = base_of(cap25), base_of(cap25b)
    spread_am_rrr = S("RRR", "am", "hs_bps")
    L.append("**How to read 'base size per side'.** A trade has two names per side, each carrying half of the side's notional, so the base per side "
             "is the smallest name's capacity divided by 0.5.\n")
    L.append("**Four ways to turn the displayed book into a size** (per name, median day; bad-tail day in brackets):\n")
    L.append("| method | MGM | WYNN | RRR | BYD | base per side (binding name) |")
    L.append("|---|---|---|---|---|---|")

    def row(title, d, db, k, bb, bbad):
        L.append(f"| {title} | " + " | ".join(f"{_usd(d[s])} ({_usd(db[s])})" for s in SYMBOLS)
                 + f" | **{_usd(bb)}** ({k}); bad-tail {_usd(bbad)} |")

    row("A. ONE marketable order, last hour, average cost <= 25 bps", cap25, cap25b, kc, bc, bcb)
    row("B. worked over the last hour, 25% of displayed size within 10 bps each minute", w10, w10b, k10, b10, b10b)
    row("C. worked over the last hour, 25% of displayed size within 25 bps each minute", w25, w25b, k25, b25, b25b)
    row("D. worked over the FIRST hour, 25% of displayed size within 25 bps each minute", a25, a25b, ka, ba, bab)
    L.append("")
    L.append("Methods B-D assume nothing refills during the hour (a floor) and use only two venues. Method B is the conservative one "
             "(average cost within 10 bps of mid, roughly what the development study found for $500k-$1M orders in a liquid name). Each venue shows only 10 levels, "
             "so a figure is a floor wherever the censoring shares in section 1 are high.\n")
    L.append(f"**Volume participation (the development study).** Working each leg against 10% of that hour's consolidated volume gave "
             f"{_usd(DEV['worked_base'])} base per side on the 2018-24 median day (binding name RRR) and, on the study's own 24 days in 2025-26, "
             f"{_usd(DEV['worked_base_2526'])} (bad-tail {_usd(DEV['worked_base_2526_p10'])}). Through the auctions only: {_usd(DEV['auction_base'])} "
             f"(2025-26 days: {_usd(DEV['auction_base_2526'])}). Median consolidated $ volume per day in the holdout period: "
             + ", ".join(f"{s} {_usd(adv[s])}" for s in SYMBOLS) + ".\n")
    ref = DEV["worked_base_2526"]
    if b10 > 1.25 * ref:
        head = (f"**Yes, modestly: the 2025-26 order book would support more than the study's {_usd(ref)} base per side**: method B gives {_usd(b10)} "
                f"(binding {k10}).")
    elif b10 >= 0.75 * ref:
        head = (f"**No - the 2025-26 order book does not support a bigger trade size than the study found; it confirms it.** The displayed two-venue book worked "
                f"over the last hour (method B) supports about {_usd(b10)} base per side, the same order of magnitude as the study's {_usd(ref)} "
                f"from volume participation. {k10} is the binding name.")
    else:
        head = (f"**No - the 2025-26 order book does not support a bigger trade size than the study found.** The displayed two-venue book worked over the last "
                f"hour (method B) supports only about {_usd(b10)} base per side, below the study's {_usd(ref)} from volume participation. {k10} is the binding name.")
    L.append(head + "\n")
    L.append(f"**Why not more, in plain words.** (1) In one marketable order the book gives only about {_usd(bc)} base per side (method A, {kc} binding); "
             f"larger sizes have to be worked over time. (2) RRR is thin: its first-hour half-spread is about {spread_am_rrr:.0f} bps, "
             f"so entering RRR in the first hour costs more than 10 bps just to cross the spread. (3) The first hour is thinner than the last "
             f"(method D {_usd(ba)} base per side with {ka} binding, versus method C {_usd(b25)}), so the last hour and the closing auction are where size can be done.\n")
    L.append(f"**Realistic maximum base size per side.** Central case: about **{_usd(DEV['worked_base_2526_p10'])} on a thin day and {_usd(ref)} on a normal day** "
             f"when each leg is worked over the day's first and last hour at 10% of that hour's volume (the participation limit; the last-hour book cross-check gives "
             f"{_usd(b10b)} thin day / {_usd(b10)} normal day). Conservative case, using only what the book displays: the FIRST hour is the weak side "
             f"(method D: {_usd(ba)} on a normal day, {_usd(bab)} on a thin day, {ka} binding), so a base above roughly {_usd(ba)} relies on volume that arrives "
             f"while we work the order, not on displayed size. If the entry must fill at the opening auction and the exit at the closing auction (as the backtest assumes), "
             f"the limit is far lower, about **{_usd(DEV['auction_base_2526'])}** per side (10% of each cross). {k10} is the binding name in every version; "
             f"MGM and WYNN could carry several times more. A bigger base would need a higher cost per trade, a smaller RRR weight in the hedge, "
             f"or entry and exit spread over more than one hour. These are our own risk limits, not market rules.\n")

    L.append("## 7. Caveats (read before quoting any number)\n")
    L.append("- **Two venues understate total liquidity.** Nasdaq and NYSE together show only part of the displayed book (Arca, four Cboe venues, MEMX, IEX and others "
             "are not here), and off-exchange trading is another ~35-40% of volume that never appears in a displayed book. So the depth and the 'biggest single order' "
             "numbers are floors.\n"
             "- **Resting depth is not the limit anyway.** Orders are worked over time and the book refills; the practical limit is the share of volume we dare to take "
             "(participation), which is why the 10%-of-hourly-volume numbers above are the realistic ceiling.\n"
             "- **No auction data here.** The opening and closing crosses are where the backtest fills; their size is in section 1.5 of `results/liquidity_study.md`.\n"
             "- Sampling: end of each minute from 1-second snapshots; a minute before a venue's first message of the window has no state for that venue. "
             "Minutes where the two venues cross each other (a stale quote on one) are skipped.\n"
             "- A two-venue mid can sit away from the true all-venue NBBO mid, so the half-spread here is an upper bound on the true quoted spread.\n"
             "- Description of today's market only. Nothing here was used to select, tune or evaluate any strategy (D40).\n")
    REPORT_MD.write_text("\n".join(L), encoding="utf-8")


# ---------------------------------------------------------------- main
def main():
    sessions = session_table()
    rows, n_missing = [], 0
    for r in sessions.itertuples(index=False):
        for window in ("am", "pm"):
            got = analyse_day_window(r.date, window, r.close_ny)       # reads 2 small files, then frees them
            if not got:
                n_missing += 1
            rows += got
        if len(rows) and (len(rows) // 8) % 50 == 0:
            print(f"{r.date}: {len(rows)} rows", flush=True)
    daily = pd.DataFrame(rows)
    TABLES.mkdir(parents=True, exist_ok=True)
    daily.to_csv(BOOK_CSV, index=False)
    summary = summarise(daily)
    summary.to_csv(SUMMARY_CSV, index=False)
    share = venue_share_table()
    share.to_csv(SHARE_CSV, index=False)
    write_report(daily, summary, share, adv_table(), n_missing)
    print(f"wrote {BOOK_CSV.name} ({len(daily)} rows), {SUMMARY_CSV.name}, {SHARE_CSV.name}, {REPORT_MD.name}; "
          f"missing day-windows: {n_missing}")


if __name__ == "__main__":
    main()
