"""Trading cost model for the intraday ("mft") study.  Owner: job mft_data (point-in-time fix: job costs_pit).

cost_bps(stock, ts, usd, hour_usd_volume) = fee + half-spread + market impact, in basis points of the traded $:

    fee          1 bp
    half-spread  by stock and half hour of the session (13 buckets 09:30, 10:00, ... 15:30)
    impact       0.7 * sigma_daily_20 * sqrt(|usd| / hour_usd_volume) * 1e4

sigma_daily_20 is known before the day opens (data.sigma_daily_20); hour_usd_volume is the trailing-5-session $
volume of the clock hour being traded (data.hour_usd_volume_now), so the whole cost is past-only.
It is a cost PER SIDE (one entry or one exit order) and is NaN when hour_usd_volume is missing or not positive,
so an unpriceable order is never silently free.

Where the half-spreads come from  (POINT IN TIME since the costs_pit fix)
------------------------------------------------------------------------
2025-26 dates:  results/tables/liquidity_fullday_profile.csv (median half-spread per half hour over the days
    of the full-day order-book pull; Nasdaq + NYSE books added together, a lit-venue upper bound of the true
    all-venue spread).  If that file is absent or lacks a stock, the first-hour and last-hour medians of
    results/tables/liquidity_holdout_summary.csv (all 437 days) are used instead and the half-spread is
    INTERPOLATED between them (geometric in time, flat outside); half_spread_table() says which source each
    row used and `python -m src.mft.costs` prints how close that fallback is to the full-day profile.
2018-2024 dates:  built ONLY from the 2018-2024 liquidity-study sample days (results/tables/liquidity_daily_detail.csv,
    115 days per stock, all-venue NBBO quoted half-spread), and for a date ONLY from the sample days strictly before
    it (expanding median).  Per sample day the study measured two things we can place on the clock: the average over
    the first hour (09:30-10:30, anchor at the middle of buckets 0-1) and the 15:59-16:00 minute (anchor at the last
    bucket).  The 13 buckets are the geometric (log-linear in time) interpolation between the two expanding medians,
    flat outside the anchors.  Before the first sample day (2018-05-01 .. 2018-05-31) the first sample day's values are
    used and the date is flagged (pit_info(...)["fallback"]).  The 2025-26 book profile and the dev/2025-26 ratios of
    liquidity_study.md are NEVER used for a 2018-2024 date (they were before the fix: decision D40).
Caveats: (1) with only two anchors the mid-day shape is an interpolation (the report prints how far the same method is from the
    2025-26 full-day profile); (2) the 15:59 minute is the tightest minute of the day, so the last
    buckets are a little low; the first hour includes the wide opening minutes, so the 10:00-10:30 bucket is a little
    high; (3) in 2018 only a handful of sample days exist (a median of 1-5 days).

Fees: 1 bp is the contract's round number; exchange fees/rebates were not observed (liquidity_fullday_check.md s.0).
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

from . import data

# ---------------------------------------------------------------- constants
FEE_BPS = 1.0
IMPACT_COEF = 0.7
SIGMA_FALLBACK = 0.025            # daily vol used only while sigma_daily_20 is NaN (2018-05-01 .. 2018-05-15)
N_BUCKETS = 13                    # half hours 09:30 .. 15:30
BUCKET_START = [f"{(570 + 30 * b) // 60:02d}:{(570 + 30 * b) % 60:02d}" for b in range(N_BUCKETS)]
FIRST_HOUR_X = 0.5                # the first-hour average sits between bucket 0 and bucket 1
LAST_X = float(N_BUCKETS - 1)     # the 15:59 minute sits in the last bucket
TABLES = data.TABLES
HOLDOUT_START_ORD = data.HOLDOUT_START_ORD
_MEM: dict = {}


# ---------------------------------------------------------------- 2025-26 half-spread table
def _profile_fullday() -> dict[str, np.ndarray]:
    """{stock: 13 median half-spreads (bps)} from the full-day order-book profile, only for complete stocks."""
    f = TABLES / "liquidity_fullday_profile.csv"
    if not f.exists():
        return {}
    p = pd.read_csv(f)
    out = {}
    for s in data.STOCKS:
        q = p[p["symbol"] == s].sort_values("bucket")
        if len(q) == N_BUCKETS and (q["bucket"].to_numpy() == np.arange(N_BUCKETS)).all() and q["hs_bps_median"].notna().all():
            out[s] = q["hs_bps_median"].to_numpy("float64")
    return out


def _profile_first_last() -> dict[str, np.ndarray]:
    """{stock: 13 half-spreads} interpolated between the first-hour (centre = between buckets 0 and 1) and the
    last-hour (centre = between buckets 11 and 12) medians of the 437-day holdout book pull; geometric in time.
    2025-26 data only: used for 2025-26 dates when the full-day profile lacks a stock, and as a report check."""
    q = pd.read_csv(TABLES / "liquidity_holdout_summary.csv")
    q = q[q["period"] == "all"].set_index(["symbol", "window"])["hs_bps_median"]
    x = np.arange(N_BUCKETS, dtype=float)
    out = {}
    for s in data.STOCKS:
        am, pm = float(q[(s, "am")]), float(q[(s, "pm")])
        w = np.clip((x - 0.5) / 11.0, 0.0, 1.0)
        out[s] = np.exp(np.log(am) + w * (np.log(pm) - np.log(am)))
    return out


def _post_arrays() -> dict[str, tuple[str, np.ndarray]]:
    """{stock: (source, 13 half-spreads)} used for 2025-26 dates."""
    if "post" not in _MEM:
        full, edge = _profile_fullday(), _profile_first_last()
        _MEM["post"] = {s: (("fullday_profile", full[s]) if s in full else ("first_last_hour_interpolated", edge[s]))
                        for s in data.STOCKS}
    return _MEM["post"]


# ---------------------------------------------------------------- 2018-2024: point-in-time curves
def _dev_samples() -> dict[str, pd.DataFrame]:
    """{stock: frame(ord, fh, close)} one row per 2018-2024 liquidity-study sample day, sorted by date.
    fh = all-venue quoted half-spread averaged over 09:30-10:30 (bps), close = same at 15:59-16:00 (bps)."""
    q = pd.read_csv(TABLES / "liquidity_daily_detail.csv", usecols=["date", "symbol", "period", "qhs_fh_bps", "qhs_close_bps"])
    q = q[q["period"] == "dev"].dropna(subset=["qhs_fh_bps", "qhs_close_bps"])
    q = q[(q["qhs_fh_bps"] > 0) & (q["qhs_close_bps"] > 0)]
    q["ord"] = (pd.to_datetime(q["date"]) - data.EPOCH).dt.days.astype("int64")
    out = {}
    for s in data.STOCKS:
        g = q[q["symbol"] == s].sort_values("ord")
        if g.empty:
            raise ValueError(f"no 2018-2024 liquidity-study sample days for {s} in liquidity_daily_detail.csv")
        out[s] = pd.DataFrame({"ord": g["ord"].to_numpy(), "fh": g["qhs_fh_bps"].to_numpy("float64"),
                               "close": g["qhs_close_bps"].to_numpy("float64")})
    return out


def _build_pit(samples: dict[str, pd.DataFrame]) -> dict[str, dict]:
    """{stock: {ords, fh, close, curves}}: curves[k] (13 bps) built from the FIRST k+1 sample days only (expanding
    median of fh and of close, then geometric interpolation).  Pure function of its input, so it can be tested with
    altered samples."""
    x = np.arange(N_BUCKETS, dtype=float)
    w = np.clip((x - FIRST_HOUR_X) / (LAST_X - FIRST_HOUR_X), 0.0, 1.0)
    out = {}
    for s, g in samples.items():
        fh_v, cl_v = g["fh"].to_numpy("float64"), g["close"].to_numpy("float64")
        n = len(g)
        fh = np.array([np.median(fh_v[:k]) for k in range(1, n + 1)])
        cl = np.array([np.median(cl_v[:k]) for k in range(1, n + 1)])
        curves = np.exp(np.log(fh)[:, None] + w[None, :] * (np.log(cl) - np.log(fh))[:, None])
        out[s] = {"ords": g["ord"].to_numpy("int64"), "fh": fh, "close": cl, "curves": curves}
    return out


def _dev_pit() -> dict[str, dict]:
    if "pit" not in _MEM:
        _MEM["pit"] = _build_pit(_dev_samples())
    return _MEM["pit"]


def _dev_index(stock: str, day_ords, pit=None):
    """(row of curves to use, fallback flag) per day number: row = (number of sample days strictly before the day) - 1,
    but at least the first row; fallback = no sample day before the day."""
    p = (pit or _dev_pit())[stock]
    n = np.searchsorted(p["ords"], np.asarray(day_ords, dtype="int64"), side="left")
    return np.maximum(n, 1) - 1, n == 0


def pit_info(stock: str, date) -> dict:
    """What the 2018-2024 curve of `date` was built from: {'n_days', 'fh_bps', 'close_bps', 'fallback'}.
    n_days = sample days strictly before the date (0 -> fallback: the first sample day's values are used)."""
    p = _dev_pit()[stock]
    day = data._day_ord(date)
    i, fb = _dev_index(stock, [day])
    n = int(np.searchsorted(p["ords"], day, side="left"))
    return {"n_days": n, "fh_bps": float(p["fh"][i[0]]), "close_bps": float(p["close"][i[0]]), "fallback": bool(fb[0])}


def half_spread_asof(stock: str, date) -> np.ndarray:
    """The 13 half-spreads (bps) a trade on `date` pays: the point-in-time 2018-2024 curve before 2025-01-01, the
    2025-26 profile from then on."""
    day = data._day_ord(date)
    if day >= HOLDOUT_START_ORD:
        return _post_array(stock).copy()
    return _dev_pit()[stock]["curves"][_dev_index(stock, [day])[0][0]].copy()


def _post_array(stock: str) -> np.ndarray:
    post = _post_arrays()
    if stock not in post:
        raise ValueError(f"no cost model for {stock!r}: half-spreads exist only for {list(data.STOCKS)}")
    return post[stock][1]


def dev_ratios() -> pd.DataFrame:
    """DIAGNOSTIC ONLY (no longer used by the cost model): per stock the quoted half-spread, all-venue, at the open
    minute and at 15:59, 2018-2024 vs 2025-26, and the ratio dev / 2025-26 (results/liquidity_study.md).  Both columns
    use the whole development period and 2025-26, so they may not feed a 2018-2024 cost."""
    q = pd.read_csv(TABLES / "liquidity_quoted_spread.csv")
    dev = q[q["group_type"] == "all_dev"].set_index("symbol")
    post = q[q["group_type"] == "post_dev"].set_index("symbol")
    t = pd.DataFrame({"dev_open": dev["qhs_open_bps_median"], "post_open": post["qhs_open_bps_median"],
                      "dev_close": dev["qhs_close_bps_median"], "post_close": post["qhs_close_bps_median"],
                      "post_days": post["n_days"], "dev_days": dev["n_days"]}).loc[list(data.STOCKS)]
    t["ratio_open"] = t["dev_open"] / t["post_open"]
    t["ratio_close"] = t["dev_close"] / t["post_close"]
    if t[["ratio_open", "ratio_close"]].isna().any().any():
        raise ValueError(f"dev/2025-26 spread ratios missing:\n{t}")
    return t


def half_spread_table() -> pd.DataFrame:
    """Long table: stock, bucket, start, source, hs_2025_26, ratio_dev, hs_dev (bps), dev_n_days.
    hs_dev is the 2018-2024 curve as of the END of the development period (all 2018-2024 sample days): the value a
    2024-12-31 trade pays, kept for display and for callers of the old table.  Earlier dates pay their own
    point-in-time curve (half_spread_asof); ratio_dev = hs_dev / hs_2025_26 is display only."""
    if "table" in _MEM:
        return _MEM["table"].copy()
    pit, post = _dev_pit(), _post_arrays()
    rows = []
    for s in data.STOCKS:
        src, hs = post[s]
        dev = pit[s]["curves"][-1]
        for b in range(N_BUCKETS):
            rows.append({"stock": s, "bucket": b, "start": BUCKET_START[b], "source": src, "hs_2025_26": hs[b],
                         "ratio_dev": dev[b] / hs[b], "hs_dev": dev[b], "dev_n_days": len(pit[s]["ords"])})
    t = pd.DataFrame(rows)
    _MEM["table"] = t
    return t.copy()


def bucket_of(minute_of_day: int) -> int:
    """Half-hour bucket 0..12 of a minute of the day (before 09:30 -> 0, from 15:30 on -> 12)."""
    return int(min(max((minute_of_day - 570) // 30, 0), N_BUCKETS - 1))


def half_spread_bps(stock: str, ts) -> float:
    """Half-spread (bps of price) for `stock` in the half hour of ts: the point-in-time 2018-2024 curve (only sample
    days before ts's date) before 2025-01-01, the 2025-26 profile from then on."""
    day, mod = data.ny_parts(ts)
    b = bucket_of(mod)
    if day >= HOLDOUT_START_ORD:
        return float(_post_array(stock)[b])
    return float(_dev_pit()[stock]["curves"][_dev_index(stock, [day])[0][0], b])


# ---------------------------------------------------------------- the cost function
def cost_parts(stock: str, ts, usd: float, hour_usd_volume: float) -> tuple[float, float, float]:
    """(fee, half_spread, impact) in bps.  Impact is NaN if hour_usd_volume is NaN or not positive."""
    day, mod = data.ny_parts(ts)
    b = bucket_of(mod)
    if day >= HOLDOUT_START_ORD:
        half = float(_post_array(stock)[b])
    else:
        half = float(_dev_pit()[stock]["curves"][_dev_index(stock, [day])[0][0], b])
    sigma = data.sigma_at_day(stock, day)
    if not np.isfinite(sigma):
        sigma = SIGMA_FALLBACK
    v = float(hour_usd_volume)
    impact = IMPACT_COEF * sigma * np.sqrt(abs(float(usd)) / v) * 1e4 if (np.isfinite(v) and v > 0) else float("nan")
    return FEE_BPS, half, float(impact)


def cost_bps(stock: str, ts, usd: float, hour_usd_volume: float) -> float:
    """Cost of trading |usd| dollars of `stock` at time ts when the clock hour trades hour_usd_volume dollars:
    fee 1 + half-spread(stock, half hour of ts) + 0.7 * sigma_daily_20 * sqrt(|usd| / hour_usd_volume) * 1e4 (bps)."""
    return float(sum(cost_parts(stock, ts, usd, hour_usd_volume)))


def cost_bps_array(stock: str, ts, usd, hour_usd_volume) -> np.ndarray:
    """Vectorised cost_bps: ts a DatetimeIndex (tz-aware or New York wall clock), usd and hour_usd_volume arrays."""
    ts = pd.DatetimeIndex(ts)
    local = ts.tz_convert(data.NY).tz_localize(None) if ts.tz is not None else ts
    mod = local.hour * 60 + local.minute
    b = np.clip((np.asarray(mod) - 570) // 30, 0, N_BUCKETS - 1)
    post = _post_array(stock)
    curves = _dev_pit()[stock]["curves"]
    day = (local.normalize() - data.EPOCH).days.to_numpy()
    dev_half = curves[_dev_index(stock, day)[0], b]
    half = np.where(day >= HOLDOUT_START_ORD, post[b], dev_half)
    sig = sigma_array(stock, day)
    v = np.asarray(hour_usd_volume, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        impact = np.where(v > 0, IMPACT_COEF * sig * np.sqrt(np.abs(np.asarray(usd, dtype=float)) / v) * 1e4, np.nan)
    return FEE_BPS + half + impact


def sigma_array(stock: str, day_ords) -> np.ndarray:
    """sigma_daily_20 for many day numbers (NaN replaced by SIGMA_FALLBACK, as in cost_bps)."""
    v = data.sigma_at_days(stock, day_ords)
    return np.where(np.isfinite(v), v, SIGMA_FALLBACK)


# ---------------------------------------------------------------- report
def cost_by_year(usd: float = 100_000.0) -> pd.DataFrame:
    """Average cost per side (bps) of a `usd` order by year: mean over all full sessions, the 12 half-hour slots
    10:00 .. 15:30 (the bot's window) and the four stocks (equal weights); columns fee, half, impact, total."""
    sess = data.sessions()
    sess = sess[~sess["early_close"]]["date"]
    rows = []
    for s in data.STOCKS:
        hv = data.hour_volume_frame(s).reindex(sess).to_numpy()
        for m in range(600, 600 + 30 * 12, 30):
            ts = pd.DatetimeIndex(sess + pd.Timedelta(minutes=m))
            n = np.full(len(ts), float(usd))
            tot = cost_bps_array(s, ts, n, hv[:, m // 60 - 9])
            fh = cost_bps_array(s, ts, n, np.full(len(ts), 1e30))            # fee + half-spread only (impact ~ 0)
            rows.append(pd.DataFrame({"year": ts.year, "fee": FEE_BPS, "half": fh - FEE_BPS, "impact": tot - fh, "total": tot}))
    return pd.concat(rows).groupby("year").mean().round(2)


def report():
    """Build the text report; returns (text, example-cost table, half-spread table)."""
    t = half_spread_table()
    out = ["== mft.costs report (point in time) ==", "",
           "half-spread (bps) by stock and half hour: 2025-26 level / 2018-2024 level as of 2025-01-01 (the final expanding median)"]
    wide = t.pivot(index="start", columns="stock", values="hs_2025_26")[list(data.STOCKS)]
    wide_d = t.pivot(index="start", columns="stock", values="hs_dev")[list(data.STOCKS)]
    out.append("  start   " + "   ".join(f"{s:>12s}" for s in data.STOCKS))
    for st in BUCKET_START:
        out.append(f"  {st}   " + "   ".join(f"{wide.loc[st, s]:5.1f} /{wide_d.loc[st, s]:5.1f}" for s in data.STOCKS))
    src = _post_arrays()
    out += ["", "2025-26 source per stock: " + ", ".join(f"{s}={src[s][0]}" for s in data.STOCKS), ""]
    out.append("point-in-time 2018-2024 anchors: first-hour / 15:59 half-spread (bps) and the number of sample days before the date")
    out.append("  date          " + "   ".join(f"{s:>22s}" for s in data.STOCKS))
    for d in ("2018-05-01", "2018-07-02", "2019-01-02", "2020-01-02", "2022-01-03", "2024-01-02", "2024-12-31"):
        out.append(f"  {d}   " + "   ".join(
            f"{(i := pit_info(s, d))['fh_bps']:5.1f}/{i['close_bps']:4.1f} n={i['n_days']:3d}{'*' if i['fallback'] else ' '}"
            for s in data.STOCKS))
    out.append("  (* = no sample day before the date: the first sample day's values are used)")
    out += ["", "diagnostic only, not used by the model: dev / 2025-26 all-venue quoted ratios (liquidity_quoted_spread.csv):",
            dev_ratios().round(3).to_string(), ""]
    # sanity 1: dev curve vs the study's own all-venue dev numbers (as of the end of 2024)
    q = pd.read_csv(TABLES / "liquidity_quoted_spread.csv")
    dv = q[q["group_type"] == "all_dev"].set_index("symbol")
    out.append("check vs the all-venue development study (whole-period medians; first-hour mean is of buckets 0-1, the study's is 09:30-10:30):")
    for s in data.STOCKS:
        g = t[t.stock == s].set_index("bucket")["hs_dev"]
        out.append(f"  {s:4s} first hour (buckets 0-1) model {g[[0, 1]].mean():5.1f}  study {dv.loc[s, 'qhs_fh_bps_median']:5.1f}"
                   f"   |  last bucket model {g[12]:4.1f}  study 15:59 {dv.loc[s, 'qhs_close_bps_median']:4.1f}")
    # sanity 2: how good is the two-anchor SHAPE?  Same method on the 24 post-dev sample days vs the 2-venue full-day profile
    full = _profile_fullday()
    det = pd.read_csv(TABLES / "liquidity_daily_detail.csv", usecols=["symbol", "period", "qhs_fh_bps", "qhs_close_bps"])
    det = det[det["period"] == "post_dev"]
    x = np.arange(N_BUCKETS, dtype=float)
    w = np.clip((x - FIRST_HOUR_X) / (LAST_X - FIRST_HOUR_X), 0.0, 1.0)
    out += ["", "shape check on 2025-26 (diagnostic): the two-anchor method with the 24 post-dev sample days vs the 2-venue full-day profile.",
            "  level = mean signed % gap of the 13 buckets (all-venue sample days vs a 2-venue book on other days: not like for like);",
            "  shape = mean abs % gap after both curves are scaled to the same geometric mean (the part the interpolation itself gets wrong):"]
    for s in data.STOCKS:
        if s in full:
            g = det[det["symbol"] == s]
            fh, cl = g["qhs_fh_bps"].median(), g["qhs_close_bps"].median()
            m = np.exp(np.log(fh) + w * (np.log(cl) - np.log(fh)))
            lvl = np.exp(np.mean(np.log(m)) - np.mean(np.log(full[s])))
            out.append(f"  {s:4s} level {np.mean(m / full[s] - 1) * 100:+6.1f}%   shape {np.mean(np.abs(m / lvl / full[s] - 1)) * 100:5.1f}%"
                       f"   (largest bucket miss {np.max(np.abs(m / lvl / full[s] - 1)) * 100:.0f}%)")
    # examples
    ex = []
    for ts in (pd.Timestamp("2019-06-12 11:00", tz=data.NY), pd.Timestamp("2024-06-12 11:00", tz=data.NY),
               pd.Timestamp("2026-03-10 11:00", tz=data.NY)):
        for s in data.STOCKS:
            v = data.hour_usd_volume_now(s, ts)
            for usd in (25_000, 100_000):
                f, h, im = cost_parts(s, ts, usd, v)
                ex.append({"ts": ts, "stock": s, "usd": usd, "hour_usd_volume": v, "participation": usd / v,
                           "fee": f, "half_spread": h, "impact": im, "total_bps": f + h + im})
    ex = pd.DataFrame(ex)
    out += ["", "example costs (bps per side), order placed at 11:00 ET:", ex.assign(
        hour_usd_volume=ex.hour_usd_volume.round(-3), participation=ex.participation.round(4),
        fee=ex.fee.round(2), half_spread=ex.half_spread.round(2), impact=ex.impact.round(2),
        total_bps=ex.total_bps.round(2)).to_string(index=False)]
    out += ["", "average cost per side of a $100,000 order by year (all full sessions x 10:00-15:30 half-hour slots x 4 stocks), bps:",
            cost_by_year().to_string()]
    # sanity 3: vectorised == scalar
    rng = np.random.default_rng(0)
    idx = pd.DatetimeIndex(pd.Timestamp("2019-01-02 09:35", tz=data.NY) + pd.to_timedelta(rng.integers(0, 7 * 365 * 24 * 60, 200), unit="min")).sort_values()
    idx = idx[(idx.hour * 60 + idx.minute >= 570) & (idx.hour * 60 + idx.minute < 960) & (idx.dayofweek < 5)]
    usd, vol = rng.uniform(1e4, 3e5, len(idx)), rng.uniform(1e6, 2e7, len(idx))
    worst = max(np.max(np.abs(cost_bps_array(s, idx, usd, vol) - np.array([cost_bps(s, t, u, v) for t, u, v in zip(idx, usd, vol)])))
                for s in data.STOCKS)
    out += ["", f"vectorised vs scalar cost_bps on {len(idx)} random timestamps x 4 stocks: max abs difference {worst:.2e} bps"]
    return "\n".join(out), ex, t


def main(argv=None) -> int:
    argparse.ArgumentParser(description=__doc__.split("\n")[0]).parse_args(argv)
    text, ex, t = report()
    print(text)
    data.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    t.to_csv(data.CACHE_DIR / "half_spread_by_halfhour.csv", index=False)
    ex.to_csv(data.CACHE_DIR / "cost_examples.csv", index=False)
    (data.CACHE_DIR / "costs_summary.txt").write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
