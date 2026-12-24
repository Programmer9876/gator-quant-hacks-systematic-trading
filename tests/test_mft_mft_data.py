"""
Independent verifier tests for contract C4 (src/mft/data.py and src/mft/costs.py, job mft_data).

Focus: (1) time zones and the regular-session filter;
       (2) every rolling feature is past-only (uses sessions strictly before the date of ts);
       (3) cost_bps is exactly the C4 formula (fee 1 + half-spread by half hour + 0.7*sigma*sqrt(usd/hour$)*1e4);
       (4) the cache in sandbox/mft/data/ is fresh and equals a recomputation from the raw files.
Reference values are recomputed here from the RAW minute files (data/raw/databento/ohlcv-1m, read-only), the frozen
NYSE calendar (src.lib.calendar) and the results/tables CSVs, not from the builder's helpers.  The point-in-time venue
share and the point-in-time 2018-2024 half-spread are brute-forced from the sample-day table too (expanding medians, for the
half-spread expanding means, of the days strictly before each session); no builder number is reused.

Run:  python -m pytest tests/test_mft_mft_data.py -q
"""
import src  # noqa: F401  (always first: memory cap)

import numpy as np
import pandas as pd
import pytest

from src.config import ROOT
from src.lib.calendar import trading_days

from src.mft import costs, data

NY = "America/New_York"
RAW = ROOT / "data" / "raw" / "databento" / "ohlcv-1m"
TABLES = ROOT / "results" / "tables"
STOCKS = ("MGM", "WYNN", "RRR", "BYD")
KNOWN_EARLY = set(pd.to_datetime(data.KNOWN_EARLY_CLOSES))
HOLDOUT = pd.Timestamp("2025-01-01")


# ------------------------------------------------------------------ independent reference built from the raw files
@pytest.fixture(scope="module")
def raw():
    """{stock: rth bars with NY date and minute of day}, early-close extended bars (>= 13:00) removed."""
    out = {}
    for s in STOCKS:
        df = pd.read_parquet(RAW / f"{s}.parquet", columns=["ts", "close", "volume", "rth"])
        df = df[df["rth"]].drop(columns="rth")
        df["date"] = df["ts"].dt.tz_localize(None).dt.normalize()
        df["mod"] = df["ts"].dt.hour * 60 + df["ts"].dt.minute
        df = df[~(df["date"].isin(KNOWN_EARLY) & (df["mod"] >= 780))]
        df["usd"] = df["close"] * df["volume"].astype(float)
        out[s] = df.reset_index(drop=True)
    return out


@pytest.fixture(scope="module")
def cal():
    """NYSE sessions of the data span (frozen calendar)."""
    return pd.DatetimeIndex(trading_days("2018-05-01", "2026-09-29"))


_DETAIL = {}


def _detail():
    """The liquidity-study sample-day table (raw CSV), read once."""
    if "d" not in _DETAIL:
        d = pd.read_csv(TABLES / "liquidity_daily_detail.csv")
        d["date"] = pd.to_datetime(d["date"])
        _DETAIL["d"] = d
    return _DETAIL["d"]


def ref_share_pit(raw, stock, day):
    """Brute force POINT-IN-TIME venue share for the session `day` (a Timestamp, NY date).  Observations: the study's
    sample days of `stock` that are not early closes and have a closing-cross fraction; share = our summed bar volume
    (from the raw file) / (yfinance volume * (1 - cross fraction)).  A 2018-2024 session uses the median of the 'dev'
    observations strictly BEFORE it (none yet: the first dev observation); a 2025-26 session uses the median of the
    'post_dev' observations strictly before it (none yet: the median of all 'dev' observations)."""
    det = _detail()
    x = det[(det["symbol"] == stock) & ~det["date"].isin(KNOWN_EARLY)].dropna(subset=["close_cross_frac_of_day"])
    bars = raw[stock].groupby("date")["volume"].sum().astype(float)
    x = x[x["date"].isin(bars.index)].sort_values("date")
    share = pd.Series(bars.reindex(x["date"]).to_numpy() / (x["yf_volume"].to_numpy() * (1.0 - x["close_cross_frac_of_day"].to_numpy())),
                      index=x["date"].to_numpy())
    per = x["period"].to_numpy()
    dev, post = share[per == "dev"], share[per == "post_dev"]
    if day >= HOLDOUT:
        before = post[post.index < day]
        return float(before.median()) if len(before) else float(dev.median())
    before = dev[dev.index < day]
    return float(before.median()) if len(before) else float(dev.iloc[0])


def ref_hour_usd(raw, cal, stock, ts):
    """Brute force: consolidated $ of the clock hour of ts, mean over the 5 latest sessions BEFORE ts's NY date in
    which that hour was fully open; hour 9 doubled; each past session's $ is scaled by the venue share that was
    known point-in-time on THAT session (ref_share_pit: study sample days strictly before it)."""
    t = pd.Timestamp(ts).tz_convert(NY)
    d = pd.Timestamp(t.date())
    h = min(max(t.hour, 9), 15)
    prior = [x for x in cal if x < d and not (x in KNOWN_EARLY and h >= 13)][-5:]
    df = raw[stock]
    df = df[df["date"].isin(prior) & (df["mod"] // 60 == h)]
    by_day = df.groupby("date")["usd"].sum()
    vals = [by_day.get(x, 0.0) * (2.0 if h == 9 else 1.0) / ref_share_pit(raw, stock, x) for x in prior]
    return float(np.mean(vals))


def ref_day_usd(raw, cal, stock, ts):
    """Brute force: consolidated $ of a whole session, mean over the 5 latest sessions BEFORE ts's NY date (early closes
    count with what traded); each session's $ is scaled by the venue share known point-in-time on THAT session."""
    d = pd.Timestamp(pd.Timestamp(ts).tz_convert(NY).date())
    prior = [x for x in cal if x < d][-5:]
    df = raw[stock]
    by_day = df[df["date"].isin(prior)].groupby("date")["usd"].sum()
    return float(np.mean([by_day.get(x, 0.0) / ref_share_pit(raw, stock, x) for x in prior]))


def ref_sigma(raw, stock, day):
    """Brute force: std (ddof 1) of the last 20 daily log returns of closes of sessions before `day`."""
    df = raw[stock]
    closes = df[df["date"] < pd.Timestamp(day)].groupby("date")["close"].last().tail(21)
    return float(np.log(closes).diff().dropna().std(ddof=1))


def ref_dev_curve(stock, cutoff):
    """Brute force 2018-2024 half-spread curve (13 half-hour buckets, bps) built from the liquidity-study sample days
    of `stock` (period 'dev', all anchors present and > 0) that lie STRICTLY BEFORE `cutoff` (a day's own sample day
    does not count); with no earlier sample day, the first sample day's values.  Expanding mean of the spread at the fill
    times: bucket 0 = first hour, 1 = 10:00, 2 = 10:25-10:29, 12 = 15:30, geometric interpolation from bucket 2 to 12.
    A table written before December 2026 has no such columns: expanding median of the first-hour anchor (qhs_fh_bps) and of
    the 15:59 anchor (qhs_close_bps), geometric interpolation between them at x=0.5 and x=12, flat outside."""
    q = _detail()
    fill = "qhs_1000_bps" in q
    cols = ["qhs_fh_bps"] + (["qhs_1000_bps", "qhs_1025_bps", "qhs_1530_bps"] if fill else ["qhs_close_bps"])
    q = q[(q["symbol"] == stock) & (q["period"] == "dev")].dropna(subset=cols)
    q = q[(q[cols] > 0).all(axis=1)].sort_values("date")
    prior = q[q["date"] < pd.Timestamp(cutoff)]
    use = prior if len(prior) else q.iloc[:1]
    if fill:
        hs = [float(use[c].mean()) for c in cols]
        return np.array(hs[:2] + [hs[2] ** (1 - k / 10) * hs[3] ** (k / 10) for k in range(11)])
    fh, cl = float(np.median(use["qhs_fh_bps"].to_numpy())), float(np.median(use["qhs_close_bps"].to_numpy()))
    return np.array([np.exp(np.log(fh) + min(max((b - 0.5) / 11.5, 0.0), 1.0) * (np.log(cl) - np.log(fh))) for b in range(13)])


def ref_half_spread(stock, ts):
    """Half-spread of a trade at ts: 2025-26 = mean at the start of that half hour in the full-day order-book profile (median
    of the half hour in a table without that column); 2018-2024 = ref_dev_curve built from the sample days strictly before
    ts's NY date (point in time)."""
    t = pd.Timestamp(ts).tz_convert(NY)
    b = int(min(max((t.hour * 60 + t.minute - 570) // 30, 0), 12))
    if t.tz_localize(None) >= HOLDOUT:
        p = pd.read_csv(TABLES / "liquidity_fullday_profile.csv")
        col = "hs_bps_fill_mean" if "hs_bps_fill_mean" in p else "hs_bps_median"
        return float(p[(p["symbol"] == stock) & (p["bucket"] == b)][col].iloc[0])
    return float(ref_dev_curve(stock, pd.Timestamp(t.date()))[b])


# ------------------------------------------------------------------ 1. sessions, time zone and session filter
def test_sessions_match_nyse_calendar_and_early_closes(cal):
    s = data.sessions()
    assert pd.DatetimeIndex(s["date"]).equals(cal), "session list differs from the NYSE calendar"
    assert set(s.loc[s["early_close"], "date"]) == KNOWN_EARLY
    assert (s.loc[s["early_close"], "close_min"] == 780).all() and (s.loc[~s["early_close"], "close_min"] == 960).all()


@pytest.mark.parametrize("stock", STOCKS + ("SPY",))
def test_load_minutes_regular_session_ny(stock, raw):
    m = data.load_minutes(stock)
    assert list(m.columns) == ["ts", "open", "high", "low", "close", "volume"]
    assert str(m["ts"].dt.tz) == NY
    assert m["ts"].is_monotonic_increasing and not m["ts"].duplicated().any()
    mod = m["ts"].dt.hour * 60 + m["ts"].dt.minute
    assert mod.min() >= 570 and mod.max() <= 959
    early = m["ts"].dt.tz_localize(None).dt.normalize().isin(KNOWN_EARLY)
    assert (mod[early] < 780).all(), "extended-hours bars kept on an early-close day"
    if stock in raw:   # identical bars to the independent filter of the raw file (cache correctness)
        r = raw[stock]
        assert len(m) == len(r)
        assert (m["ts"].to_numpy() == r["ts"].to_numpy()).all()
        assert np.array_equal(m["close"].to_numpy(), r["close"].to_numpy())
        assert np.array_equal(m["volume"].to_numpy().astype("int64"), r["volume"].to_numpy().astype("int64"))


def test_dst_bars_stay_at_0930_ny():
    """Around both DST switches the first bar stays at 09:30 New York time (no 1-hour shift)."""
    m = data.load_minutes("MGM")
    for d in ("2024-03-08", "2024-03-11", "2024-11-01", "2024-11-04", "2019-03-11", "2025-11-03"):
        day = m[m["ts"].dt.tz_localize(None).dt.normalize() == pd.Timestamp(d)]
        assert day["ts"].iloc[0].strftime("%H:%M") == "09:30", d


def test_timezone_forms_agree():
    """NY-aware, UTC-aware, naive (NY wall clock) and string give the same values; UTC evening maps to NY date."""
    ny = pd.Timestamp("2024-03-11 11:23", tz=NY)              # first Monday after DST start
    forms = [ny, ny.tz_convert("UTC"), ny.tz_localize(None), "2024-03-11 11:23", ny.to_pydatetime()]
    for s in STOCKS:
        v = [data.hour_usd_volume_5d(s, f) for f in forms]
        assert all(x == v[0] for x in v), (s, v)
        v = [data.day_usd_volume_5d(s, f) for f in forms]
        assert all(x == v[0] for x in v), (s, v)
        c = [costs.cost_bps(s, f, 50_000, v[0]) for f in forms]
        assert all(x == c[0] for x in c), (s, c)
    # 2024-06-12 21:30 ET is 2024-06-13 01:30 UTC: must be treated as June 12 (hour 15), not June 13
    late_utc = pd.Timestamp("2024-06-13 01:30", tz="UTC")
    assert data.hour_usd_volume_5d("MGM", late_utc) == data.hour_usd_volume_5d("MGM", pd.Timestamp("2024-06-12 15:10", tz=NY))
    assert data.sigma_daily_20("MGM", late_utc) == data.sigma_daily_20("MGM", "2024-06-12")


# ------------------------------------------------------------------ 2. past-only rolling features
CASES = [  # (stock, NY time) incl. DST weeks, days after early closes, hour 9, hours >= 13 after an early close, 2025 switch
    ("MGM", "2024-03-11 09:31"), ("WYNN", "2024-03-11 15:59"), ("RRR", "2024-11-04 10:05"),
    ("BYD", "2018-11-26 13:15"), ("MGM", "2018-11-26 14:00"), ("WYNN", "2018-11-27 15:30"),
    ("RRR", "2024-12-26 13:45"), ("BYD", "2024-12-26 09:45"), ("MGM", "2025-01-02 11:00"),
    ("WYNN", "2025-01-03 12:00"), ("RRR", "2025-01-08 14:30"), ("BYD", "2025-07-07 13:05"),
    ("MGM", "2020-03-16 10:30"), ("WYNN", "2026-09-29 15:00"), ("RRR", "2019-07-05 13:00"),
    ("BYD", "2023-07-05 15:45"), ("MGM", "2022-06-15 08:00"), ("WYNN", "2022-06-15 17:30"),
]


@pytest.mark.parametrize("stock,t", CASES)
def test_hour_volume_bruteforce(stock, t, raw, cal):
    ts = pd.Timestamp(t, tz=NY)
    ref = ref_hour_usd(raw, cal, stock, ts)
    got = data.hour_usd_volume_5d(stock, ts)
    assert got == pytest.approx(ref, rel=1e-12), (stock, t, got, ref)
    assert data.hour_usd_volume_now(stock, ts) == got


@pytest.mark.parametrize("stock,t", CASES)
def test_sigma_bruteforce(stock, t, raw):
    d = t[:10]
    assert data.sigma_daily_20(stock, d) == pytest.approx(ref_sigma(raw, stock, d), rel=1e-10)


def test_same_day_data_cannot_leak():
    """Within one NY date the value cannot depend on the minute of ts (no intraday information) and the value for
    the next session differs only through the newly closed session."""
    for s in STOCKS:
        a = data.hour_usd_volume_5d(s, pd.Timestamp("2024-06-12 11:00", tz=NY))
        b = data.hour_usd_volume_5d(s, pd.Timestamp("2024-06-12 11:59", tz=NY))
        assert a == b
        assert data.sigma_daily_20(s, pd.Timestamp("2024-06-12 09:30", tz=NY)) == data.sigma_daily_20(s, "2024-06-12 15:59")


def test_perturbing_today_and_later_leaves_lookup_unchanged(raw):
    """Multiply every bar on/after a cut date by 10 in a copy of the raw data; the derived trailing state for all
    sessions before the cut (what a lookup on the cut date reads) must be identical."""
    cut = pd.Timestamp("2022-03-14")
    sub = {}
    for s in ("MGM", "RRR"):
        df = pd.read_parquet(RAW / f"{s}.parquet", columns=["ts", "open", "high", "low", "close", "volume", "rth"])
        df = df[df["rth"] & (df["ts"].dt.tz_localize(None) >= "2022-01-01") & (df["ts"].dt.tz_localize(None) < "2022-05-01")]
        sub[s] = df.drop(columns="rth").reset_index(drop=True)
    base = data._derive(sub)
    bumped = {s: df.copy() for s, df in sub.items()}
    for df in bumped.values():
        late = df["ts"].dt.tz_localize(None) >= cut
        df.loc[late, "volume"] = df.loc[late, "volume"] * 10
        df.loc[late, "close"] = df.loc[late, "close"] * 1.5
    bump = data._derive(bumped)
    n = int((base["sessions"]["date"] < cut).sum())
    for s in sub:
        cols = [f"h{h}" for h in data.HOURS]
        for o in (base, bump):
            o["state"] = data._trailing_state(o["hourly"][s]["day"].to_numpy(), o["hourly"][s][cols].to_numpy() / 0.2,
                                              o["daily"][s]["close"].to_numpy())
        assert np.array_equal(base["state"][0][:n], bump["state"][0][:n], equal_nan=True)
        assert np.array_equal(base["state"][1][:n], bump["state"][1][:n], equal_nan=True)
        assert not np.allclose(base["state"][0][n:], bump["state"][0][n:], equal_nan=True)   # the bump is visible later


def test_frames_match_scalar_lookups():
    for s in STOCKS:
        f, g = data.hour_volume_frame(s), data.sigma_frame(s)
        for d in ("2019-01-02", "2023-07-05", "2025-01-02", "2026-09-29"):
            for h in data.HOURS:
                ts = pd.Timestamp(f"{d} {h:02d}:{45 if h == 9 else 10}", tz=NY)
                assert f.loc[d, h] == data.hour_usd_volume_5d(s, ts)
            assert g.loc[d] == data.sigma_daily_20(s, d) or (np.isnan(g.loc[d]) and np.isnan(data.sigma_daily_20(s, d)))


def test_first_sessions_are_nan_not_zero():
    assert np.isnan(data.hour_usd_volume_5d("MGM", pd.Timestamp("2018-05-01 11:00", tz=NY)))
    assert np.isnan(data.hour_usd_volume_5d("MGM", pd.Timestamp("2018-05-07 11:00", tz=NY)))
    assert data.hour_usd_volume_5d("MGM", pd.Timestamp("2018-05-08 11:00", tz=NY)) > 0
    assert np.isnan(data.sigma_daily_20("MGM", "2018-05-15"))
    assert data.sigma_daily_20("MGM", "2018-05-16") > 0


def test_venue_shares_recomputed():
    """Share = our bar volume / (yfinance volume * (1 - closing-cross fraction)), median by period, normal days."""
    det = pd.read_csv(TABLES / "liquidity_daily_detail.csv",
                      usecols=["date", "symbol", "period", "yf_volume", "close_cross_frac_of_day"])
    det["date"] = pd.to_datetime(det["date"])
    vs = data.venue_shares()
    for s in STOCKS:
        m = data.load_minutes(s)
        vol = m.groupby(m["ts"].dt.tz_localize(None).dt.normalize())["volume"].sum().astype(float)
        x = det[(det["symbol"] == s) & ~det["date"].isin(KNOWN_EARLY)].dropna(subset=["close_cross_frac_of_day"])
        x = x.join(vol.rename("bars"), on="date", how="inner")
        x["share"] = x["bars"] / (x["yf_volume"] * (1 - x["close_cross_frac_of_day"]))
        assert vs.loc[s, "dev"] == pytest.approx(x.loc[x["period"] == "dev", "share"].median(), rel=1e-12)
        assert vs.loc[s, "holdout"] == pytest.approx(x.loc[x["period"] == "post_dev", "share"].median(), rel=1e-12)


# ------------------------------------------------------------------ 3. cost formula exactly C4
COST_CASES = [("MGM", "2024-06-12 11:00", 100_000), ("WYNN", "2024-06-12 10:59", 25_000),
              ("RRR", "2025-01-02 09:30", -40_000), ("BYD", "2026-03-10 15:59", 250_000),
              ("MGM", "2024-12-31 15:30", 10_000), ("WYNN", "2025-01-02 15:29", 75_000),
              ("RRR", "2019-03-11 12:00", 5_000), ("BYD", "2021-11-26 12:45", 60_000)]


@pytest.mark.parametrize("stock,t,usd", COST_CASES)
def test_cost_bps_exact_formula(stock, t, usd, raw, cal):
    ts = pd.Timestamp(t, tz=NY)
    v = data.day_usd_volume_5d(stock, ts)                       # daily sigma goes with DAILY volume
    assert v == pytest.approx(ref_day_usd(raw, cal, stock, ts), rel=1e-9)
    sig = ref_sigma(raw, stock, t[:10])
    ref = 1.0 + ref_half_spread(stock, ts) + 0.7 * sig * np.sqrt(abs(usd) / v) * 1e4
    assert costs.cost_bps(stock, ts, usd, v) == pytest.approx(ref, rel=1e-10)
    fee, half, imp = costs.cost_parts(stock, ts, usd, v)
    assert fee == 1.0 and half == pytest.approx(ref_half_spread(stock, ts), rel=1e-12)
    # a caller-supplied volume is used as given (not re-looked-up)
    assert costs.cost_bps(stock, ts, usd, 2 * v) == pytest.approx(1 + half + imp / np.sqrt(2), rel=1e-12)
    # after 3 x usd in the same direction that day: the impact dollars of the 4 x usd parent order minus those of 3 x usd
    late = costs.cost_parts(stock, ts, usd, v, 3 * usd)[2]
    assert late == pytest.approx(4 * 2 * imp - 3 * np.sqrt(3) * imp, rel=1e-9)


def test_cost_bucket_edges_and_period_switch():
    hs = costs.half_spread_bps
    for s in STOCKS:
        tab = costs.half_spread_table().query("stock == @s").set_index("bucket")
        # bucket edges, each against the brute-force point-in-time curve of 2024-06-12
        c = ref_dev_curve(s, "2024-06-12")
        assert hs(s, pd.Timestamp("2024-06-12 10:59", tz=NY)) == pytest.approx(c[2], rel=1e-12)
        assert hs(s, pd.Timestamp("2024-06-12 11:00", tz=NY)) == pytest.approx(c[3], rel=1e-12)
        assert hs(s, pd.Timestamp("2024-06-12 15:59", tz=NY)) == pytest.approx(c[12], rel=1e-12)
        # the end-2024 trade pays the curve of ALL earlier sample days, which is what the display table keeps as hs_dev
        c_end = ref_dev_curve(s, "2024-12-31")
        assert hs(s, pd.Timestamp("2024-12-31 11:00", tz=NY)) == pytest.approx(c_end[3], rel=1e-12)
        assert tab["hs_dev"].to_numpy() == pytest.approx(ref_dev_curve(s, "2025-01-01"), rel=1e-12)
        # 2025-26 switches to the full-day book profile
        assert hs(s, pd.Timestamp("2025-01-02 11:00", tz=NY)) == pytest.approx(ref_half_spread(s, pd.Timestamp("2025-01-02 11:00", tz=NY)), rel=1e-12)
        assert hs(s, pd.Timestamp("2025-01-02 11:00", tz=NY)) == tab.loc[3, "hs_2025_26"]
        assert set(tab["source"]) == {"fullday_profile"}


def test_dev_half_spread_is_point_in_time():
    """The 2018-2024 half-spread moves with the sample days available: it differs between mid-2019 and end-2024 for
    every stock, and a sample day's own date still sees only the days strictly before it."""
    ts19, ts24 = pd.Timestamp("2019-06-12 11:00", tz=NY), pd.Timestamp("2024-12-31 11:00", tz=NY)
    for s in STOCKS:
        assert costs.half_spread_bps(s, ts19) == pytest.approx(ref_half_spread(s, ts19), rel=1e-12)
        assert costs.half_spread_bps(s, ts19) != costs.half_spread_bps(s, ts24)
        q = _detail()
        q = q[(q["symbol"] == s) & (q["period"] == "dev")].dropna(subset=["qhs_fh_bps", "qhs_close_bps"])
        d = q["date"].sort_values().iloc[40]                      # an actual sample day, its own value must not count
        t = pd.Timestamp(f"{d.date()} 11:00", tz=NY)
        assert costs.half_spread_bps(s, t) == pytest.approx(ref_half_spread(s, t), rel=1e-12)


def test_cost_nan_when_volume_missing_and_sign_symmetric():
    ts = pd.Timestamp("2024-06-12 11:00", tz=NY)
    for v in (0.0, -1.0, float("nan")):
        assert np.isnan(costs.cost_bps("MGM", ts, 50_000, v))
    assert costs.cost_bps("MGM", ts, 50_000, 1e7) == costs.cost_bps("MGM", ts, -50_000, 1e7)
    a, b = costs.cost_bps("MGM", ts, 10_000, 1e7), costs.cost_bps("MGM", ts, 40_000, 1e7)
    assert (b - 1 - costs.half_spread_bps("MGM", ts)) == pytest.approx(2 * (a - 1 - costs.half_spread_bps("MGM", ts)))


def test_cost_vectorised_equals_scalar():
    idx = pd.DatetimeIndex([pd.Timestamp(t, tz=NY) for _, t, _ in COST_CASES])
    usd = np.array([u for *_, u in COST_CASES], dtype=float)
    for s in STOCKS:
        vol = np.array([data.day_usd_volume_5d(s, t) for t in idx])
        vec = costs.cost_bps_array(s, idx, usd, vol)
        vec_utc = costs.cost_bps_array(s, idx.tz_convert("UTC"), usd, vol)
        sca = np.array([costs.cost_bps(s, t, u, v) for t, u, v in zip(idx, usd, vol)])
        assert np.allclose(vec, sca, rtol=1e-13, atol=0) and np.array_equal(vec, vec_utc)


# ------------------------------------------------------------------ 4. cache
def test_cache_fresh_and_complete():
    data._MARKER.stat()          # FileNotFoundError: skipped without the private files (tests/conftest.py)
    assert data._cache_fresh()
    for s in ("MGM", "WYNN", "RRR", "BYD", "SPY"):
        for k in ("minutes", "hourly", "daily"):
            assert (data.CACHE_DIR / f"{k}_{s}.parquet").exists()
    assert data._MARKER.name == f"sessions_v{data.CACHE_VERSION}.parquet"
    # every cache file is at most as new as the marker (marker written last)
    stamp = data._MARKER.stat().st_mtime
    assert all((data.CACHE_DIR / f"{k}_{s}.parquet").stat().st_mtime <= stamp + 1
               for s in STOCKS for k in ("minutes", "hourly", "daily"))
