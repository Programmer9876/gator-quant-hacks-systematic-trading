"""
Tests for job "databento" (src/step0g_databento.py).

Reads (never writes):
  data/raw/databento/ohlcv-1h/<SYM>.parquet, data/raw/databento/ohlcv-1m/<SYM>.parquet
  data/raw/databento/tbbo/<date>.parquet, data/raw/databento/spend_log.csv
  data/databento_coverage.csv, data/half_spread.csv, data/ohlcv_daily.csv (yfinance, other job)

Spot values below were verified by the tester against raw Databento `trades` records
(re-aggregated into 1-minute bars by hand), not against the builder's own code.

Run:  python -m pytest tests/test_step0_databento.py -q
"""
import numpy as np
import pandas as pd
import pandas_market_calendars as mcal
import pytest

from src.config import DATA, RAW_DB, DB_SYMBOLS, TZ

COLS = ["ts", "open", "high", "low", "close", "volume", "symbol", "rth"]
DEV_DAYS = mcal.get_calendar("NYSE").valid_days("2018-05-01", "2024-12-31")


def load(schema, sym):
    return pd.read_parquet(RAW_DB / schema / f"{sym}.parquet")


# ---------------------------------------------------------------- files / columns
@pytest.mark.parametrize("schema", ["ohlcv-1h", "ohlcv-1m"])
@pytest.mark.parametrize("sym", DB_SYMBOLS)
def test_bar_file_shape(schema, sym):
    df = load(schema, sym)
    assert list(df.columns) == COLS
    assert str(df["ts"].dt.tz) == TZ                      # tz-aware New York time
    assert df["ts"].is_monotonic_increasing
    assert not df["ts"].duplicated().any()
    assert (df["symbol"] == sym).all()
    # Known: 2 SPY 1m after-hours bars on Databento 'degraded' days (2021-07-07 17:54,
    # 2021-10-26 18:19) have NaN prices. Allow only a handful, and never inside RTH.
    nan_rows = df["close"].isna()
    assert nan_rows.sum() <= 2 and not (nan_rows & df["rth"]).any()
    df = df[~nan_rows]
    assert (df[["open", "high", "low", "close"]] > 0).all().all()
    assert (df["high"] >= df[["open", "close", "low"]].max(axis=1)).all()
    assert (df["low"] <= df[["open", "close"]].min(axis=1)).all()
    # rth flag = bar open time in [09:30, 16:00)
    t = df["ts"].dt.hour * 60 + df["ts"].dt.minute
    assert (df["rth"] == ((t >= 570) & (t < 960))).all()
    # covers the pull window start and runs to the end of Sept 2026
    assert df["ts"].min() < pd.Timestamp("2018-05-02", tz=TZ)
    assert df["ts"].max() >= pd.Timestamp("2026-09-29", tz=TZ)


@pytest.mark.parametrize("sym", DB_SYMBOLS)
def test_every_dev_trading_day_has_rth_minute_bars(sym):
    df = load("ohlcv-1m", sym)
    rth = df[df["rth"]]
    days = pd.DatetimeIndex(pd.to_datetime(rth["ts"].dt.date.unique()))
    missing = pd.DatetimeIndex(DEV_DAYS.tz_localize(None)).difference(days)
    assert len(missing) == 0, f"{sym} missing {list(missing[:5])}"
    per_day = rth.groupby(rth["ts"].dt.date).size()
    assert per_day.max() <= 390


@pytest.mark.parametrize("sym", ["MGM", "WYNN", "SPY"])
def test_first_rth_minute_is_0930_across_dst(sym):
    df = load("ohlcv-1m", sym)
    rth = df[df["rth"]]
    first = rth.groupby(rth["ts"].dt.date)["ts"].min()
    # days around DST switches (spring forward / fall back)
    for d, offset_h in [("2019-03-11", -4), ("2019-11-04", -5), ("2023-03-13", -4), ("2023-11-06", -5)]:
        ts = first[pd.Timestamp(d).date()]
        assert ts.hour == 9 and ts.minute == 30
        assert ts.utcoffset() == pd.Timedelta(hours=offset_h)
    # Nasdaq-venue prints: most days start at 09:30 (MGM ~94%: NYSE-listed, first Nasdaq
    # print sometimes 09:31-09:33); never before 09:30 and never later than 09:45
    hhmm = first.dt.strftime("%H:%M")
    assert (hhmm == "09:30").mean() > 0.9
    assert hhmm.max() <= "09:45"


# ---------------------------------------------------------------- internal identity: 1h == sum of 1m
@pytest.mark.parametrize("sym", ["MGM", "WYNN", "CZR"])
def test_hourly_equals_aggregated_minutes(sym):
    m = load("ohlcv-1m", sym)
    h = load("ohlcv-1h", sym).set_index("ts")
    m["hr"] = m["ts"].dt.floor("h")
    agg = m.groupby("hr").agg(open=("open", "first"), high=("high", "max"), low=("low", "min"),
                              close=("close", "last"), volume=("volume", "sum"))
    assert agg.index.equals(h.index)
    for c in ["open", "high", "low", "close"]:
        assert np.allclose(agg[c], h[c])
    assert (agg["volume"].values == h["volume"].values).all()


def test_hourly_bars_are_clock_hour_aligned():
    h = load("ohlcv-1h", "MGM")
    assert (h["ts"].dt.minute == 0).all()
    assert h.loc[h["rth"], "ts"].dt.hour.min() == 10   # 09:00 bucket is rth=False (documented caveat)


# ---------------------------------------------------------------- spot values verified from raw trades
def test_spot_values_from_raw_trades():
    m = load("ohlcv-1m", "MGM").set_index("ts")
    bar = m.loc[pd.Timestamp("2023-03-13 09:30", tz=TZ)]
    assert (bar["open"], bar["high"], bar["low"], bar["close"], bar["volume"]) == (41.75, 41.795, 41.42, 41.72, 6060)
    w = load("ohlcv-1m", "WYNN").set_index("ts")
    bar = w.loc[pd.Timestamp("2019-11-04 15:50", tz=TZ)]
    assert (bar["open"], bar["high"], bar["low"], bar["close"], bar["volume"]) == (126.995, 127.02, 126.99, 127.015, 6451)


# ---------------------------------------------------------------- vs yfinance consolidated close
def _db_vs_yf_close(sym):
    y = pd.read_csv(DATA / "ohlcv_daily.csv")
    y = y[y["ticker"] == sym].copy()
    y["date"] = pd.to_datetime(y["date"])
    m = load("ohlcv-1m", sym)
    r = m[m["rth"] & (m["ts"] < pd.Timestamp("2025-01-01", tz=TZ))].copy()
    r["date"] = pd.to_datetime(r["ts"].dt.date)
    last = r.groupby("date")["close"].last()
    j = pd.concat([last, y.set_index("date")["close"]], axis=1, keys=["db", "yf"], sort=True).dropna()
    j["diff_bps"] = (j["db"] / j["yf"] - 1).abs() * 1e4
    return j


@pytest.mark.parametrize("sym", ["MGM", "WYNN", "RRR", "BYD", "LVS", "SPY"])
def test_last_rth_close_matches_yfinance(sym):
    if not (DATA / "ohlcv_daily.csv").exists():
        pytest.skip("ohlcv_daily.csv not built")
    j = _db_vs_yf_close(sym)
    assert len(j) > 1600
    assert j["diff_bps"].median() < 5
    assert (j["diff_bps"] > 200).sum() == 0


def test_czr_is_same_company_as_yfinance_czr():
    """Databento raw_symbol CZR before 2020-07-21 is the OLD Caesars Entertainment Corp
    (~$8-13), while yfinance (and the rest of the project) treats CZR as the post-merger
    Caesars = former Eldorado Resorts (ERI, ~$40). The series must be one company:
    no close may differ from yfinance CZR by more than 2%."""
    if not (DATA / "ohlcv_daily.csv").exists():
        pytest.skip("ohlcv_daily.csv not built")
    j = _db_vs_yf_close("CZR")
    bad = j[j["diff_bps"] > 200]
    assert len(bad) <= 3, f"{len(bad)} CZR days off by >2% vs yfinance, first {bad.index.min()} last {bad.index.max()}"


def test_no_fake_overnight_jump_in_czr():
    m = load("ohlcv-1m", "CZR")
    r = m[m["rth"]]
    daily = r.groupby(r["ts"].dt.date)["close"].last()
    assert daily.pct_change().abs().max() < 0.6, "CZR has a >60% close-to-close jump (entity switch)"


# ---------------------------------------------------------------- coverage csv
def test_coverage_csv():
    cov = pd.read_csv(DATA / "databento_coverage.csv")
    assert set(cov["symbol"]) == set(DB_SYMBOLS)
    assert set(cov["year"]) == set(range(2018, 2027))
    assert len(cov) == len(DB_SYMBOLS) * 9
    assert (cov["frac_rth_minutes_with_bar"].between(0, 1)).all()
    assert (cov["n_rth_1m_bars"] <= cov["full_rth_minutes"]).all()
    # re-derive MGM 2023 bar count independently
    m = load("ohlcv-1m", "MGM")
    n = int((m["rth"] & (m["ts"].dt.year == 2023)).sum())
    assert cov.query("symbol=='MGM' and year==2023")["n_rth_1m_bars"].item() == n
    assert cov.query("symbol=='MGM' and year==2023")["n_trading_days"].item() == 250
    # Nasdaq-only volume can never exceed consolidated volume
    if "median_rth_volume_share_vs_yf" in cov.columns:
        assert (cov["median_rth_volume_share_vs_yf"].dropna() <= 1.0).all()


# ---------------------------------------------------------------- half-spread
def test_half_spread_days_are_seed42_dev_days():
    rng = np.random.default_rng(42)
    pick = sorted(DEV_DAYS[rng.choice(len(DEV_DAYS), 20, replace=False)].strftime("%Y-%m-%d"))
    (RAW_DB / "tbbo").stat()        # FileNotFoundError: skipped without the private files (tests/conftest.py)
    cached = sorted(p.stem for p in (RAW_DB / "tbbo").glob("*.parquet"))
    assert cached == pick
    hs = pd.read_csv(DATA / "half_spread.csv")
    for s in hs["days_used"]:
        assert s.split(";") == pick
    assert max(pick) < "2025-01-01"


def test_half_spread_values_recomputed():
    (RAW_DB / "tbbo").stat()        # FileNotFoundError: skipped without the private files (tests/conftest.py)
    t = pd.concat([pd.read_parquet(p) for p in sorted((RAW_DB / "tbbo").glob("*.parquet"))])
    assert ((t["bid_px_00"] > 0) & (t["ask_px_00"] >= t["bid_px_00"])).all()
    mid = (t["bid_px_00"] + t["ask_px_00"]) / 2
    t["eff"] = (t["price"] - mid).abs() / mid * 1e4
    t["q"] = (t["ask_px_00"] - t["bid_px_00"]) / 2 / mid * 1e4
    hs = pd.read_csv(DATA / "half_spread.csv").set_index("symbol")
    assert list(hs.index) == ["MGM", "WYNN"]
    for sym in ["MGM", "WYNN"]:
        s = t[t["symbol"] == sym]
        assert hs.loc[sym, "n_days"] == 20 == s["day"].nunique()
        assert hs.loc[sym, "n_trades"] == len(s)
        assert abs(hs.loc[sym, "median_eff_half_spread_bps"] - s["eff"].median()) < 1e-3
        assert abs(hs.loc[sym, "median_quoted_half_spread_bps"] - s["q"].median()) < 1e-3
        assert 0.3 < hs.loc[sym, "median_eff_half_spread_bps"] < 5
    assert abs(hs.loc["MGM", "median_eff_half_spread_bps"] - 1.2606) < 1e-3
    assert abs(hs.loc["WYNN", "median_eff_half_spread_bps"] - 1.5896) < 1e-3


# ---------------------------------------------------------------- budget ledger
def test_spend_ledger_within_caps():
    log = pd.read_csv(RAW_DB / "spend_log.csv")
    assert list(log.columns) == ["timestamp", "request", "cost"]
    job = log[~log["request"].str.startswith("tester")]
    assert job["cost"].sum() <= 8.00
    assert log["cost"].sum() <= 10.00
    # one logged request per (schema, year) chunk and per tbbo day
    for schema in ["ohlcv-1h", "ohlcv-1m"]:
        assert job["request"].str.startswith(schema).sum() == 9
    assert job["request"].str.startswith("tbbo").sum() == 20


# ================================================================ round-2 tester additions
# Spot values below were rebuilt by the round-2 tester from a separate Databento `trades`
# pull of raw_symbol ERI (raw int64 fixed-point prices / 1e9, re-aggregated into 1-minute
# buckets by trade time). They confirm (a) the pre-merger CZR splice really is ERI,
# (b) prices are float dollars, (c) 'ts' is the bar OPEN time.
CUTOVER = pd.Timestamp("2020-07-21", tz=TZ)


def test_czr_spliced_bars_match_raw_eri_trades():
    m = load("ohlcv-1m", "CZR").set_index("ts")
    expected = {  # minute: (open, high, low, close, volume)
        "15:50": (46.07, 46.10, 46.02, 46.04, 2587),
        "15:52": (45.88, 45.88, 45.68, 45.68, 3636),
        "15:56": (45.93, 46.01, 45.91, 45.91, 7622),
        "15:59": (46.08, 46.10, 45.97, 45.99, 13166),
    }
    for hhmm, vals in expected.items():
        bar = m.loc[pd.Timestamp(f"2019-06-03 {hhmm}", tz=TZ)]
        got = (bar["open"], bar["high"], bar["low"], bar["close"], bar["volume"])
        assert np.allclose(got, vals), (hhmm, got, vals)


def test_czr_splice_structure():
    """Final CZR = ERI cache rows before the cutover + native CZR chunk rows from the
    cutover on. Every other symbol's final file = exactly its chunk rows."""
    for schema in ["ohlcv-1h", "ohlcv-1m"]:
        eri = pd.read_parquet(RAW_DB / schema / "_czr_pre_merger_eri.parquet")
        assert (eri["symbol"] == "CZR").all()
        assert eri["ts"].max() < CUTOVER
        assert eri["ts"].min() < pd.Timestamp("2018-05-02", tz=TZ)
        chunks = pd.concat([pd.read_parquet(p) for p in sorted((RAW_DB / schema / "_chunks").glob("*.parquet"))])
        final = load(schema, "CZR")
        native_post = chunks[(chunks["symbol"] == "CZR") & (chunks["ts"] >= CUTOVER)]
        assert len(final) == len(eri) + len(native_post)
        assert (final["ts"] < CUTOVER).sum() == len(eri)
        pre = final[final["ts"] < CUTOVER].reset_index(drop=True)
        assert np.allclose(pre["close"], eri.sort_values("ts")["close"].values)
        for sym in DB_SYMBOLS:
            if sym != "CZR":
                assert len(load(schema, sym)) == (chunks["symbol"] == sym).sum()


def test_czr_continuous_across_merger_cutover():
    m = load("ohlcv-1m", "CZR")
    r = m[m["rth"]]
    daily = r.groupby(r["ts"].dt.date)["close"].last()
    window = daily[(daily.index >= pd.Timestamp("2020-07-14").date()) & (daily.index <= pd.Timestamp("2020-07-28").date())]
    assert len(window) == 11                       # every trading day present
    assert window.between(28, 45).all()            # ERI ~$38-42 before; new CZR 38.4 -> 29.7 by 07-27 (matches yfinance)
    assert window.pct_change().abs().max() < 0.15  # no entity-switch jump at the cutover
    assert abs(daily[pd.Timestamp("2020-07-20").date()] - 38.24) < 0.1
    assert abs(daily[pd.Timestamp("2020-07-21").date()] - 38.40) < 0.1


@pytest.mark.parametrize("sym", DB_SYMBOLS)
def test_full_range_last_rth_close_matches_yfinance(sym):
    """Like test_last_rth_close_matches_yfinance but over the whole pull (2018-05 .. 2026-09,
    data building only, no strategy evaluation) and including CZR."""
    if not (DATA / "ohlcv_daily.csv").exists():
        pytest.skip("ohlcv_daily.csv not built")
    y = pd.read_csv(DATA / "ohlcv_daily.csv")
    y = y[y["ticker"] == sym].copy()
    y["date"] = pd.to_datetime(y["date"])
    m = load("ohlcv-1m", sym)
    r = m[m["rth"]]
    last = r.groupby(pd.to_datetime(r["ts"].dt.date))["close"].last()
    j = pd.concat([last, y.set_index("date")["close"]], axis=1, keys=["db", "yf"], sort=True).dropna()
    bps = (j["db"] / j["yf"] - 1).abs() * 1e4
    assert len(j) > 2100
    assert bps.median() < 5
    assert (bps > 200).sum() == 0
    # no yfinance trading day in the pull window is missing from Databento
    yd = y.set_index("date").loc["2018-05-01":"2026-09-29"].index
    assert len(yd.difference(last.index)) == 0


def test_coverage_csv_fully_recomputed():
    cov = pd.read_csv(DATA / "databento_coverage.csv").set_index(["symbol", "year"])
    days = mcal.get_calendar("NYSE").valid_days("2018-05-01", "2026-09-29").tz_localize(None)
    yv = None
    if (DATA / "ohlcv_daily.csv").exists() and "median_rth_volume_share_vs_yf" in cov.columns:
        y = pd.read_csv(DATA / "ohlcv_daily.csv")
        y["date"] = pd.to_datetime(y["date"]).dt.date
        yv = y.set_index(["date", "ticker"])["volume"]
    for sym in DB_SYMBOLS:
        m = load("ohlcv-1m", sym)
        r = m[m["rth"]]
        for yr in range(2018, 2027):
            ry = r[r["ts"].dt.year == yr]
            nd = int((days.year == yr).sum())
            row = cov.loc[(sym, yr)]
            assert row["n_trading_days"] == nd
            assert row["n_rth_1m_bars"] == len(ry)
            assert abs(row["frac_rth_minutes_with_bar"] - len(ry) / (nd * 390)) < 1e-4
            if yv is not None:
                dv = ry.groupby(ry["ts"].dt.date)["volume"].sum()
                sh = [v / yv[(d, sym)] for d, v in dv.items() if (d, sym) in yv.index and yv[(d, sym)] > 0]
                assert abs(np.median(sh) - row["median_rth_volume_share_vs_yf"]) < 1e-3
                assert 0.05 < row["median_rth_volume_share_vs_yf"] < 0.5


def test_czr_eri_spend_logged():
    log = pd.read_csv(RAW_DB / "spend_log.csv")
    eri = log[log["request"].str.startswith("CZR_PRE_MERGER_ERI")]
    assert len(eri) == 2
    assert 0 < eri["cost"].sum() < 0.2
