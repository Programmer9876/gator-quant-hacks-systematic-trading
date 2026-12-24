"""
Tests for job "market_yf" (src/step0f_market_data.py).

Reads:  data/ohlcv_daily.csv, data/prices_daily.csv, data/corporate_actions.csv,
        data/macro_daily.csv, data/market_macro_monthly.csv
Writes: nothing.

Spot values were verified independently by the tester:
  - 2024-09-03..06 closes: Databento EQUS.SUMMARY ohlcv-1d (consolidated, unadjusted)
  - 2018-06-04..07 closes: Databento XNAS.ITCH ohlcv-1d (Nasdaq venue only, so ~1% tolerance)
  - FRED values: re-fetched from fredgraph.csv
  - Release dates: BLS Employment Situation / BEA Personal Income / UMich final release
    calendars for 2024 data months.
Run:  python -m pytest tests/test_step0_market_yf.py -q
"""
import numpy as np
import pandas as pd
import pytest

from src.config import DATA

CORE_NYSE = ["MGM", "WYNN", "RRR", "BYD", "SPY", "CZR", "LVS"]
ALL_TICKERS = ["MGM", "WYNN", "CZR", "LVS", "RRR", "BYD", "SPY", "^HSI", "CNY=X", "^VIX",
               "MLCO", "PENN", "CHDN", "XLY", "JETS", "0027.HK", "1928.HK", "2282.HK",
               "1128.HK", "DX-Y.NYB", "CL=F", "^TNX"]
FRED_CODES = ["DSPIC96", "UMCSENT", "UNRATE", "GASREGW", "T10Y2Y", "BAMLH0A0HYM2",
              "ICSA", "VIXCLS", "DCOILWTICO", "PSAVERT"]


@pytest.fixture(scope="module")
def ohlcv():
    return pd.read_csv(DATA / "ohlcv_daily.csv", parse_dates=["date"])


@pytest.fixture(scope="module")
def actions():
    return pd.read_csv(DATA / "corporate_actions.csv", parse_dates=["date"])


@pytest.fixture(scope="module")
def macro():
    return pd.read_csv(DATA / "macro_daily.csv", parse_dates=["date"])


def close_on(ohlcv, ticker, date):
    row = ohlcv[(ohlcv["ticker"] == ticker) & (ohlcv["date"] == date)]
    assert len(row) == 1, f"no single row for {ticker} {date}"
    return row.iloc[0]


# ------------------------------------------------------------------ files / columns
def test_files_exist():
    for f in ["ohlcv_daily.csv", "prices_daily.csv", "corporate_actions.csv",
              "macro_daily.csv", "market_macro_monthly.csv"]:
        (DATA / f).stat()        # FileNotFoundError: skipped without the private files (tests/conftest.py)


def test_ohlcv_columns_and_tickers(ohlcv):
    assert list(ohlcv.columns) == ["date", "ticker", "open", "high", "low", "close",
                                   "adj_close", "volume", "dollar_volume"]
    assert set(ohlcv["ticker"]) == set(ALL_TICKERS)
    assert not ohlcv.duplicated(["date", "ticker"]).any()
    assert not ohlcv.isna().any().any()


def test_dollar_volume_identity(ohlcv):
    diff = (ohlcv["dollar_volume"] - ohlcv["close"] * ohlcv["volume"]).abs()
    assert (diff <= 1e-6 * ohlcv["dollar_volume"].abs() + 1).all()


def test_ohlc_consistent_for_us_stocks(ohlcv):
    us = ohlcv[ohlcv["ticker"].isin(CORE_NYSE)]
    assert (us["low"] <= us[["open", "close"]].min(axis=1) + 1e-6).all()
    assert (us["high"] >= us[["open", "close"]].max(axis=1) - 1e-6).all()
    assert (us[["open", "high", "low", "close", "adj_close"]] > 0).all().all()
    assert (us["volume"] > 0).all()


# ------------------------------------------------------------------ coverage
def test_nyse_calendar_coverage_core(ohlcv):
    import pandas_market_calendars as mcal
    nyse = mcal.get_calendar("NYSE")
    for tk in CORE_NYSE:
        start = "2016-04-27" if tk == "RRR" else "2015-01-02"   # RRR IPO 2016-04-27
        d = ohlcv.loc[ohlcv["ticker"] == tk, "date"]
        assert d.min() == pd.Timestamp(start), tk
        assert d.max() >= pd.Timestamp("2026-09-30"), tk
        sched = nyse.schedule(start_date=start, end_date=d.max())
        expected = set(pd.DatetimeIndex(sched.index).normalize())
        have = set(d)
        assert expected - have == set(), f"{tk} missing NYSE sessions"
        assert have - expected == set(), f"{tk} has non-NYSE dates"


def test_prices_daily_is_pivot_of_adj_close(ohlcv):
    p = pd.read_csv(DATA / "prices_daily.csv", parse_dates=["date"]).set_index("date")
    piv = ohlcv.pivot(index="date", columns="ticker", values="adj_close")
    assert set(p.columns) == set(ALL_TICKERS)
    assert p.index.is_unique and p.index.is_monotonic_increasing
    assert np.allclose(p[piv.columns].values, piv.values, equal_nan=True)


def test_monthly_is_month_end_last(ohlcv):
    mm = pd.read_csv(DATA / "market_macro_monthly.csv").set_index("month")
    assert mm.index.is_unique
    assert mm.index.min() == "2015-01"
    piv = ohlcv.pivot(index="date", columns="ticker", values="adj_close")
    me = piv.groupby(piv.index.to_period("M")).last()
    me.index = me.index.astype(str)
    assert np.allclose(mm.loc[me.index, me.columns].values, me.values, equal_nan=True)
    for name in ["real_disp_income", "consumer_sentiment", "unemployment", "gas_price"]:
        assert name in mm.columns


# ------------------------------------------------------------------ spot values
# Databento EQUS.SUMMARY consolidated closes (unadjusted)
DB_2024 = {
    ("MGM", "2024-09-03"): 36.29, ("MGM", "2024-09-06"): 35.01,
    ("WYNN", "2024-09-03"): 75.81, ("WYNN", "2024-09-05"): 77.12,
    ("BYD", "2024-09-04"): 61.58, ("RRR", "2024-09-06"): 55.04,
    ("SPY", "2024-09-06"): 540.36, ("LVS", "2024-09-04"): 39.86,
    ("CZR", "2024-09-05"): 37.09, ("CHDN", "2024-09-03"): 135.98,
}
# Databento XNAS.ITCH closes (Nasdaq venue last trade, so loose tolerance)
DB_2018 = {
    ("MGM", "2018-06-04"): 31.53, ("WYNN", "2018-06-04"): 182.85,
    ("BYD", "2018-06-05"): 36.99, ("RRR", "2018-06-06"): 35.18,
    ("SPY", "2018-06-06"): 277.47, ("LVS", "2018-06-05"): 78.70,
}


@pytest.mark.parametrize("key,val", list(DB_2024.items()))
def test_close_matches_databento_2024(ohlcv, key, val):
    r = close_on(ohlcv, *key)
    assert r["close"] == pytest.approx(val, abs=0.011)


@pytest.mark.parametrize("key,val", list(DB_2018.items()))
def test_close_matches_databento_2018(ohlcv, key, val):
    r = close_on(ohlcv, *key)
    assert r["close"] == pytest.approx(val, rel=0.01)


def test_close_is_truly_unadjusted_for_split_tickers(ohlcv):
    """Spec: close = UNADJUSTED. CHDN traded ~$297 on 2018-06-04 (Databento raw), before its
    3:1 (2019) and 2:1 (2023) splits. yfinance 'Close' is split-adjusted (~$49.53), so the
    builder must undo splits (multiply by later split ratios) to get a truly raw close."""
    r = close_on(ohlcv, "CHDN", "2018-06-04")
    assert r["close"] == pytest.approx(297.20, rel=0.01)


def test_czr_pre_merger_is_eldorado_in_yfinance(ohlcv):
    """Documentation test: yfinance 'CZR' before the 2020-07-20 Eldorado/Caesars merger is
    Eldorado Resorts (ERI, ~$45 in Jun-2018), NOT old Caesars (~$12, which is what Databento's
    CZR symbol returns). Downstream must not mix the two sources for CZR before 2020-07-21."""
    r = close_on(ohlcv, "CZR", "2018-06-04")
    assert r["close"] == pytest.approx(45.05, rel=0.01)


def test_wynn_price_sanity(ohlcv):
    w = ohlcv[(ohlcv["ticker"] == "WYNN") & ohlcv["date"].between("2022-01-01", "2024-12-31")]
    assert w["close"].between(45, 160).all()


# ------------------------------------------------------------------ corporate actions
def test_corporate_actions(ohlcv, actions):
    assert list(actions.columns) == ["date", "ticker", "dividend", "split_ratio"]
    assert not actions.duplicated(["date", "ticker"]).any()
    for tk in ["MGM", "WYNN", "SPY", "BYD", "RRR", "LVS"]:
        assert (actions.loc[actions["ticker"] == tk, "split_ratio"] == 0).all(), tk
    wynn = actions[(actions["ticker"] == "WYNN") & (actions["date"] == "2015-02-11")]
    assert wynn["dividend"].iloc[0] == pytest.approx(1.50)
    chdn = actions[(actions["ticker"] == "CHDN") & (actions["split_ratio"] != 0)]
    assert dict(zip(chdn["date"].dt.strftime("%Y-%m-%d"), chdn["split_ratio"])) == {
        "2019-01-28": 3.0, "2023-05-22": 2.0}
    # adj_close/close factor must only change on ex-dates listed in corporate_actions
    for tk in ["MGM", "WYNN", "SPY", "BYD", "RRR", "LVS"]:
        s = ohlcv[ohlcv["ticker"] == tk].set_index("date")
        f = s["adj_close"] / s["close"]
        changed = set(s.index[f.pct_change().abs() > 1e-5])
        ex = set(actions.loc[actions["ticker"] == tk, "date"])
        assert changed == ex, tk


# ------------------------------------------------------------------ macro
def test_macro_columns_and_series(macro):
    for c in ["date", "series_code", "value", "frequency", "release_lag_days_assumed"]:
        assert c in macro.columns
    assert set(macro["series_code"]) == set(FRED_CODES)
    assert not macro.duplicated(["series_code", "date"]).any()
    assert macro["value"].notna().all()
    lag = macro.groupby("series_code")["release_lag_days_assumed"].nunique()
    assert (lag == 1).all()
    for code in FRED_CODES:
        if code == "BAMLH0A0HYM2":   # ICE restricts FRED's public history to ~3 years
            continue
        assert macro.loc[macro["series_code"] == code, "date"].min() <= pd.Timestamp("2015-01-01"), code


@pytest.mark.parametrize("code,date,val", [
    ("UNRATE", "2024-01-01", 3.7), ("UNRATE", "2020-04-01", 14.8),
    ("UMCSENT", "2024-01-01", 79.0), ("ICSA", "2020-03-28", 5946000.0),
    ("VIXCLS", "2020-03-16", 82.69), ("DCOILWTICO", "2020-04-20", -36.98),
    ("PSAVERT", "2020-04-01", 31.8),
])
def test_macro_spot_values(macro, code, date, val):
    r = macro[(macro["series_code"] == code) & (macro["date"] == date)]
    assert len(r) == 1
    assert r["value"].iloc[0] == pytest.approx(val)


# Actual first-release dates for 2024 data months (obs date = 1st of the month on FRED).
UNRATE_RELEASES = {  # BLS Employment Situation
    "2024-01-01": "2024-02-02", "2024-02-01": "2024-03-08", "2024-03-01": "2024-04-05",
    "2024-04-01": "2024-05-03", "2024-05-01": "2024-06-07", "2024-06-01": "2024-07-05",
    "2024-07-01": "2024-08-02", "2024-08-01": "2024-09-06", "2024-09-01": "2024-10-04",
    "2024-10-01": "2024-11-01", "2024-11-01": "2024-12-06", "2024-12-01": "2025-01-10",
}
PI_RELEASES = {  # BEA Personal Income and Outlays (DSPIC96, PSAVERT)
    "2023-12-01": "2024-01-26", "2024-01-01": "2024-02-29", "2024-02-01": "2024-03-29",
    "2024-03-01": "2024-04-26", "2024-04-01": "2024-05-31", "2024-05-01": "2024-06-28",
    "2024-06-01": "2024-07-26", "2024-07-01": "2024-08-30", "2024-08-01": "2024-09-27",
    "2024-09-01": "2024-10-31", "2024-10-01": "2024-11-27", "2024-11-01": "2024-12-20",
}
UMCSENT_RELEASES = {  # UMich final reading
    "2024-03-01": "2024-03-28", "2024-06-01": "2024-06-28", "2024-08-01": "2024-08-30",
}


@pytest.mark.parametrize("code,releases", [
    ("UNRATE", UNRATE_RELEASES), ("DSPIC96", PI_RELEASES), ("PSAVERT", PI_RELEASES),
    ("UMCSENT", UMCSENT_RELEASES),
])
def test_release_lag_not_too_early(macro, code, releases):
    """obs_date + release_lag_days_assumed must be on/after the real release date,
    otherwise downstream steps would use the number before it was public (look-ahead)."""
    lag = macro.loc[macro["series_code"] == code, "release_lag_days_assumed"].iloc[0]
    too_early = []
    for obs, rel in releases.items():
        known = pd.Timestamp(obs) + pd.Timedelta(days=int(lag))
        if known < pd.Timestamp(rel):
            too_early.append(f"{obs}: assumed {known.date()} < actual {rel}")
    assert not too_early, f"{code} lag={lag} too short: {too_early}"


# ================================================================== round-2 tester additions
# Independent checks added by the round-2 tester:
#   - Databento EQUS.SUMMARY ohlcv-1d 2025-11-28..2025-12-11 (consolidated, unadjusted, incl. volume)
#   - Databento XNAS.ITCH ohlcv-1d around the CHDN 2019-01-28 and 2023-05-22 splits
#     (Nasdaq-venue only -> ~1% tolerance on close)
#   - cached Databento XNAS.ITCH 1-minute bars (data/raw/databento/ohlcv-1m/*.parquet)
#   - ALFRED vintages (first-release dates of FRED monthly series), cached by the tester in
#     data/raw/tester2_alfred_first_release.csv

# (ticker, date) -> (consolidated close, consolidated volume) from Databento EQUS.SUMMARY
DB_EQUS_DEC2025 = {
    ("XLY", "2025-12-04"): (238.14, 5914389),   # last day before the 2:1 split
    ("XLY", "2025-12-05"): (119.73, 4556898),   # split ex-date: price halves, raw volume
    ("CHDN", "2025-12-04"): (113.27, 825547),
    ("WYNN", "2025-12-04"): (125.72, 2609901),
    ("MGM", "2025-12-05"): (36.07, 6642350),
    ("PENN", "2025-12-05"): (13.82, 3608121),
    ("MLCO", "2025-12-05"): (8.78, 979655),
    ("JETS", "2025-12-05"): (27.43, 2618925),
}


@pytest.mark.parametrize("key,vals", list(DB_EQUS_DEC2025.items()))
def test_close_and_volume_match_databento_equs(ohlcv, key, vals):
    r = close_on(ohlcv, *key)
    assert r["close"] == pytest.approx(vals[0], abs=0.011)
    assert r["volume"] == pytest.approx(vals[1], rel=2e-3)   # yahoo rounds volume to ~100s


# Databento XNAS.ITCH closes (raw, unadjusted) across the CHDN splits; XLY pre-2025-split level
DB_SPLIT_WINDOWS = {
    ("CHDN", "2019-01-25"): 267.00, ("CHDN", "2019-01-28"): 90.30,
    ("CHDN", "2023-05-17"): 285.04, ("CHDN", "2023-05-23"): 139.15,
    ("XLY", "2019-01-25"): 107.02,  # ~$107 raw; the split-adjusted yahoo value would be ~$53.5
}


@pytest.mark.parametrize("key,val", list(DB_SPLIT_WINDOWS.items()))
def test_close_unadjusted_across_splits(ohlcv, key, val):
    r = close_on(ohlcv, *key)
    assert r["close"] == pytest.approx(val, rel=0.01)


def test_split_dates_show_raw_price_jump(ohlcv, actions):
    """On each split ex-date the RAW close must drop by ~the split ratio vs the prior day,
    while adj_close stays continuous."""
    splits = actions[actions["split_ratio"] != 0]
    assert len(splits) == 3
    for _, s in splits.iterrows():
        g = ohlcv[ohlcv["ticker"] == s["ticker"]].sort_values("date").reset_index(drop=True)
        i = g.index[g["date"] == s["date"]][0]
        jump = g.loc[i - 1, "close"] / g.loc[i, "close"]
        assert jump == pytest.approx(s["split_ratio"], rel=0.10), (s["ticker"], s["date"])
        assert g.loc[i - 1, "adj_close"] / g.loc[i, "adj_close"] == pytest.approx(1.0, abs=0.10)


def test_dividends_consistent_with_adj_factor(ohlcv, actions):
    """For every ex-date, the dividend implied by the adj_close/close factor must equal the
    reported (as-paid, unadjusted) dividend:  F_prev / F_t * split = 1 - D / C_prev."""
    bad = []
    for tk, g in ohlcv.groupby("ticker"):
        g = g.sort_values("date").set_index("date")
        F = g["adj_close"] / g["close"]
        ca = actions[actions["ticker"] == tk]
        for _, r in ca.iterrows():
            assert r["date"] in g.index, (tk, r["date"])
            i = g.index.get_loc(r["date"])
            if i == 0 or r["dividend"] == 0:
                continue
            sp = r["split_ratio"] if r["split_ratio"] != 0 else 1.0
            implied = (1 - F.iloc[i - 1] / F.iloc[i] * sp) * g["close"].iloc[i - 1]
            if abs(implied - r["dividend"]) > max(0.02, 0.05 * r["dividend"]):
                bad.append((tk, r["date"].date(), r["dividend"], implied))
    assert not bad, bad[:10]


def test_adj_factor_changes_only_on_action_dates_split_tickers(ohlcv, actions):
    for tk in ["CHDN", "XLY"]:
        s = ohlcv[ohlcv["ticker"] == tk].set_index("date")
        f = s["adj_close"] / s["close"]
        changed = set(s.index[f.pct_change().abs() > 1e-5])
        ex = set(actions.loc[actions["ticker"] == tk, "date"])
        assert changed == ex, (tk, sorted(changed ^ ex)[:5])


def test_known_true_dividends(actions):
    def div(tk, d):
        r = actions[(actions["ticker"] == tk) & (actions["date"] == d)]
        assert len(r) == 1, (tk, d)
        return r["dividend"].iloc[0]
    assert div("CHDN", "2015-12-02") == pytest.approx(1.15, abs=0.005)   # pre-split, as paid
    assert div("CHDN", "2019-12-05") == pytest.approx(0.581, abs=0.002)
    assert div("XLY", "2025-12-22") == pytest.approx(0.241, abs=0.002)
    # MGM suspended its dividend after Dec-2022; CZR/PENN paid nothing in-sample
    mgm = actions[(actions["ticker"] == "MGM") & (actions["dividend"] > 0)]
    assert mgm["date"].max() == pd.Timestamp("2022-12-08")
    assert actions.loc[actions["ticker"].isin(["CZR", "PENN"]), "dividend"].sum() == 0


def test_close_vs_databento_minute_bars(ohlcv):
    """Unadjusted close vs last regular-hours 1-minute close (Databento XNAS.ITCH, cached by the
    databento job). Different source + venue, so allow small diffs, but never > 3%."""
    from src.config import RAW_DB
    checked = 0
    for tk in ["MGM", "WYNN", "BYD", "RRR", "LVS", "SPY", "CZR"]:
        f = RAW_DB / "ohlcv-1m" / f"{tk}.parquet"
        if not f.exists():
            continue
        m = pd.read_parquet(f, columns=["ts", "close", "rth"])
        m = m[m["rth"]]
        m["date"] = m["ts"].dt.tz_localize(None).dt.normalize()
        last = m.sort_values("ts").groupby("date")["close"].last()
        y = ohlcv[ohlcv["ticker"] == tk].set_index("date")["close"]
        j = pd.concat([y, last], axis=1, keys=["yf", "db"]).dropna()
        if tk == "CZR":   # yfinance CZR = Eldorado before the 2020-07-20 merger
            j = j[j.index >= "2020-07-21"]
        rd = (j["yf"] / j["db"] - 1).abs()
        assert len(j) > 1000, tk
        assert rd.median() < 1e-3, tk
        assert (rd > 0.03).sum() == 0, (tk, rd.idxmax(), rd.max())
        checked += 1
    if checked == 0:
        pytest.skip("Databento minute cache not present")


def test_known_date_column(macro):
    assert "known_date_assumed" in macro.columns and "shutdown_risk_flag" in macro.columns
    kd = pd.to_datetime(macro["known_date_assumed"])
    assert ((kd - macro["date"]).dt.days == macro["release_lag_days_assumed"]).all()
    assert set(macro["shutdown_risk_flag"].unique()) <= {0, 1}


def test_unrate_has_no_oct_2025(macro):
    u = macro[macro["series_code"] == "UNRATE"]
    assert not (u["date"] == pd.Timestamp("2025-10-01")).any()
    assert len(u) == 140      # 2015-01..2026-09 minus the uncollected 2025-10 month


ALFRED_FIRST_RELEASE_PATH = DATA / "raw" / "tester2_alfred_first_release.csv"
# the round-2 tester's scan actually wrote one file per series (full day-by-day ALFRED scan,
# vintages 2015-01-15..2026-10-02); use those when the combined file is absent
ALFRED_PER_SERIES = sorted((DATA / "raw").glob("tester2_alfred_first_release_*.csv"))


def load_alfred_first_release():
    if ALFRED_FIRST_RELEASE_PATH.exists():
        return pd.read_csv(ALFRED_FIRST_RELEASE_PATH, parse_dates=["date", "first_release"])
    if ALFRED_PER_SERIES:
        return pd.concat([pd.read_csv(f, parse_dates=["date", "first_release"])
                          for f in ALFRED_PER_SERIES], ignore_index=True)
    return None


def test_release_lag_vs_alfred_first_release(macro):
    """For EVERY monthly obs (dev and holdout years), obs_date + release_lag_days_assumed must be
    on/after the true first-release date measured from ALFRED vintages, unless the row carries
    shutdown_risk_flag=1. Otherwise a later step would use a number before it was public."""
    import pandas_market_calendars as mcal
    fr = load_alfred_first_release()
    if fr is None:
        pytest.skip("ALFRED first-release scratch file not built")
    # BEA/BLS series only: FRED's UMCSENT was ingested with a delay vs. UMich's own public
    # release in some years (e.g. Mar-2018 final, public 2018-03-30, on FRED 2018-04-27), so
    # ALFRED overstates UMCSENT's real lag; UMCSENT is checked against the UMich calendar above.
    fr = fr[fr["series_code"].isin(["DSPIC96", "PSAVERT", "UNRATE"])]
    fr = fr[fr["first_release"] > pd.Timestamp("2015-01-20")]   # drop left-censored rows
    j = macro.merge(fr, on=["series_code", "date"], how="inner")
    assert len(j) > 400
    known = j["date"] + pd.to_timedelta(j["release_lag_days_assumed"], unit="D")
    # releases are 8:30 ET pre-open, so a value is usable at the first NYSE session on/after
    # known_date; allow a known_date that falls on a weekend/holiday right before the release
    sessions = pd.DatetimeIndex(mcal.get_calendar("NYSE").schedule("2015-01-01", "2026-12-31").index)
    usable = sessions[np.searchsorted(sessions.values, known.values.astype("datetime64[ns]"))]
    early = j[(np.asarray(usable) < j["first_release"].values) & (j["shutdown_risk_flag"] == 0)]
    assert early.empty, early[["series_code", "date", "release_lag_days_assumed",
                               "first_release"]].to_string()


# ================================================================== round-3 tester additions
# First-release dates re-queried by the round-3 tester directly from ALFRED
# (alfred.stlouisfed.org/graph/alfredgraph.csv?id=CODE&vintage_date=...):
#   DSPIC96/PSAVERT obs 2019-01-01: NaN in vintage 2019-03-28, present in 2019-03-29
#   DSPIC96/PSAVERT obs 2019-02-01: NaN in vintage 2019-04-26, present in 2019-04-29
# i.e. the 2018-19 shutdown backlog delayed Dec-2018 (2019-03-01), Jan-2019 (2019-03-29) and
# Feb-2019 (2019-04-29) -- while Oct/Nov-2018 were released on time (2018-11-29, 2018-12-21).
BEA_2019_FIRST_RELEASE = {"2018-12-01": "2019-03-01", "2019-01-01": "2019-03-29",
                          "2019-02-01": "2019-04-29"}


@pytest.mark.parametrize("code", ["DSPIC96", "PSAVERT"])
def test_2019_shutdown_backlog_rows_not_look_ahead(macro, code):
    """Dev-sample look-ahead guard: every BEA obs month whose real release came after
    known_date_assumed must carry shutdown_risk_flag=1."""
    bad = []
    for obs, rel in BEA_2019_FIRST_RELEASE.items():
        r = macro[(macro["series_code"] == code) & (macro["date"] == obs)].iloc[0]
        if pd.Timestamp(r["known_date_assumed"]) < pd.Timestamp(rel) and r["shutdown_risk_flag"] != 1:
            bad.append(f"{obs}: known_date_assumed {r['known_date_assumed']} < real release {rel}, flag=0")
    assert not bad, bad


# ICSA first-release dates from the round-3 tester's own day-by-day ALFRED scan (2025-09..2026-01)
ICSA_FIRST_RELEASE = {
    "2025-09-20": "2025-09-25", "2025-09-27": "2025-11-20", "2025-10-04": "2025-11-20",
    "2025-10-25": "2025-11-20", "2025-11-15": "2025-11-20", "2025-11-22": "2025-11-26",
    "2025-12-06": "2025-12-11",
}


def test_icsa_shutdown_flags_cover_late_weeks(macro):
    ic = macro[macro["series_code"] == "ICSA"].set_index("date")
    for obs, rel in ICSA_FIRST_RELEASE.items():
        r = ic.loc[pd.Timestamp(obs)]
        late = pd.Timestamp(r["known_date_assumed"]) < pd.Timestamp(rel)
        assert (not late) or r["shutdown_risk_flag"] == 1, (obs, r["known_date_assumed"], rel)


def test_macro_frequency_and_lags(macro):
    """Frequencies and the documented lag per series (guards against silent edits)."""
    g = macro.groupby("series_code").agg(freq=("frequency", "first"),
                                         lag=("release_lag_days_assumed", "first"))
    expect = {"DSPIC96": ("M", 62), "PSAVERT": ("M", 62), "UMCSENT": ("M", 33),
              "UNRATE": ("M", 41), "ICSA": ("W", 5), "GASREGW": ("W", 1), "T10Y2Y": ("D", 1),
              "VIXCLS": ("D", 1), "BAMLH0A0HYM2": ("D", 1), "DCOILWTICO": ("D", 14)}
    for code, (f, l) in expect.items():
        assert g.loc[code, "freq"] == f, code
        assert g.loc[code, "lag"] >= l, code   # lags may grow (more conservative), never shrink


def test_hk_and_fx_coverage(ohlcv):
    """Non-NYSE series: start on the first 2015 session, run to the end of the pull, and the
    HK names share ^HSI's trading calendar (+/- yfinance holiday artifacts)."""
    span = ohlcv.groupby("ticker")["date"].agg(["min", "max", "count"])
    for tk in ["0027.HK", "1928.HK", "2282.HK", "1128.HK", "^HSI", "CNY=X", "DX-Y.NYB",
               "CL=F", "^TNX", "^VIX", "MLCO", "PENN", "CHDN", "XLY"]:
        assert span.loc[tk, "min"] <= pd.Timestamp("2015-01-05"), tk
        assert span.loc[tk, "max"] >= pd.Timestamp("2026-09-30"), tk
    assert span.loc["JETS", "min"] == pd.Timestamp("2015-04-30")   # JETS ETF launch
    hsi = set(ohlcv.loc[ohlcv["ticker"] == "^HSI", "date"])
    for tk in ["0027.HK", "1928.HK", "2282.HK", "1128.HK"]:
        d = set(ohlcv.loc[ohlcv["ticker"] == tk, "date"])
        assert len(d ^ hsi) <= 40, (tk, len(d ^ hsi))
