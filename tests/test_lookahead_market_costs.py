"""
Look-ahead audit, lens "market_costs" (results/lookahead_audit/market_costs.md).

Scope: src/step0f_market_data.py, src/step0g_databento.py, src/lib/prices.py, src/lib/costs.py and
data/{ohlcv_daily,prices_daily,macro_daily,market_macro_monthly,corporate_actions,half_spread,
databento_coverage}.csv (+ the Databento 1-minute parquet files PriceStore reads).

Normal tests confirm a timing rule holds on the REAL data. Tests marked
xfail(strict=True, reason="LA-market_costs-<n>: ...") demonstrate a leak found by the audit; they
are expected to fail until the owning job fixes it (strict=True makes the suite go red the moment a
fix lands, so the marker gets removed deliberately).

Every test reads only local files (no network) and skips if a file is missing.
"""
import re

import numpy as np
import pandas as pd
import pytest

from src.config import DATA, RAW_DB, DEV_END, TZ
from src.lib import calendar as cal

OHLCV = DATA / "ohlcv_daily.csv"
FACTORS = DATA / "factors_monthly.csv"
CATALOG = DATA / "factor_catalog.csv"
HALF_SPREAD = DATA / "half_spread.csv"
MACRO = DATA / "macro_daily.csv"
TABLES = DATA.parent / "results" / "tables"
PRIMARY = ("A", "B_live", "C20")


def _need(*paths):
    for p in paths:
        if not p.exists():
            pytest.skip(f"missing {p}")


_daily_cache = {}


def _daily():
    _need(OHLCV)
    if "d" not in _daily_cache:
        _daily_cache["d"] = pd.read_csv(OHLCV, parse_dates=["date"])
    return _daily_cache["d"]


def _raw_close(tk, day):
    d = _daily()
    r = d[(d["ticker"] == tk) & (d["date"] == pd.Timestamp(day))]
    assert len(r) == 1, (tk, day)
    return float(r["close"].iloc[0])


def _factor(col, month):
    _need(FACTORS)
    f = pd.read_csv(FACTORS, usecols=["month", col])
    v = f.loc[f["month"] == month, col]
    assert len(v) == 1, (col, month)
    return float(v.iloc[0])


# =============================================================================================
# (2) Databento 1-minute bars: ts is the bar START, in ET, DST-correct
# =============================================================================================
def _minute(sym, cols=("ts", "open", "close", "volume", "rth")):
    p = RAW_DB / "ohlcv-1m" / f"{sym}.parquet"
    _need(p)
    df = pd.read_parquet(p, columns=list(cols))
    return df[df["ts"] < pd.Timestamp("2025-01-01", tz=TZ)]


def test_minute_bars_are_labelled_by_bar_start():
    """WYNN is Nasdaq-listed, so its opening cross prints at 09:30:00 and its closing cross at
    16:00:00. With bar-START labels the 09:30 bar carries the opening cross and the 16:00 bar the
    closing cross (16:00 bar open == official close). With bar-END labels both would appear one
    label later (09:31 / 16:01). This pins the convention PriceStore.entry_price relies on
    ("first bar whose OPEN time >= ts")."""
    df = _minute("WYNN")
    hm = df["ts"].dt.strftime("%H:%M")
    med = df.groupby(hm)["volume"].median()
    assert med["09:30"] > 5 * med["09:29"] and med["09:30"] > 5 * med["09:31"]
    assert med["16:00"] > 50 * max(float(med.get("16:01", 1.0)), 1.0)
    b16 = df[hm == "16:00"].copy()
    b16["date"] = b16["ts"].dt.tz_localize(None).dt.normalize()
    d = _daily()
    j = b16.merge(d[d["ticker"] == "WYNN"], on="date", suffixes=("_1m", "_d"))
    match = ((j["open_1m"] / j["close_d"] - 1).abs() < 5e-5).mean()
    assert match > 0.8, f"16:00 bar open == official close on only {match:.1%} of days"


def test_minute_timestamps_are_et_and_dst_correct():
    """First RTH bar of every session is 09:30 ET in both EST and EDT halves of the year (a UTC or
    DST mistake would push half the year to 08:30 or 10:30)."""
    df = _minute("WYNN", cols=("ts", "rth"))
    assert str(df["ts"].dt.tz) == TZ
    rth = df[df["rth"]]
    first = rth.groupby(rth["ts"].dt.date)["ts"].min()
    off = first.map(lambda x: x.utcoffset().total_seconds() / 3600)
    tod = first.dt.strftime("%H:%M")
    for o in (-4.0, -5.0):
        share = float((tod[off == o] == "09:30").mean())
        assert share > 0.99, (o, share)


# =============================================================================================
# (2)+(3) fills never precede the information time (real data, minute AND daily-open fallback)
# =============================================================================================
_INFO_TIMES = ["08:00", "09:30", "10:15", "12:59", "13:30", "16:59", "17:00"]
_INFO_DAYS = [
    "2016-06-01", "2017-02-21", "2017-11-24",          # pre-Databento: daily-open fallback only
    "2018-04-30", "2018-05-01",                         # Databento start boundary
    "2018-11-23", "2019-07-03", "2019-12-24",           # early closes (13:00)
    "2020-03-16", "2022-02-25", "2024-03-08", "2024-03-11",  # volatile day, DST change
    "2024-11-29", "2024-12-24", "2024-12-27",
    "2019-07-06",                                       # Saturday
]


@pytest.mark.parametrize("sym", ["MGM", "WYNN", "RRR", "BYD"])
def test_entry_fill_never_before_info_and_inside_session(sym):
    from src.lib.prices import PriceStore
    _need(OHLCV)
    store = PriceStore()  # real files: data/ohlcv_daily.csv + Databento 1m parquet
    n = 0
    for day in _INFO_DAYS:
        for hm in _INFO_TIMES:
            info = pd.Timestamp(f"{day} {hm}", tz=TZ)
            if sym == "RRR" and info < pd.Timestamp("2016-04-27", tz=TZ):
                continue  # listing handled in its own test
            px, fill_ts, src = store.entry_price(sym, info)
            assert fill_ts >= info, (sym, str(info), str(fill_ts), src)
            sess = pd.Timestamp(fill_ts.date())
            assert cal.is_trading_day(sess)
            o, c = cal.session_open_close(sess)
            assert o <= fill_ts < c, (sym, str(info), str(fill_ts), "fill outside its session's RTH")
            if fill_ts < pd.Timestamp("2018-05-01", tz=TZ):
                assert src == "daily_open"
            n += 1
    assert n > 50


def test_pre2018_daily_open_fallback_is_next_session_open():
    """D3 info at 17:00 ET -> next session's daily OPEN (pre-Databento); an intraday info time
    rolls to the NEXT session, never today's already-printed open."""
    from src.lib.prices import PriceStore
    store = PriceStore()
    px, ts, src = store.entry_price("MGM", pd.Timestamp("2017-02-21 17:00", tz=TZ))
    assert src == "daily_open" and ts == pd.Timestamp("2017-02-22 09:30", tz=TZ)
    d = _daily()
    assert px == pytest.approx(float(d[(d.ticker == "MGM") & (d.date == "2017-02-22")]["open"].iloc[0]))
    px, ts, src = store.entry_price("MGM", pd.Timestamp("2017-03-01 10:00", tz=TZ))
    assert src == "daily_open" and ts == pd.Timestamp("2017-03-02 09:30", tz=TZ)


# =============================================================================================
# (4) cost inputs: sigma / ADV / beta windows are strictly past; ADV is as-traded dollars
# =============================================================================================
def _perturbed_store(d0):
    from src.lib.prices import PriceStore
    d = _daily()
    sub = d[d["ticker"].isin(["MGM", "SPY"])].copy()
    base = PriceStore(daily=sub, minute={})
    pert = sub.copy()
    m = pert["date"] >= pd.Timestamp(d0)          # same day AND every later day
    rng = np.random.default_rng(0)
    pert.loc[m, "adj_close"] *= rng.uniform(0.5, 1.5, int(m.sum()))
    pert.loc[m, "dollar_volume"] *= rng.uniform(0.1, 10.0, int(m.sum()))
    return base, PriceStore(daily=pert, minute={})


@pytest.mark.parametrize("d0", ["2017-02-22", "2020-03-23", "2024-12-02"])
def test_sigma_adv_and_beta_ignore_same_day_and_future_rows(d0):
    base, pert = _perturbed_store(d0)
    s0, a0 = base.sigma_adv("MGM", pd.Timestamp(d0))
    s1, a1 = pert.sigma_adv("MGM", pd.Timestamp(d0))
    assert s0 == pytest.approx(s1, rel=1e-12) and a0 == pytest.approx(a1, rel=1e-12)
    assert base.beta("MGM", "SPY", pd.Timestamp(d0)) == pytest.approx(
        pert.beta("MGM", "SPY", pd.Timestamp(d0)), rel=1e-12)


def test_adv_uses_as_traded_close_times_as_traded_volume():
    """ADV comes from dollar_volume = unadjusted close x as-traded volume (not adj_close, not
    split-adjusted shares). CHDN's 3:1 split (2019-01-28) must show as a ~3x drop in the raw close."""
    d = _daily()
    assert np.allclose(d["dollar_volume"], d["close"] * d["volume"], rtol=1e-9, equal_nan=True)
    pre, post = _raw_close("CHDN", "2019-01-25"), _raw_close("CHDN", "2019-01-28")
    assert 2.5 < pre / post < 3.5


def test_half_spread_measurement_days_are_dev_only():
    """D20/D40: every half-spread measurement day is on or before DEV_END."""
    _need(HALF_SPREAD)
    hs = pd.read_csv(HALF_SPREAD)
    for _, r in hs.iterrows():
        days = [pd.Timestamp(x) for x in str(r["days_used"]).split(";") if re.match(r"\d{4}-\d{2}-\d{2}", x)]
        assert days, r["symbol"]
        assert max(days) <= pd.Timestamp(DEV_END)


# =============================================================================================
# (5) listing dates / survivorship
# =============================================================================================
def test_rrr_has_no_rows_before_listing_and_no_primary_trade_precedes_it():
    """Red Rock Resorts began trading on Nasdaq 2016-04-27. No price row, fill or primary trade
    may exist before that."""
    from src.lib.prices import PriceStore
    d = _daily()
    assert d.loc[d.ticker == "RRR", "date"].min() == pd.Timestamp("2016-04-27")
    store = PriceStore()
    _px, ts, _src = store.entry_price("RRR", pd.Timestamp("2016-02-01 17:00", tz=TZ))
    assert ts >= pd.Timestamp("2016-04-27 09:30", tz=TZ)   # rolls forward, never invents a price
    for s in PRIMARY:
        p = TABLES / f"trades_planned_{s}.csv"
        if p.exists():
            t = pd.read_csv(p)
            assert pd.to_datetime(t["entry_session"]).min() > pd.Timestamp("2016-04-27"), s


# =============================================================================================
# macro_daily.csv release-lag rule vs ALFRED first releases (cached by an earlier tester)
# =============================================================================================
_ALFRED = {c: DATA / "raw" / f"tester2_alfred_first_release_{c}.csv" for c in
           ("UNRATE", "UMCSENT", "DSPIC96", "PSAVERT")}
# UMCSENT obs 2018-03: FRED ingested the value on 2018-04-27, but UMich published the March-2018
# final on 2018-03-30, before known_date_assumed (2018-04-03) -- documented in step0f's header.
_DOCUMENTED_OUTLIERS = {("UMCSENT", pd.Timestamp("2018-03-01"))}


def _macro_vs_alfred():
    _need(MACRO, *_ALFRED.values())
    md = pd.read_csv(MACRO, parse_dates=["date", "known_date_assumed"])
    out = []
    for code, p in _ALFRED.items():
        a = pd.read_csv(p, parse_dates=["date", "first_release"])
        m = md[md.series_code == code].merge(a[["date", "first_release"]], on="date")
        m = m[(m.date >= "2015-01-01") & (m.date <= DEV_END) & (m.shutdown_risk_flag == 0)]
        m = m[[(code, d) not in _DOCUMENTED_OUTLIERS for d in m.date]]
        out.append(m.assign(code=code))
    return pd.concat(out, ignore_index=True)


def test_macro_known_date_never_a_trading_session_early():
    """No unflagged dev-period row lets a session open BEFORE the real first release (releases are
    08:30 ET for BLS/BEA, 10:00 ET for UMich, so for UMCSENT the known date must be strictly after
    the release day)."""
    m = _macro_vs_alfred()
    for _, r in m.iterrows():
        k_sess = cal.next_trading_day(r.known_date_assumed, include_self=True)
        rel_sess = cal.next_trading_day(r.first_release, include_self=True)
        if r.code == "UMCSENT":
            assert r.known_date_assumed > r.first_release, (r.code, r.date)
        else:
            assert k_sess >= rel_sess, (r.code, str(r.date.date()), str(r.known_date_assumed.date()),
                                        str(r.first_release.date()))


@pytest.mark.xfail(strict=True, reason="LA-market_costs-5: DSPIC96/PSAVERT obs 2015-06 known_date_assumed "
                                       "2015-08-02 is one calendar day before the 2015-08-03 first release "
                                       "(Sunday; zero trading sessions affected)")
def test_macro_known_date_not_before_first_release_calendar_day():
    m = _macro_vs_alfred()
    early = m[m.known_date_assumed < m.first_release]
    assert early.empty, early[["code", "date", "known_date_assumed", "first_release"]].to_string()


# =============================================================================================
# LEAKS (strict xfail)
# =============================================================================================
@pytest.mark.xfail(strict=True, reason="LA-market_costs-1: market_macro_monthly/factors_monthly month-end "
                                       "'levels' are yfinance ADJUSTED closes; XLY's 2025-12-05 2:1 split "
                                       "(holdout era) halves every dev-period mkt_XLY_level")
def test_month_end_level_xly_is_as_traded():
    assert _factor("mkt_XLY_level", "2024-12") == pytest.approx(_raw_close("XLY", "2024-12-31"), rel=0.02)


@pytest.mark.xfail(strict=True, reason="LA-market_costs-1: mkt_CHDN_level for 2016 embeds the 2019 3:1 and "
                                       "2023 2:1 splits (adjusted close used as a level)")
def test_month_end_level_chdn_is_as_traded():
    assert _factor("mkt_CHDN_level", "2016-06") == pytest.approx(_raw_close("CHDN", "2016-06-30"), rel=0.02)


@pytest.mark.xfail(strict=True, reason="LA-market_costs-1: dividend-adjusted month-end levels embed "
                                       "dividends paid after the month, incl. 2025-26 dividends inside "
                                       "dev-period values (WYNN 2024-12 level = 0.983 x as-traded close)")
def test_month_end_level_wynn_has_no_future_dividends():
    assert _factor("mkt_WYNN_level", "2024-12") == pytest.approx(_raw_close("WYNN", "2024-12-31"), rel=1e-3)


@pytest.mark.xfail(strict=True, reason="LA-market_costs-2: step0s extra_*_level uses yfinance split-adjusted "
                                       "'Close'; Wheels Up's 2023-06 1:10 and 2026-04 1:20 reverse splits "
                                       "inflate dev-period extra_UP_level ~200x")
def test_extra_up_level_is_as_traded_scale():
    # Wheels Up traded in single digits (as-traded) through 2021-12; a value in the hundreds can only
    # come from back-applying the later reverse splits.
    assert _factor("extra_UP_level", "2021-12") < 20


@pytest.mark.xfail(strict=True, reason="LA-market_costs-3: yfinance 'CZR' before 2020-07-21 is Eldorado "
                                       "Resorts (today's CZR, renamed after the merger), not the Caesars "
                                       "Entertainment that traded as CZR then; factor_catalog does not say so")
def test_czr_factor_pre_merger_identity_is_flagged_or_blank():
    _need(CATALOG)
    cat = pd.read_csv(CATALOG).set_index("factor")["description"].astype(str)
    flagged = any(re.search(r"Eldorado|\bERI\b", cat.get(c, "")) for c in ("mkt_CZR_level", "mkt_CZR_mret"))
    blank = np.isnan(_factor("mkt_CZR_level", "2018-06"))
    assert flagged or blank


@pytest.mark.xfail(strict=True, reason="LA-market_costs-4: data/half_spread.csv is one pooled median over "
                                       "20 days 2018-11..2024-10, applied to every primary trade, so trades "
                                       "pay a spread measured on days after their entry")
def test_half_spread_measured_before_each_primary_trade():
    _need(HALF_SPREAD)
    hs = pd.read_csv(HALF_SPREAD)
    last_day = max(pd.Timestamp(x) for x in str(hs["days_used"].iloc[0]).split(";"))
    for s in PRIMARY:
        p = TABLES / f"trades_planned_{s}.csv"
        _need(p)
        e = pd.to_datetime(pd.read_csv(p)["entry_session"])
        assert (e > last_day).all(), f"{s}: {(e <= last_day).sum()} trades enter before the last measurement day"
