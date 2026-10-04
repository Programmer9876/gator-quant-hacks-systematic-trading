"""
Smoke tests for src/lib/calendar.py, src/lib/signals.py and src/lib/prices.py.

Everything here uses synthetic, in-memory data (no project data files required) so it
runs standalone while the real data/ and other src/lib modules are still being built by
other agents in parallel. Run with:  python -m pytest tests/test_lib_data_layer_smoke.py -q
"""
import numpy as np
import pandas as pd
import pytest

from src.config import DATA, TZ
from src.lib import calendar as cal
from src.lib import signals as sig
from src.lib.prices import PriceStore


# ============================================================== calendar.py

def test_trading_days_excludes_weekends_and_holidays():
    # 2024-01-01 is New Year's Day (holiday), 2024-01-06/07 is a weekend.
    days = cal.trading_days("2024-01-01", "2024-01-10")
    assert pd.Timestamp("2024-01-01") not in days
    assert pd.Timestamp("2024-01-06") not in days
    assert pd.Timestamp("2024-01-07") not in days
    assert pd.Timestamp("2024-01-02") in days
    assert list(days) == sorted(days)


def test_is_trading_day():
    assert cal.is_trading_day("2024-01-02") is True
    assert cal.is_trading_day("2024-01-01") is False  # holiday
    assert cal.is_trading_day("2024-01-06") is False  # Saturday


def test_next_prev_trading_day_roll_over_weekend():
    sat = pd.Timestamp("2024-01-06")
    assert cal.next_trading_day(sat) == pd.Timestamp("2024-01-08")
    assert cal.prev_trading_day(sat) == pd.Timestamp("2024-01-05")
    # include_self on an actual session returns that session
    assert cal.next_trading_day("2024-01-02", include_self=True) == pd.Timestamp("2024-01-02")
    assert cal.prev_trading_day("2024-01-02", include_self=True) == pd.Timestamp("2024-01-02")


def test_shift_trading_days():
    fri = pd.Timestamp("2024-01-05")
    assert cal.shift_trading_days(fri, 1) == pd.Timestamp("2024-01-08")
    assert cal.shift_trading_days(fri, -1) == pd.Timestamp("2024-01-04")
    assert cal.shift_trading_days(fri, 0) == fri
    # a non-session date is first rolled forward before shifting
    assert cal.shift_trading_days("2024-01-06", 0) == pd.Timestamp("2024-01-08")


def test_session_open_close_normal_and_early_close():
    open_t, close_t = cal.session_open_close("2024-01-05")
    assert (open_t.hour, open_t.minute) == (9, 30)
    assert (close_t.hour, close_t.minute) == (16, 0)
    assert str(open_t.tz) == TZ

    # Day after Thanksgiving 2024 is an NYSE early close (13:00 ET).
    _, early_close = cal.session_open_close("2024-11-29")
    assert (early_close.hour, early_close.minute) == (13, 0)

    with pytest.raises(ValueError):
        cal.session_open_close("2024-01-06")  # Saturday, not a session


# ============================================================== signals.py

def test_yoy_basic():
    months = [f"2023-{m:02d}" for m in range(1, 13)] + [f"2024-{m:02d}" for m in range(1, 13)]
    vals = list(range(1, 25))  # 1..24
    s = pd.Series(vals, index=months)
    out = sig.yoy(s)
    assert pd.isna(out["2023-06"])  # no data 12 months earlier
    # 2024-01 = month 13 (value 13) vs 2023-01 (value 1) -> 13/1 - 1 = 12
    assert out["2024-01"] == pytest.approx(12.0)
    # 2024-12 = value 24 vs 2023-12 = value 12 -> 24/12 - 1 = 1.0
    assert out["2024-12"] == pytest.approx(1.0)


def test_expanding_z_matches_manual_calc_and_respects_min_periods():
    vals = [10.0, 11.0, 9.0, 12.0, 8.0, 13.0, 7.0, 14.0]
    s = pd.Series(vals, index=[f"2024-{m:02d}" for m in range(1, 9)])
    z = sig.expanding_z(s, min_periods=3, past_only=True)

    assert z.iloc[:3].isna().all()  # hist has < 3 points -> NaN

    hist = np.array(vals[:3])  # strictly-before values for the 4th point (index 3)
    expected = (vals[3] - hist.mean()) / hist.std(ddof=1)
    assert z.iloc[3] == pytest.approx(expected)

    hist_full = np.array(vals[:-1])
    expected_last = (vals[-1] - hist_full.mean()) / hist_full.std(ddof=1)
    assert z.iloc[-1] == pytest.approx(expected_last)


def test_expanding_z_excludes_flagged_history():
    # OWNER DECISION #3 (notes/ENGINE_SPEC.md "OWNER DECISIONS"): expanding_z now validates that
    # its index is sorted "YYYY-MM" strings, so a plain positional range index is no longer
    # accepted -- use sorted "YYYY-MM" months instead (same 6 values, same relative order).
    months = [f"2024-{m:02d}" for m in range(1, 7)]
    vals = [10.0, 12.0, 100.0, 9.0, 11.0, 13.0]  # index 2 is a COVID-style outlier month
    excl = pd.Series([0, 0, 1, 0, 0, 0], index=months)
    s = pd.Series(vals, index=months)
    z = sig.expanding_z(s, min_periods=2, exclude=excl, past_only=True)

    # by position 4, hist (strictly before, excluding flagged) = [10,12,9] (index 2 dropped)
    hist = np.array([vals[0], vals[1], vals[3]])
    expected = (vals[4] - hist.mean()) / hist.std(ddof=1)
    assert z.iloc[4] == pytest.approx(expected)
    assert not np.isinf(z.iloc[4]) and not np.isnan(z.iloc[4])


def test_expanding_z_past_only_false_includes_current_point():
    # OWNER DECISION #3: "YYYY-MM" sorted index, not a plain positional range (see above).
    months = [f"2024-{m:02d}" for m in range(1, 5)]
    vals = [10.0, 11.0, 9.0, 12.0]
    s = pd.Series(vals, index=months)
    z_incl = sig.expanding_z(s, min_periods=2, past_only=False)
    hist = np.array(vals[:3])  # includes the current point at position 2
    expected = (vals[2] - hist.mean()) / hist.std(ddof=1)
    assert z_incl.iloc[2] == pytest.approx(expected)


def test_size_from_z_clips_and_nan_to_zero():
    assert sig.size_from_z(5.0, cap=2.0) == 2.0
    assert sig.size_from_z(-5.0, cap=2.0) == -2.0
    assert sig.size_from_z(1.0, cap=2.0) == 1.0
    assert sig.size_from_z(float("nan"), cap=2.0) == 0.0

    out = sig.size_from_z(pd.Series([5.0, -5.0, 0.5, np.nan]), cap=2.0)
    assert list(out) == [2.0, -2.0, 0.5, 0.0]


def test_threshold_position_contrarian_and_momentum():
    assert sig.threshold_position(-2.0, k=1.0, contrarian=True) == 1.0   # long
    assert sig.threshold_position(2.0, k=1.0, contrarian=True) == -1.0   # short
    assert sig.threshold_position(0.0, k=1.0, contrarian=True) == 0.0
    assert sig.threshold_position(float("nan"), k=1.0) == 0.0
    # momentum flips the signs
    assert sig.threshold_position(-2.0, k=1.0, contrarian=False) == -1.0
    assert sig.threshold_position(2.0, k=1.0, contrarian=False) == 1.0


# ============================================================== prices.py

@pytest.fixture(scope="module")
def sessions():
    # A full month of real NYSE sessions (no synthetic calendar needed) to build fixtures on.
    return cal.trading_days("2024-03-01", "2024-03-31")


def _mbar(ts, o, rth=True):
    return {"ts": ts, "open": o, "high": o, "low": o, "close": o, "volume": 1000, "rth": rth}


@pytest.fixture(scope="module")
def price_store(sessions):
    """A PriceStore built entirely from injected synthetic daily/minute DataFrames."""
    n = len(sessions)
    assert n >= 12, "need a full month of sessions for these fixtures"

    # ---- daily data: AAA follows close_t = 100 + t, open_t = close_t - 0.5 -------------
    aaa_daily = pd.DataFrame({
        "date": sessions,
        "ticker": "AAA",
        "open": [100 + t - 0.5 for t in range(n)],
        "high": [100 + t for t in range(n)],
        "low": [100 + t - 1 for t in range(n)],
        "close": [100 + t for t in range(n)],
        "adj_close": [100 + t for t in range(n)],
        "volume": 1_000_000,
        "dollar_volume": [(100 + t) * 1_000_000 for t in range(n)],
    })
    # AAA2: only used for the "symbol has no minute data at all" fallback case.
    aaa2_daily = pd.DataFrame({
        "date": [sessions[2]],
        "ticker": "AAA2",
        "open": [850.0], "high": [850.0], "low": [850.0], "close": [850.0],
        "adj_close": [850.0], "volume": [1_000_000], "dollar_volume": [850.0e6],
    })

    # ---- DDD / bench: alternating +2%/-2% daily returns, for sigma_adv -----------------
    rets = [0.0] + [0.02 if t % 2 else -0.02 for t in range(1, n)]
    ddd_close = 100.0 * np.cumprod([1 + r for r in rets])
    ddd_daily = pd.DataFrame({
        "date": sessions, "ticker": "DDD",
        "open": ddd_close, "high": ddd_close, "low": ddd_close, "close": ddd_close,
        "adj_close": ddd_close,
        "volume": [1000 * (t + 1) for t in range(n)],
        "dollar_volume": [1000 * (t + 1) * p for t, p in enumerate(ddd_close)],
    })

    # ---- SPYX (bench) and CCC with an exact, noise-free beta vs SPYX -------------------
    bench_close = 50.0 + 0.2 * np.arange(n)
    bench_ret = pd.Series(bench_close).pct_change().fillna(0.0).to_numpy()
    true_beta = 1.7
    ccc_close = 200.0 * np.cumprod(1 + true_beta * bench_ret)
    spyx_daily = pd.DataFrame({
        "date": sessions, "ticker": "SPYX",
        "open": bench_close, "high": bench_close, "low": bench_close, "close": bench_close,
        "adj_close": bench_close, "volume": 1_000_000,
        "dollar_volume": bench_close * 1_000_000,
    })
    ccc_daily = pd.DataFrame({
        "date": sessions, "ticker": "CCC",
        "open": ccc_close, "high": ccc_close, "low": ccc_close, "close": ccc_close,
        "adj_close": ccc_close, "volume": 1_000_000,
        "dollar_volume": ccc_close * 1_000_000,
    })

    daily = pd.concat([aaa_daily, aaa2_daily, ddd_daily, spyx_daily, ccc_daily], ignore_index=True)

    # ---- minute data for AAA, built around specific sessions to exercise every rule ----
    day_a = sessions[2]            # normal day: pre-market bar + several RTH bars
    day_nodata = sessions[3]       # no minute rows at all that day -> daily_open fallback
    day_partial = sessions[4]      # first RTH bar at 10:15 -> gap > 30 min -> fallback
    day_close = sessions[5]        # entry ts after the close -> rolls to the next session
    day_close_next = sessions[6]   # == cal.next_trading_day(day_close) by construction

    gap_idx = next(i for i in range(10, len(sessions))
                   if (sessions[i] - sessions[i - 1]).days > 1)
    day_fri = sessions[gap_idx - 1]
    day_mon = sessions[gap_idx]

    open_t, _ = cal.session_open_close(day_a)
    rows = [
        _mbar(open_t - pd.Timedelta(minutes=90), 999.0, rth=False),  # pre-market, must be ignored
        _mbar(open_t, 501.0),
        _mbar(open_t + pd.Timedelta(minutes=1), 502.0),
        _mbar(open_t + pd.Timedelta(minutes=2), 503.0),
    ]
    partial_open, _ = cal.session_open_close(day_partial)
    rows += [
        _mbar(partial_open + pd.Timedelta(minutes=45), 777.0),
        _mbar(partial_open + pd.Timedelta(minutes=46), 778.0),
    ]
    close_next_open, _ = cal.session_open_close(day_close_next)
    rows += [_mbar(close_next_open, 601.0)]
    mon_open, _ = cal.session_open_close(day_mon)
    rows += [_mbar(mon_open, 701.0)]
    # day_nodata deliberately has no rows at all.

    minute = {"AAA": pd.DataFrame(rows)}

    store = PriceStore(daily=daily, minute=minute)
    # stash the fixture dates on the store for the tests to reuse
    store._test_days = dict(
        day_a=day_a, day_nodata=day_nodata, day_partial=day_partial,
        day_close=day_close, day_close_next=day_close_next,
        day_fri=day_fri, day_mon=day_mon,
    )
    return store


def test_entry_price_exact_minute_match_and_rth_filter(price_store):
    d = price_store._test_days
    open_t, _ = cal.session_open_close(d["day_a"])
    price, fill_ts, source = price_store.entry_price("AAA", open_t)
    assert source == "1m"
    assert price == pytest.approx(501.0)  # not the 999.0 pre-market bar
    assert fill_ts == open_t


def test_entry_price_premarket_within_30min_uses_minute_bar(price_store):
    # ts a few minutes before the open (same session, not rolled): still within the 30-min
    # tolerance, so the day's own 09:30 bar is used.
    d = price_store._test_days
    open_t, _ = cal.session_open_close(d["day_a"])
    price, fill_ts, source = price_store.entry_price("AAA", open_t - pd.Timedelta(minutes=15))
    assert source == "1m"
    assert price == pytest.approx(501.0)
    assert fill_ts == open_t


def test_entry_price_premarket_far_before_open_rolls_to_0930_minute_bar(price_store):
    # ts well before the open (same session): per ENGINE_SPEC, pre-market is "outside RTH", so the
    # target is rolled UP to the session's 09:30 open before searching -- it does not keep
    # searching from the original (far pre-market) ts, which would spuriously treat a perfectly
    # good 09:30 bar as ">30 min away" and fall back to the daily open instead. (Fixed in
    # PriceStore.entry_price: "if ts is outside RTH roll to next session 09:30" applies to ANY
    # pre-market ts, not just ts already within 30 min of the open.)
    d = price_store._test_days
    day_a = d["day_a"]
    open_t, _ = cal.session_open_close(day_a)
    price, fill_ts, source = price_store.entry_price("AAA", open_t - pd.Timedelta(hours=1, minutes=30))
    assert source == "1m"
    assert price == pytest.approx(501.0)
    assert fill_ts == open_t


def test_entry_price_mid_minute_picks_next_bar(price_store):
    d = price_store._test_days
    open_t, _ = cal.session_open_close(d["day_a"])
    ts = open_t + pd.Timedelta(seconds=30)
    price, fill_ts, source = price_store.entry_price("AAA", ts)
    assert source == "1m"
    assert price == pytest.approx(502.0)
    assert fill_ts == open_t + pd.Timedelta(minutes=1)


def test_entry_price_falls_back_to_daily_open_when_no_minute_data(price_store, sessions):
    # ts is strictly AFTER this session's own open with no AAA minute bar anywhere nearby -- the
    # daily_open fallback must not resolve to THIS (already-elapsed) session's open, which would be
    # a fill stamped before the information was public. It rolls to the NEXT session's open instead
    # (PriceStore.entry_price's no-look-ahead rule; see notes/ENGINE_SPEC.md).
    d = price_store._test_days
    nodata_day = d["day_nodata"]
    next_day = cal.next_trading_day(nodata_day, include_self=False)
    t = sessions_index(sessions, next_day)
    open_t, _ = cal.session_open_close(nodata_day)
    next_open, _ = cal.session_open_close(next_day)
    price, fill_ts, source = price_store.entry_price("AAA", open_t + pd.Timedelta(minutes=30))
    assert source == "daily_open"
    assert price == pytest.approx(100 + t - 0.5)  # AAA's synthetic daily open for the NEXT session
    assert fill_ts == next_open


def test_entry_price_falls_back_when_gap_exceeds_30_minutes(price_store, sessions):
    d = price_store._test_days
    partial_day = d["day_partial"]
    t = sessions_index(sessions, partial_day)
    open_t, _ = cal.session_open_close(partial_day)
    price, fill_ts, source = price_store.entry_price("AAA", open_t)
    assert source == "daily_open"
    assert price == pytest.approx(100 + t - 0.5)
    assert fill_ts == open_t


def test_entry_price_after_close_rolls_to_next_session(price_store):
    d = price_store._test_days
    close_day = d["day_close"]
    _, close_t = cal.session_open_close(close_day)
    ts = close_t + pd.Timedelta(minutes=30)
    price, fill_ts, source = price_store.entry_price("AAA", ts)
    assert source == "1m"
    assert price == pytest.approx(601.0)
    next_open, _ = cal.session_open_close(d["day_close_next"])
    assert fill_ts == next_open


def test_entry_price_non_session_day_rolls_to_next_session(price_store):
    d = price_store._test_days
    sat = d["day_fri"] + pd.Timedelta(days=1)  # guaranteed non-trading calendar day
    assert not cal.is_trading_day(sat)
    ts = sat.tz_localize(TZ) + pd.Timedelta(hours=12)
    price, fill_ts, source = price_store.entry_price("AAA", ts)
    assert source == "1m"
    assert price == pytest.approx(701.0)
    mon_open, _ = cal.session_open_close(d["day_mon"])
    assert fill_ts == mon_open


def test_entry_price_symbol_with_no_minute_data_at_all(price_store):
    d = price_store._test_days
    open_t, _ = cal.session_open_close(d["day_a"])
    price, fill_ts, source = price_store.entry_price("AAA2", open_t)
    assert source == "daily_open"
    assert price == pytest.approx(850.0)
    assert fill_ts == open_t


def sessions_index(sessions, day):
    """Helper: position of `day` within the sessions fixture."""
    return list(sessions).index(day)


def test_close_and_adj_close(price_store, sessions):
    d = price_store._test_days
    day_a = d["day_a"]
    t = sessions_index(sessions, day_a)
    assert price_store.close("AAA", day_a) == pytest.approx(100 + t)
    assert price_store.adj_close("AAA", day_a) == pytest.approx(100 + t)
    with pytest.raises(KeyError):
        price_store.close("AAA", pd.Timestamp("1999-01-04"))


def test_daily_returns_matches_formula(price_store):
    r = price_store.daily_returns("AAA")
    expected = pd.Series([100 + t for t in range(len(r))], index=r.index).pct_change()
    pd.testing.assert_series_equal(r, expected, check_names=False)


def test_sigma_adv_uses_only_sessions_strictly_before_d(price_store, sessions):
    lookback = 6
    d_idx = 15
    d = sessions[d_idx]
    sigma, adv = price_store.sigma_adv("DDD", d, lookback=lookback)

    ddd = price_store._daily_df("DDD")
    full_rets = ddd["adj_close"].pct_change()
    expected_sigma = full_rets.iloc[d_idx - lookback: d_idx].std(ddof=1)
    expected_adv = ddd["dollar_volume"].iloc[d_idx - lookback: d_idx].mean()

    assert sigma == pytest.approx(expected_sigma)
    assert adv == pytest.approx(expected_adv)

    # The lookback window is the lookback sessions strictly before d: [d_idx-lookback, d_idx).
    # A window that included d itself ([d_idx-lookback+1, d_idx]) uses a different ADV
    # (dollar_volume strictly increases every session in this fixture), so this also confirms
    # d's own session did not leak into the result.
    leaked_adv = ddd["dollar_volume"].iloc[d_idx - lookback + 1: d_idx + 1].mean()
    assert adv != pytest.approx(leaked_adv)


def test_beta_recovers_exact_slope(price_store, sessions):
    d = sessions[18]
    beta = price_store.beta("CCC", "SPYX", d, lookback=10)
    assert beta == pytest.approx(1.7, rel=1e-6)


def test_lazy_load_without_injection_fails_clearly_when_file_missing():
    path = DATA / "ohlcv_daily.csv"
    if path.exists():
        pytest.skip("real data/ohlcv_daily.csv now exists (built by the parallel data job)")
    store = PriceStore()  # nothing injected -> lazy load on first use
    with pytest.raises(FileNotFoundError):
        store.close("AAA", pd.Timestamp("2024-01-02"))


# ------------------------------------------------------------------------------------------------
# ROUND 6
# ------------------------------------------------------------------------------------------------
def test_round6_expanding_z_rejects_an_exclude_that_cannot_line_up_with_s():
    """An exclude on a RangeIndex (a flag column taken straight off a DataFrame) or on month-end
    dates can never match s's 'YYYY-MM' labels: it must raise, never silently 'exclude nothing'."""
    months = [f"{2018 + i // 12}-{i % 12 + 1:02d}" for i in range(30)]
    s = pd.Series(np.arange(30, dtype=float), index=months)
    with pytest.raises(ValueError):
        sig.expanding_z(s, exclude=pd.Series([0] * 30))                                   # RangeIndex 0..29
    with pytest.raises(ValueError):
        sig.expanding_z(s, exclude=pd.Series([0] * 30, index=pd.date_range("2018-01-31", periods=30, freq="ME")))
    with pytest.raises(ValueError):
        sig.expanding_z(s, exclude=pd.Series([0] * 30, index=[m + "-01" for m in months]))   # 'YYYY-MM-DD'
    # a correctly labelled exclude (even a partial one) is fine
    ok = sig.expanding_z(s, exclude=pd.Series([1, 1], index=months[3:5]))
    assert len(ok) == 30


def test_round6_missing_price_data_is_both_a_keyerror_and_a_valueerror(price_store):
    """PriceStore raises MissingPriceData for a (symbol, session) it has no bar for. It is a
    LookupError (what engine.run_trades catches to skip just that trade) and still a KeyError /
    ValueError for older callers; its message is plain text (no KeyError quoting)."""
    from src.lib.prices import MissingPriceData
    with pytest.raises(MissingPriceData) as exc:
        price_store.close("AAA", pd.Timestamp("1999-01-04"))
    assert isinstance(exc.value, KeyError) and isinstance(exc.value, ValueError) and isinstance(exc.value, LookupError)
    assert str(exc.value).startswith("No daily bar for AAA")
    with pytest.raises(ValueError, match="No daily price data for AAA on/after 2099-01-02"):
        price_store.entry_price("AAA", pd.Timestamp("2099-01-01 17:00", tz=TZ))
    with pytest.raises(LookupError):
        price_store.adj_close("NOPE", pd.Timestamp("2024-01-02"))
