"""
Tests for src/mft/kill_switch.py  (run from the project root:  python -m pytest -q sandbox/mft/kill/test_kill_switch.py)
Pure local checks: no network, no price data.
"""
import src  # noqa: F401  (first)

import numpy as np
import pandas as pd
import pytest

from src.mft import kill_switch as ks

ET = "America/New_York"


def T(s):
    """naive ET string -> tz-aware ET timestamp"""
    return pd.Timestamp(s, tz=ET)


def test_csv_matches_events_table():
    # the CSV on disk must be exactly what EVENTS builds (so nobody edits one and forgets the other)
    disk = pd.read_csv(ks.KILL_CSV, dtype=str, keep_default_na=False)
    built = ks.build_table().astype(str)
    pd.testing.assert_frame_equal(disk, built)


def test_contract_columns_and_basic_shape():
    ev = ks.load_events()
    assert list(ev.columns[:5]) == ["stock", "event", "announce_ts_et", "clear_ts_et", "source_url"]
    assert set(ev.stock) == set(ks.STOCKS)
    assert (pd.to_datetime(ev.clear_ts_et) > pd.to_datetime(ev.announce_ts_et)).all()
    assert (ev.source_url.str.startswith("http")).all()
    assert (ev.accessed == ks.ACCESSED).all()


def test_mgm_bid_boundaries():
    assert not ks.active("MGM", T("2026-06-01 08:13"))
    assert ks.active("MGM", T("2026-06-01 08:14"))           # start inclusive
    assert ks.active("MGM", T("2026-07-15 11:00"))
    assert ks.active("MGM", T("2026-09-23 18:05"))            # withdrawal evening
    assert ks.active("MGM", T("2026-09-24 15:59"))            # reaction day is still flat
    assert ks.active("MGM", T("2026-09-24 16:00"))            # reverse-bid window starts exactly where the bid window ends
    assert ks.active("MGM", T("2026-09-25 15:59"))
    assert not ks.active("MGM", T("2026-09-25 16:00"))        # end exclusive
    assert not ks.active("MGM", T("2026-09-28 10:00"))


def test_stock_specific_events_do_not_leak_to_other_stocks():
    for s in ("WYNN", "RRR", "BYD"):
        assert not ks.active(s, T("2026-07-15 11:00"))        # MGM bid
        assert not ks.active(s, T("2023-09-13 11:00"))        # MGM cyberattack
    assert ks.active("MGM", T("2023-09-13 11:00"))
    assert not ks.active("MGM", T("2023-09-11 21:59"))        # before the first dated source
    assert ks.active("MGM", T("2023-09-11 22:06"))
    assert ks.active("MGM", T("2023-09-21 15:59"))
    assert not ks.active("MGM", T("2023-09-21 16:00"))
    # Macau closures hit WYNN and MGM only
    for s in ("WYNN", "MGM"):
        assert ks.active(s, T("2022-07-12 11:00"))
    for s in ("RRR", "BYD"):
        assert not ks.active(s, T("2022-07-12 11:00"))


def test_nevada_closure_hits_all_four():
    for s in ks.STOCKS:
        assert not ks.active(s, T("2020-03-17 18:50"))
        assert ks.active(s, T("2020-03-17 18:51"))
        assert ks.active(s, T("2020-04-15 12:00"))
        assert ks.active(s, T("2020-06-04 15:59"))
        assert not ks.active(s, T("2020-06-04 16:00"))
        assert not ks.active(s, T("2020-06-05 10:00"))


def test_circuit_breaker_days():
    for s in ks.STOCKS:
        assert not ks.active(s, T("2020-03-09 09:34"))        # decision at 09:34 still sees a live market
        assert ks.active(s, T("2020-03-09 09:35"))
        assert ks.active(s, T("2020-03-09 15:59"))
        assert not ks.active(s, T("2020-03-09 16:00"))
        assert not ks.active(s, T("2020-03-10 10:00"))        # the day between breaker days is open
        assert not ks.active(s, T("2020-03-11 10:00"))
        assert ks.active(s, T("2020-03-12 10:00"))
        assert not ks.active(s, T("2020-03-13 10:00"))
        assert ks.active(s, T("2020-03-16 09:31"))
        assert not ks.active(s, T("2020-03-16 09:30"))


def test_timezone_handling():
    a = ks.active("MGM", pd.Timestamp("2026-06-01 08:14"))                              # naive = ET
    b = ks.active("MGM", T("2026-06-01 08:14"))
    c = ks.active("MGM", pd.Timestamp("2026-06-01 12:14", tz="UTC"))                    # 08:14 EDT = 12:14 UTC
    d = ks.active("MGM", pd.Timestamp("2026-06-01 12:13", tz="UTC"))
    assert a and b and c and not d
    # DST edges must not crash (ambiguous 01:30 on 2023-11-05, nonexistent 02:30 on 2023-03-12)
    assert ks.active("MGM", "2023-11-05 01:30") is False
    assert ks.active("MGM", "2023-03-12 02:30") is False


def test_unknown_ticker_raises_and_case_is_normalised():
    with pytest.raises(ValueError):
        ks.active("CZR", T("2026-06-01 10:00"))
    with pytest.raises(ValueError):
        ks.active_mask("SPY", pd.DatetimeIndex([T("2026-06-01 10:00")]))
    assert ks.active("mgm", T("2026-06-01 10:00"))
    with pytest.raises(ValueError):
        ks.active("MGM", pd.NaT)


def test_kill_flags_shape():
    f = ks.kill_flags(T("2020-03-18 10:00"))
    assert f == {"MGM": True, "WYNN": True, "RRR": True, "BYD": True}
    f = ks.kill_flags(T("2026-07-15 11:00"))
    assert f == {"MGM": True, "WYNN": False, "RRR": False, "BYD": False}


def test_vectorised_matches_scalar():
    # every minute around every window edge plus a coarse sweep of the whole period
    rng = []
    for s in ks.STOCKS:
        w = ks.windows(s)
        for a, b in zip(w.start_et, w.end_et):
            rng.append(pd.date_range(a - pd.Timedelta(minutes=3), a + pd.Timedelta(minutes=3), freq="min"))
            rng.append(pd.date_range(b - pd.Timedelta(minutes=3), b + pd.Timedelta(minutes=3), freq="min"))
    rng.append(pd.date_range("2018-05-01 09:30", "2026-09-29 15:59", freq="97min", tz=ET))
    idx = rng[0].append(rng[1:]).sort_values().unique()
    for s in ks.STOCKS:
        vec = ks.active_mask(s, idx)
        sca = np.array([ks.active(s, t) for t in idx])
        assert vec.dtype == bool and (vec == sca).all()
    # a tz-naive index is read as ET wall-clock time
    naive = pd.DatetimeIndex(["2026-06-01 08:13", "2026-06-01 08:14", "2026-09-25 15:59", "2026-09-25 16:00"])
    assert ks.active_mask("MGM", naive).tolist() == [False, True, True, False]
    assert len(ks.active_mask("WYNN", idx[:0])) == 0


def test_merged_windows_sorted_and_disjoint():
    for s in ks.STOCKS:
        w = ks.windows(s)
        assert (w.end_et > w.start_et).all()
        assert (w.start_et.iloc[1:].to_numpy() > w.end_et.iloc[:-1].to_numpy()).all()
    # MGM's bid window and the reverse-bid follow-up are glued into one merged window
    w = ks.windows("MGM")
    last = w.iloc[-1]
    assert last.start_et == T("2026-06-01 08:14") and last.end_et == T("2026-09-25 16:00")


def test_no_window_contains_a_session_before_its_announcement_time():
    # sanity on the no-look-ahead convention: nothing is active a minute before the earliest announcement of that stock
    ev = ks.load_events()
    for s in ks.STOCKS:
        first = pd.to_datetime(ev[ev.stock == s].announce_ts_et).min()
        assert not ks.active(s, first.tz_localize(ET) - pd.Timedelta(minutes=1))
        assert ks.active(s, first.tz_localize(ET))
