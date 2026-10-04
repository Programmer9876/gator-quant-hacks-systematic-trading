"""
Independent verifier tests for src/mft/kill_switch.py (contract C5).
Focus: every event has a real cited source and an announcement time, and active() is never on before the announcement.
Run from the project root:  python -m pytest -q tests/test_mft_mft_kill.py

The "verified earliest public time" table below was checked by the verifier on 2026-10-03 by opening the cited pages
(Fortune, Carson Now, NBC News, Investing.com, SEC EDGAR) and, for the MGM bid, the Databento MGM pre-market minute bars.
"""
import src  # noqa: F401  (first: memory cap)

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import ROOT
from src.lib.calendar import is_trading_day, EARLY_CLOSES
from src.mft import kill_switch as ks

ET = "America/New_York"
MIN = pd.Timedelta(minutes=1)
NS = pd.Timedelta(1, "ns")
MINUTES = ROOT / "data" / "raw" / "databento" / "ohlcv-1m"


def T(s):
    """naive ET string -> tz-aware ET timestamp"""
    return pd.Timestamp(s, tz=ET)


@pytest.fixture(scope="module")
def ev():
    return ks.load_events()


def _other_windows_cover(ev, stock, row_idx, t):
    """True if some OTHER row of the same stock covers time t (then active(t) may legitimately be True)."""
    for j, r in ev[ev.stock == stock].iterrows():
        if j == row_idx:
            continue
        if T(r.announce_ts_et) <= t < T(r.clear_ts_et):
            return True
    return False


def _bars(symbol, start, end):
    """Minute bars of one symbol in [start, end) without loading the whole file."""
    p = MINUTES / f"{symbol}.parquet"
    if not p.exists():
        pytest.skip(f"no minute file {p}")
    return pd.read_parquet(p, filters=[("ts", ">=", T(start)), ("ts", "<", T(end))]).sort_values("ts")


# ---------------------------------------------------------------- contract shape and citations
def test_contract_columns_stocks_and_parse(ev):
    assert list(ev.columns[:5]) == ["stock", "event", "announce_ts_et", "clear_ts_et", "source_url"]
    assert set(ev.stock) <= set(ks.STOCKS) and set(ev.stock) == set(ks.STOCKS)
    a = pd.to_datetime(ev.announce_ts_et, format="%Y-%m-%d %H:%M")
    c = pd.to_datetime(ev.clear_ts_et, format="%Y-%m-%d %H:%M")
    assert (c > a).all()
    # no duplicate (stock, event_id) rows
    assert not ev.duplicated(["stock", "event_id"]).any()


def test_every_row_has_a_real_looking_citation_and_access_date(ev):
    for _, r in ev.iterrows():
        assert r.source_url.startswith("https://"), r.event_id
        assert " " not in r.source_url and "|" not in r.source_url, r.event_id
        assert r.accessed == "2026-10-03", r.event_id
        assert len(r.announce_basis) > 20, r.event_id        # each time has a stated basis
        assert r.event.strip(), r.event_id


def test_csv_on_disk_equals_events_table(ev):
    built = ks.build_table().astype(str)
    pd.testing.assert_frame_equal(ev.reset_index(drop=True), built.reset_index(drop=True))


def test_required_events_present(ev):
    ids = set(zip(ev.stock, ev.event_id))
    assert ("MGM", "MGM_BID_2026") in ids
    assert ("MGM", "MGM_CYBER_2023") in ids
    for s in ks.STOCKS:
        assert (s, "NV_CLOSURE_2020") in ids
        for cb in ("CB_2020_03_09", "CB_2020_03_12", "CB_2020_03_16", "CB_2020_03_18"):
            assert (s, cb) in ids


# ---------------------------------------------------------------- no look-ahead: never on before the announcement
def test_off_one_minute_and_one_ns_before_each_announcement(ev):
    for i, r in ev.iterrows():
        a = T(r.announce_ts_et)
        for t in (a - MIN, a - NS):
            if not _other_windows_cover(ev, r.stock, i, t):
                assert not ks.active(r.stock, t), (r.stock, r.event_id, t)
        assert ks.active(r.stock, a), (r.stock, r.event_id)               # start inclusive
        c = T(r.clear_ts_et)
        assert ks.active(r.stock, c - NS), (r.stock, r.event_id)          # still on just before clear
        if not _other_windows_cover(ev, r.stock, i, c):
            assert not ks.active(r.stock, c), (r.stock, r.event_id)       # end exclusive


# verified earliest public time (ET) per event; announce must be at or after it (late = safe, early = look-ahead)
VERIFIED_PUBLIC = {
    "MACAU_CLOSURE_2020": "2020-02-04 07:47",   # Fortune, "February 4, 2020, 7:47 AM ET"
    "NV_CLOSURE_2020": "2020-03-17 18:51",      # Carson Now, 3:51 pm Pacific
    "CB_2020_03_09": "2020-03-09 09:34",        # Level-1 halt triggered 09:34 ET
    "CB_2020_03_12": "2020-03-12 09:35",        # 09:35 ET
    "CB_2020_03_16": "2020-03-16 09:30",        # at the open
    "CB_2020_03_18": "2020-03-18 12:56",        # 12:56 ET
    "MACAU_CLOSURE_2022": "2022-07-09 00:00",   # VOA, Saturday 2022-07-09 (Macau time = earlier in ET)
    "MGM_CYBER_2023": "2023-09-11 22:06",       # NBC News, "10:06 PM EDT"
    "MGM_BID_2026": "2026-06-01 08:01",         # Databento MGM pre-market: 43.95 -> 48.50 in the 08:01 bar
    "WYNN_SCANDAL_2018": "2018-01-26 09:30",    # WSJ during the 2018-01-26 session (CNBC same day)
}


def test_announce_not_before_verified_public_time(ev):
    for _, r in ev.iterrows():
        if r.event_id in VERIFIED_PUBLIC:
            assert T(r.announce_ts_et) >= T(VERIFIED_PUBLIC[r.event_id]), (r.stock, r.event_id)


def test_specific_boundary_sessions():
    # cyber attack: the 2023-09-11 session must NOT be killed (earliest dated source is 22:06), 09-12 open must be
    assert not ks.active("MGM", T("2023-09-11 15:59"))
    assert ks.active("MGM", T("2023-09-12 09:30"))
    assert not ks.active("MGM", T("2023-09-21 16:00"))
    # bid: Friday before is free, Monday open is killed, whole bid period killed, withdrawal reaction day killed
    assert not ks.active("MGM", T("2026-05-29 15:59"))
    assert ks.active("MGM", T("2026-06-01 09:30"))
    for d in pd.bdate_range("2026-06-01", "2026-09-25"):
        assert ks.active("MGM", T(d.strftime("%Y-%m-%d") + " 12:00")), d
    assert not ks.active("MGM", T("2026-09-25 16:00"))
    # the bid never kills the other stocks
    for s in ("WYNN", "RRR", "BYD"):
        assert not ks.active(s, T("2026-07-15 12:00"))
    # Nevada: 03-17 session itself (before 18:51) not killed
    for s in ks.STOCKS:
        assert not ks.active(s, T("2020-03-17 15:59"))
        assert ks.active(s, T("2020-03-18 09:30"))
        assert not ks.active(s, T("2020-06-05 09:30"))
    # circuit breaker 03-09: minute before the halt is free, rest of the day killed, next morning free
    assert not ks.active("BYD", T("2020-03-09 09:34"))
    assert ks.active("BYD", T("2020-03-09 15:59"))
    assert not ks.active("BYD", T("2020-03-10 09:30"))


def test_clear_rule_uses_only_already_public_resolution(ev):
    for _, r in ev.iterrows():
        c = pd.Timestamp(r.clear_ts_et)
        assert c.strftime("%H:%M") == "16:00" and is_trading_day(c.normalize()), r.event_id
        if r.clear_rule == "after_next_full_session":
            res = pd.Timestamp(r.resolution_ts_et)
            day = c.normalize()
            # clear-day open is at/after the all-clear, and no earlier session also opened after it
            assert day + pd.Timedelta(hours=9, minutes=30) >= res, r.event_id
            prev = pd.bdate_range(res.normalize(), day - pd.Timedelta(days=1))
            for p in prev:
                if is_trading_day(p):
                    assert p + pd.Timedelta(hours=9, minutes=30) < res, (r.event_id, p)
        else:
            assert c.normalize() == pd.Timestamp(r.announce_ts_et).normalize(), r.event_id


def test_reconciles_with_project_corporate_events(ev):
    ce = pd.read_csv(ROOT / "data" / "corporate_events.csv", dtype=str, keep_default_na=False)
    bid = ce[(ce.ticker == "MGM") & ce.event.str.contains("take-private")].iloc[0]
    row = ev[ev.event_id == "MGM_BID_2026"].iloc[0]
    # the kill switch starts no later than v1's 11:39 confirmation and ends after the recorded withdrawal date
    assert T(row.announce_ts_et) <= T(bid.announced_date + " " + bid.announced_time_et)
    assert pd.Timestamp(row.clear_ts_et).normalize() > pd.Timestamp(bid.end_date)


# ---------------------------------------------------------------- time zones, vector path, interface
def test_timezone_equivalence():
    t_et = T("2023-09-11 22:06")
    assert ks.active("MGM", t_et)
    assert ks.active("MGM", t_et.tz_convert("UTC"))
    assert ks.active("MGM", pd.Timestamp("2023-09-12 02:06", tz="UTC"))
    assert not ks.active("MGM", pd.Timestamp("2023-09-12 02:05", tz="UTC"))
    assert ks.active("MGM", "2023-09-11 22:06")          # naive = ET
    assert not ks.active("MGM", "2023-09-11 22:05")
    # winter (EST) event: Macau 2020-02-04 07:47 EST = 12:47 UTC
    assert ks.active("WYNN", pd.Timestamp("2020-02-04 12:47", tz="UTC"))
    assert not ks.active("WYNN", pd.Timestamp("2020-02-04 12:46", tz="UTC"))


def test_mask_matches_scalar_on_dense_grid(ev):
    rng = np.random.default_rng(0)
    pts = []
    for _, r in ev.iterrows():
        for base in (r.announce_ts_et, r.clear_ts_et):
            b = T(base)
            pts += [b + k * MIN for k in range(-3, 4)] + [b - NS, b + NS]
    lo, hi = T("2018-01-01").value, T("2026-10-01").value
    pts += [pd.Timestamp(int(x), tz="UTC").tz_convert(ET) for x in rng.integers(lo, hi, 3000)]
    idx = pd.DatetimeIndex(pts)
    for s in ks.STOCKS:
        m = ks.active_mask(s, idx)
        assert m.dtype == bool and len(m) == len(idx)
        assert m.tolist() == [ks.active(s, t) for t in idx], s
        # naive index read as ET gives the same answer
        assert ks.active_mask(s, idx.tz_localize(None)).tolist() == m.tolist(), s


def test_interface_errors_and_kill_flags():
    with pytest.raises(ValueError):
        ks.active("CZR", T("2026-07-01 12:00"))
    with pytest.raises(ValueError):
        ks.active("MGM", pd.NaT)
    assert ks.active("mgm", T("2026-07-01 12:00")) is True        # case-insensitive, returns a real bool
    f = ks.kill_flags(T("2026-07-01 12:00"))
    assert f == {"MGM": True, "WYNN": False, "RRR": False, "BYD": False}


def test_plugs_into_inventory_risk_overrides():
    inv = pytest.importorskip("src.bot.inventory")
    desired = {("A", "MGM"): 100000.0, ("weekly", "MGM"): -50000.0, ("A", "WYNN"): 70000.0}
    out = inv.risk_overrides(desired, {}, ks.kill_flags(T("2026-07-01 12:00")))
    assert out[("A", "MGM")] == 0.0 and out[("weekly", "MGM")] == 0.0 and out[("A", "WYNN")] == 70000.0
    out2 = inv.risk_overrides(desired, {}, ks.kill_flags(T("2026-05-29 12:00")))
    assert out2 == desired


# ---------------------------------------------------------------- data cross-checks (read small slices only)
def test_mgm_bid_was_public_before_announce_in_premarket_bars():
    b = _bars("MGM", "2026-06-01 04:00", "2026-06-01 09:30")
    pre = b[b.ts < T("2026-06-01 08:00")]
    jump = b[(b.ts >= T("2026-06-01 08:00")) & (b.ts < T("2026-06-01 08:14"))]
    assert len(jump) > 0 and jump.high.max() > 1.08 * pre.close.iloc[-1]   # price discovery before 08:14
    assert not ks.active("MGM", T("2026-06-01 08:00"))                      # yet switch is not on earlier than the source


@pytest.mark.parametrize("day,announce", [("2020-03-09", "09:35"), ("2020-03-12", "09:36"),
                                          ("2020-03-16", "09:31"), ("2020-03-18", "12:57")])
def test_circuit_breaker_start_is_first_missing_spy_minute(day, announce):
    b = _bars("SPY", f"{day} 09:30", f"{day} 16:00")
    ts = set(b.ts)
    a = T(f"{day} {announce}")
    assert a not in ts and (a - MIN) in ts            # halt began during the previous minute
    nxt = b[b.ts > a].ts.iloc[0]
    assert pd.Timedelta(minutes=13) <= nxt - a <= pd.Timedelta(minutes=16)


def test_withdrawal_was_after_the_close():
    b = _bars("MGM", "2026-09-23 15:00", "2026-09-24 10:00")
    before = b[(b.ts >= T("2026-09-23 15:50")) & (b.ts < T("2026-09-23 16:00"))].close.iloc[-1]
    nextopen = b[b.ts >= T("2026-09-24 09:30")].open.iloc[0]
    assert nextopen < 0.95 * before                    # news after the 09-23 close, so it is priced at the 09-24 open
    assert ks.active("MGM", T("2026-09-24 09:30"))     # and the reaction session is still killed


def test_no_clear_day_is_an_early_close(ev):
    for c in ev.clear_ts_et:
        assert pd.Timestamp(c).strftime("%Y-%m-%d") not in EARLY_CLOSES
