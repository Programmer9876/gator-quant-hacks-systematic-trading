"""
test_mft_costs_pit.py -- point-in-time checks for the v2 cost model (job costs_pit).

1. 2018-2024 half-spreads use only liquidity-study sample days strictly before the date (expanding), never the
   2025-26 book profile or the dev/2025-26 ratios; before the first sample day the first sample is used and flagged.
2. The Nasdaq-bars -> consolidated venue share is an expanding median of earlier sample days, not a whole-period one.
3. The public cost functions of contract C4 keep their signatures; vectorised == scalar across the 2025 boundary.
4. webull_paper.session_check follows the real exchange calendar (holidays, early closes) and fails shut.
"""
from __future__ import annotations

import inspect

import numpy as np
import pandas as pd
import pytest

import src  # noqa: F401
from src.mft import costs, data

NY = "America/New_York"
STOCKS = data.STOCKS


def _samples():
    """Independent read of the dev sample days: {stock: (days, values)}.  Columns of values: first hour, 10:00, 10:25, 15:30;
    a table written before December 2026 has only first hour and 15:59."""
    q = pd.read_csv(data.TABLES / "liquidity_daily_detail.csv")
    cols = ["qhs_fh_bps", "qhs_1000_bps", "qhs_1025_bps", "qhs_1530_bps"] if "qhs_1000_bps" in q else ["qhs_fh_bps", "qhs_close_bps"]
    q = q[q["period"] == "dev"].copy()
    q["d"] = pd.to_datetime(q["date"])
    out = {}
    for s in STOCKS:
        g = q[q["symbol"] == s].sort_values("d")
        out[s] = (g["d"].to_numpy(), g[cols].to_numpy())
    return out


def _ref_curve(stock, date):
    """Brute force from the sample days < date: their mean spreads at 09:30 (first hour), 10:00 and 10:30, then geometric to
    the one at 15:30.  Older table: geometric interpolation of the median first-hour and 15:59 half-spread."""
    d, v = _samples()[stock]
    n = int((d < np.datetime64(pd.Timestamp(date))).sum())
    n = max(n, 1)
    if v.shape[1] == 4:
        first_hour, at_1000, at_1030, at_1530 = v[:n].mean(axis=0)
        return np.array([first_hour, at_1000] + [at_1030 * (at_1530 / at_1030) ** (k / 10) for k in range(11)])
    a, b = np.median(v[:n], axis=0)
    w = np.clip((np.arange(13) - 0.5) / 11.5, 0, 1)
    return np.exp(np.log(a) + w * (np.log(b) - np.log(a)))


# ------------------------------------------------------------------ 1. half-spread is point in time
@pytest.mark.parametrize("date", ["2018-05-01", "2018-06-01", "2018-06-04", "2019-03-08", "2021-03-11", "2024-10-22",
                                  "2024-12-31"])
def test_dev_half_spread_matches_brute_force_expanding_median(date):
    """(An expanding MEAN since the table has the spreads at the fill times, see _ref_curve.)"""
    for s in STOCKS:
        for b in (0, 3, 12):
            ts = pd.Timestamp(date + " %02d:%02d" % divmod(570 + 30 * b, 60), tz=NY)
            assert costs.half_spread_bps(s, ts) == pytest.approx(_ref_curve(s, date)[b], rel=1e-12)
            assert costs.cost_parts(s, ts, 50_000, 1e7)[1] == pytest.approx(_ref_curve(s, date)[b], rel=1e-12)
        assert np.allclose(costs.half_spread_asof(s, date), _ref_curve(s, date), rtol=1e-12)


def test_later_sample_days_cannot_change_an_earlier_date():
    """Wreck every sample day on/after the cut: curves for dates up to the cut (a sample day itself included) are identical."""
    base = costs._dev_samples()
    cut = pd.Timestamp("2022-08-24")                       # a sample day of every stock
    cut_ord = (cut - data.EPOCH).days
    wrecked = {}
    for s, g in base.items():
        h = g.copy()
        late = h["ord"] >= cut_ord                         # the cut day itself too: a date may not see its own day
        h.loc[late, h.columns.drop("ord")] = 999.0         # every spread, whichever columns the table has
        wrecked[s] = h
    a, b = costs._build_pit(base), costs._build_pit(wrecked)
    for s in STOCKS:
        days = np.array([cut_ord - 400, cut_ord - 30, cut_ord - 1, cut_ord])         # all <= the cut day
        ia, _ = costs._dev_index(s, days, a)
        ib, _ = costs._dev_index(s, days, b)
        assert np.array_equal(a[s]["curves"][ia], b[s]["curves"][ib])
        # and it does move for a date after the cut (the wreck is visible there), so the test can fail
        ja, _ = costs._dev_index(s, [cut_ord + 700], a)
        jb, _ = costs._dev_index(s, [cut_ord + 700], b)
        assert not np.allclose(a[s]["curves"][ja], b[s]["curves"][jb])


def test_dev_dates_never_read_the_2025_26_profile(monkeypatch):
    """Replace the 2025-26 profile by garbage: 2018-2024 costs stay the same, 2025-26 costs change."""
    ts_dev, ts_post = pd.Timestamp("2023-05-02 11:00", tz=NY), pd.Timestamp("2025-05-02 11:00", tz=NY)
    before = {s: (costs.half_spread_bps(s, ts_dev), costs.half_spread_bps(s, ts_post)) for s in STOCKS}
    garbage = {s: ("fullday_profile", np.full(13, 777.0)) for s in STOCKS}
    monkeypatch.setitem(costs._MEM, "post", garbage)
    for s in STOCKS:
        assert costs.half_spread_bps(s, ts_dev) == before[s][0]
        assert costs.half_spread_bps(s, ts_post) == 777.0 != before[s][1]
        assert costs.cost_parts(s, ts_dev, 1e4, 1e7)[1] == before[s][0]


def test_first_sample_day_fallback_is_flagged():
    for s in STOCKS:
        d, v = _samples()[s]
        first = pd.Timestamp(d[0])
        info = costs.pit_info(s, first - pd.Timedelta(days=20))
        assert info["fallback"] and info["n_days"] == 0
        assert info["fh_bps"] == pytest.approx(v[0, 0]) and info["close_bps"] == pytest.approx(v[0, -1])
        on_day = costs.pit_info(s, first)                  # the sample day itself still sees no earlier day
        assert on_day["fallback"]
        nxt = costs.pit_info(s, first + pd.Timedelta(days=1))
        assert not nxt["fallback"] and nxt["n_days"] == 1
        assert costs.pit_info(s, "2024-12-31")["n_days"] == len(d)


def test_dev_curve_changes_through_time_and_is_not_the_old_static_one():
    """The old model had one dev curve for all of 2018-2024; the point-in-time one moves as sample days arrive."""
    moved = 0
    for s in STOCKS:
        a, b = costs.half_spread_asof(s, "2018-08-01"), costs.half_spread_asof(s, "2024-12-31")
        moved += int(not np.allclose(a, b))
    assert moved >= 3


def test_table_keeps_its_columns_and_ends_at_the_final_dev_curve():
    t = costs.half_spread_table()
    assert {"stock", "bucket", "start", "source", "hs_2025_26", "ratio_dev", "hs_dev"} <= set(t.columns)
    for s in STOCKS:
        g = t[t["stock"] == s].sort_values("bucket")
        assert np.allclose(g["hs_dev"], _ref_curve(s, "2025-01-01"), rtol=1e-12)
        assert np.allclose(g["ratio_dev"], g["hs_dev"] / g["hs_2025_26"])


# ------------------------------------------------------------------ 2. venue share is point in time
def _ref_share(stock, day):
    x = data._share_obs(stock)
    per = "post_dev" if day >= pd.Timestamp("2025-01-01") else "dev"
    y = x[(x["period"] == per) & (x.index < day)]["share"]
    if len(y) == 0:
        if per == "dev":
            return x[x["period"] == "dev"]["share"].iloc[0], True
        return np.median(x[x["period"] == "dev"]["share"]), True
    return float(np.median(y)), False


@pytest.mark.parametrize("date", ["2018-05-01", "2018-06-04", "2019-01-02", "2022-01-03", "2024-12-31", "2025-01-02",
                                  "2025-03-03", "2026-09-28"])
def test_venue_share_is_expanding_median_of_earlier_days(date):
    day = pd.Timestamp(date)
    for s in STOCKS:
        sh, fb = data.venue_share_series(s, [data._day_ord(day)])
        ref, ref_fb = _ref_share(s, day)
        assert sh[0] == pytest.approx(ref, rel=1e-12) and bool(fb[0]) == ref_fb


def test_venue_share_ignores_later_sample_days(monkeypatch):
    s = "MGM"
    x = data._share_obs(s)
    cut = pd.Timestamp("2021-05-03")
    day = data._day_ord(cut)
    base = data.venue_share_series(s, [day, day - 100])[0]
    wrecked = x.copy()
    wrecked.loc[wrecked.index >= cut, "share"] = 0.9
    monkeypatch.setitem(data._MEM, ("obs", s), wrecked)
    monkeypatch.delitem(data._MEM, ("share_pit", s), raising=False)
    try:
        assert np.array_equal(data.venue_share_series(s, [day, day - 100])[0], base)
        assert data.venue_share_series(s, [day + 400])[0][0] > base[0]            # the wreck shows up after the cut
    finally:
        monkeypatch.undo()
        data._MEM.pop(("share_pit", s), None)


def test_state_uses_the_point_in_time_share():
    for s in STOCKS:
        st = data._state(s)
        assert np.array_equal(st["share"], data.venue_share_series(s, st["days"])[0])
        assert len(np.unique(st["share"])) > 10                # many values, not one dev and one holdout number


def test_whole_period_summary_table_still_there():
    vs = data.venue_shares()
    assert {"dev", "holdout", "dev_days", "holdout_days", "reported_dev", "reported_holdout"} <= set(vs.columns)


# ------------------------------------------------------------------ 3. public signatures and vectorised == scalar
def test_c4_signatures_unchanged():
    names = lambda f: list(inspect.signature(f).parameters)
    assert names(costs.cost_parts) == ["stock", "ts", "usd", "day_usd_volume", "done_usd"]
    assert names(costs.cost_bps) == ["stock", "ts", "usd", "day_usd_volume", "done_usd"]
    assert names(costs.cost_bps_array) == ["stock", "ts", "usd", "day_usd_volume", "done_usd"]
    assert names(costs.half_spread_bps) == ["stock", "ts"]
    assert names(costs.sigma_array) == ["stock", "day_ords"]
    assert names(costs.bucket_of) == ["minute_of_day"]
    assert names(costs.half_spread_table) == [] and names(costs.dev_ratios) == []
    assert names(data.venue_shares) == [] and names(data.hour_usd_volume_now) == names(data.day_usd_volume_5d) == ["stock", "ts"]
    assert costs.FEE_BPS == 1.0 and costs.IMPACT_COEF == 0.7


def test_vectorised_equals_scalar_over_the_2025_boundary():
    idx = pd.DatetimeIndex([pd.Timestamp(t, tz=NY) for t in (
        "2018-05-01 10:00", "2018-06-04 12:30", "2020-03-16 15:30", "2024-12-31 15:59", "2025-01-02 10:00",
        "2025-06-03 11:00", "2026-03-10 15:00")])
    usd = np.array([1e4, 5e4, 1e5, 2.5e5, 4e4, 7.5e4, 1e5])
    done = np.array([0.0, 1e5, 0.0, 3e4, 0.0, 0.0, 6e5])
    for s in STOCKS:
        vol = np.array([data.day_usd_volume_5d(s, t) for t in idx])
        vec = costs.cost_bps_array(s, idx, usd, vol, done)
        sca = np.array([costs.cost_bps(s, t, u, v, q) for t, u, v, q in zip(idx, usd, vol, done)])
        assert np.allclose(vec, sca, rtol=1e-13, atol=0, equal_nan=True)
        assert np.array_equal(vec, costs.cost_bps_array(s, idx.tz_convert("UTC"), usd, vol, done), equal_nan=True)


def test_cost_by_year_shape():
    y = costs.cost_by_year(100_000)
    assert list(y.index) == list(range(2018, 2027))
    assert (y["total"] > y["fee"] + y["half"]).all()
    assert np.allclose(y["total"], y["fee"] + y["half"] + y["impact"], atol=0.02)


# ------------------------------------------------------------------ 4. the --send gate follows the exchange calendar
def _ok(ts):
    import src.bot.webull_paper as wp
    return wp.session_check(pd.Timestamp(ts, tz=NY))[0]


@pytest.mark.parametrize("ts,expect", [
    ("2026-10-06 10:00", True), ("2026-10-06 09:59", False), ("2026-10-06 15:29", True), ("2026-10-06 15:30", False),
    ("2026-10-10 11:00", False),                              # Saturday
    ("2026-11-26 11:00", False),                              # Thanksgiving
    ("2026-12-25 11:00", False), ("2026-07-03 11:00", False),  # Christmas; Independence Day observed
    ("2025-01-09 11:00", False),                              # national day of mourning (market shut)
    ("2026-10-12 11:00", True),                               # Columbus Day: the stock market is open
    ("2026-11-27 12:29", True), ("2026-11-27 12:30", False),  # early close 13:00 -> window ends 12:30
    ("2026-12-24 11:00", True), ("2026-12-24 13:30", False),
])
def test_session_check_uses_exchange_calendar(ts, expect):
    assert _ok(ts) is expect


def test_session_check_fails_shut_without_a_calendar(monkeypatch):
    import src.bot.webull_paper as wp
    from src.lib import calendar as xcal

    def boom(_):
        raise RuntimeError("calendar broken")
    monkeypatch.setattr(xcal, "is_trading_day", boom)
    ok, text = wp.session_check(pd.Timestamp("2026-10-06 11:00", tz=NY))
    assert ok is False and "calendar" in text
