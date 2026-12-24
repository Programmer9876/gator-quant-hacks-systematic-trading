"""
test_ww2_costs_pit.py -- independent verifier checks for job costs_pit (owner of this file: costs_pit verifier).

1. No 2025-26 information reaches a 2018-2024 cost: every 2025-26 input (post_dev sample rows, full-day book profile,
   holdout summary) is replaced by garbage in a temp copy of results/tables -> dev half-spreads, venue shares,
   hour and day volumes and full costs are bit-identical; 2025-26 costs do move (so the wreck really took effect).
2. Expanding / past-only: truncate the sample days at a cut -> everything on or before the cut is unchanged.
3. Independent brute-force venue share (median of same-period sample shares strictly before the session).
4. The --send gate on 2025-12-25 (holiday) and 2025-11-28 (13:00 early close), directly and through main().
"""
from __future__ import annotations

import shutil

import numpy as np
import pandas as pd
import pytest

import src  # noqa: F401
from src.mft import costs, data
from tests.test_webull_paper import env, run  # noqa: F401  (pytest fixture + runner reused, not reinvented)

NY = "America/New_York"
STOCKS = data.STOCKS
DEV_TS = ["2018-05-02 10:00", "2018-06-01 11:30", "2018-06-04 15:30", "2019-08-14 12:00", "2020-03-16 10:30",
          "2021-06-30 15:00", "2021-07-01 10:00", "2023-02-28 13:30", "2024-12-31 14:00"]
POST_TS = ["2025-03-04 11:00", "2026-03-10 15:00"]


# ------------------------------------------------------------------ helpers
def _clear():
    """Drop every memo that depends on the liquidity tables (minute-bar caches are kept)."""
    costs._MEM.clear()
    for k in [k for k in data._MEM if k == "shares" or (isinstance(k, tuple) and k[0] in ("obs", "share_pit", "state"))]:
        del data._MEM[k]


def _snapshot(stocks=STOCKS, ts_list=DEV_TS):
    """Everything a dev trade pays, per stock: half-spread curve, venue share, hour volume, day volume, total cost."""
    idx = pd.DatetimeIndex([pd.Timestamp(t, tz=NY) for t in ts_list])
    days = (idx.tz_localize(None).normalize() - data.EPOCH).days.to_numpy()
    out = {}
    for s in stocks:
        vol = np.array([data.day_usd_volume_5d(s, t) for t in idx])
        out[s] = {"hs": np.array([costs.half_spread_asof(s, t.date()) for t in idx]),
                  "share": data.venue_share_series(s, days)[0], "vol": np.array([data.hour_usd_volume_now(s, t) for t in idx]), "day_vol": vol,
                  "cost": costs.cost_bps_array(s, idx, np.full(len(idx), 1e5), vol),
                  "cost_scalar": np.array([costs.cost_bps(s, t, 1e5, v) for t, v in zip(idx, vol)])}
    return out


@pytest.fixture
def fake_tables(tmp_path, monkeypatch):
    """Temp copy of the liquidity tables, pointed to by data.TABLES and costs.TABLES; memos cleared before and after."""
    for f in data.TABLES.glob("liquidity_*.csv"):
        shutil.copy(f, tmp_path / f.name)
    _clear()
    monkeypatch.setattr(data, "TABLES", tmp_path)
    monkeypatch.setattr(costs, "TABLES", tmp_path)
    yield tmp_path
    monkeypatch.undo()
    _clear()


def _wreck_2025_26(d):
    """Garbage in every 2025-26 input the cost model could read."""
    det = pd.read_csv(d / "liquidity_daily_detail.csv")
    post = det["period"] == "post_dev"
    for c in det.columns.intersection(["qhs_fh_bps", "qhs_close_bps", "qhs_1000_bps", "qhs_1025_bps", "qhs_1530_bps", "yf_volume"]):
        det.loc[post, c] = det.loc[post, c] * 7.0
    det.to_csv(d / "liquidity_daily_detail.csv", index=False)
    for f in ("liquidity_fullday_profile.csv", "liquidity_holdout_summary.csv"):
        p = pd.read_csv(d / f)
        for c in p.columns.intersection(["hs_bps_median", "hs_bps_fill_mean"]):
            p[c] = p[c] * 7.0
        p.to_csv(d / f, index=False)


# ------------------------------------------------------------------ 1. no 2025-26 information in a dev cost
def test_dev_costs_identical_when_all_2025_26_inputs_are_garbage(fake_tables):
    _clear()
    base, base_post = _snapshot(), _snapshot(ts_list=POST_TS)
    _wreck_2025_26(fake_tables)
    _clear()
    new, new_post = _snapshot(), _snapshot(ts_list=POST_TS)
    for s in STOCKS:
        for k in base[s]:
            assert np.array_equal(base[s][k], new[s][k], equal_nan=True), (s, k)
        assert not np.allclose(base_post[s]["cost"], new_post[s]["cost"])      # the wreck does reach 2025-26


def test_dev_costs_never_call_the_2025_26_profile_scalar_paths(monkeypatch):
    """Scalar paths (cost_parts, half_spread_bps, half_spread_asof) must not even touch the 2025-26 arrays for dev dates."""
    _clear()

    def boom(*_a, **_k):
        raise AssertionError("2025-26 profile read for a 2018-2024 date")
    monkeypatch.setattr(costs, "_post_arrays", boom)
    monkeypatch.setattr(costs, "_profile_fullday", boom)
    monkeypatch.setattr(costs, "_profile_first_last", boom)
    for s in STOCKS:
        for t in DEV_TS:
            ts = pd.Timestamp(t, tz=NY)
            assert np.isfinite(costs.cost_parts(s, ts, 1e5, 2e7)[1])
            assert np.isfinite(costs.half_spread_bps(s, ts))
            assert np.isfinite(costs.half_spread_asof(s, ts.date())).all()
    _clear()


# ------------------------------------------------------------------ 2. past only: truncating later sample days changes nothing earlier
@pytest.mark.parametrize("cut", ["2019-01-02", "2021-07-01"])
def test_truncating_sample_days_at_cut_leaves_earlier_dates_unchanged(fake_tables, cut):
    ts_before = [t for t in DEV_TS if pd.Timestamp(t[:10]) <= pd.Timestamp(cut)]   # the cut day itself included
    _clear()
    base = _snapshot(ts_list=ts_before)
    det = pd.read_csv(fake_tables / "liquidity_daily_detail.csv")
    keep = (pd.to_datetime(det["date"]) < pd.Timestamp(cut)) | (det["period"] == "post_dev")   # post_dev kept (wrecked below):
    det[keep].to_csv(fake_tables / "liquidity_daily_detail.csv", index=False)                   # with none, the share lookup errors
    _wreck_2025_26(fake_tables)
    _clear()
    new = _snapshot(ts_list=ts_before)
    for s in STOCKS:
        for k in base[s]:
            assert np.array_equal(base[s][k], new[s][k], equal_nan=True), (cut, s, k)


# ------------------------------------------------------------------ 3. independent brute-force venue share
def test_venue_share_brute_force():
    _clear()
    det = pd.read_csv(data.TABLES / "liquidity_daily_detail.csv",
                      usecols=["date", "symbol", "period", "yf_volume", "close_cross_frac_of_day"])
    det["date"] = pd.to_datetime(det["date"])
    early = set(data.sessions().loc[lambda x: x["early_close"], "date"])
    rng = np.random.default_rng(7)
    sess = data.sessions()["date"]
    picks = list(sess.iloc[rng.integers(0, len(sess), 40)]) + [pd.Timestamp(d) for d in
                                                                ("2018-05-01", "2018-06-01", "2018-06-04", "2025-01-02", "2025-01-03")]
    for s in STOCKS:
        bars = data.daily_bars(s)["volume"]
        g = det[(det["symbol"] == s) & ~det["date"].isin(early)].dropna(subset=["close_cross_frac_of_day"])
        g = g[g["date"].isin(bars.index)]
        g = g.assign(share=bars.reindex(g["date"]).to_numpy() / (g["yf_volume"] * (1 - g["close_cross_frac_of_day"])))
        for d in picks:
            per = "post_dev" if d >= pd.Timestamp("2025-01-01") else "dev"
            prior = g[(g["period"] == per) & (g["date"] < d)]["share"]
            if prior.empty:   # fallback: dev -> first dev sample day; 2025-26 -> final dev median (all past)
                ref = (g[g["period"] == "dev"]["share"].iloc[0] if per == "dev"
                       else g[g["period"] == "dev"]["share"].median())
            else:
                ref = prior.median()
            got, fb = data.venue_share_series(s, [data._day_ord(d)])
            assert got[0] == pytest.approx(ref, rel=1e-12), (s, d)
            assert bool(fb[0]) == prior.empty


def test_first_sample_day_itself_is_still_a_fallback():
    """Strictly before: the 2018-06-01 sample day may not use its own measurement."""
    for s in STOCKS:
        assert costs.pit_info(s, "2018-06-01")["fallback"] and costs.pit_info(s, "2018-06-01")["n_days"] == 0
        assert not costs.pit_info(s, "2018-06-04")["fallback"] and costs.pit_info(s, "2018-06-04")["n_days"] == 1


# ------------------------------------------------------------------ 4. the --send gate on 2025 holiday / early close
@pytest.mark.parametrize("ts,expect", [
    ("2025-12-25 10:00", False), ("2025-12-25 11:00", False), ("2025-12-25 15:00", False),     # Christmas
    ("2025-11-27 11:00", False),                                                              # Thanksgiving
    ("2025-11-28 09:59", False), ("2025-11-28 10:00", True), ("2025-11-28 12:29", True),       # early close 13:00
    ("2025-11-28 12:30", False), ("2025-11-28 13:30", False), ("2025-11-28 15:00", False),
    ("2025-12-24 12:29", True), ("2025-12-24 12:45", False),
    ("2025-12-26 15:29", True), ("2025-12-26 15:30", False),                                   # normal day after Christmas
])
def test_session_check_2025_calendar(ts, expect):
    import src.bot.webull_paper as wp
    ok, text = wp.session_check(pd.Timestamp(ts, tz=NY))
    assert ok is expect, text


def test_send_through_main_respects_2025_holiday_and_early_close(env):  # noqa: F811
    for when in ("2025-12-25 11:00", "2025-11-28 12:45"):
        assert run(env, "--send", now=pd.Timestamp(when, tz=NY)) == 2
    assert not env.state.placed
    assert run(env, "--send", now=pd.Timestamp("2025-11-28 11:00", tz=NY)) == 0
